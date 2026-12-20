"""Recalculate the main results from saved class predictions. No data download."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_split(config, objects):
    path = ROOT / "cache/v2/split.csv"
    if not path.exists():
        print("No local split.csv. Checking the stored predictions only.")
        return
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["split_sha256"]:
        raise ValueError("The split differs from the training record")
    rows = read_csv(path)
    groups = {}
    for split in ["train", "val", "test"]:
        groups[split] = {r["group"] for r in rows if r["split"] == split}
    for a, b in [("train", "test"), ("val", "test"), ("train", "val")]:
        if groups[a] & groups[b]:
            raise ValueError(f"Related objects in {a} and {b}")
    test = [r for r in rows if r["split"] == "test"]
    for field in ["id", "label", "group"]:
        np.testing.assert_array_equal([r[field] for r in test], [r[field] for r in objects])
    print("Matched split hash, test IDs, labels and disjoint groups.")
    excluded = {r["group"] for r in rows if r["split"] == "excluded"}
    return np.array([r["group"] not in excluded for r in objects])


def interval(values, groups, config):
    # 重抽样时，同一组的所有物体有相同的抽中次数。
    _, index = np.unique(groups, return_inverse=True)
    n = len(set(groups))
    rng = np.random.default_rng(config["bootstrap_seed"])
    estimates = []
    for _ in range(config["bootstrap_resamples"]):
        chosen = rng.integers(n, size=n)
        frequency = np.bincount(chosen, minlength=n)
        estimates.append(np.average(values, weights=frequency[index]))
    return np.percentile(estimates, [2.5, 97.5])


def check_score(pred, truth, row):
    # 从类别编号独立计算混淆矩阵、准确率和宏平均 F1。
    if (pred.shape != (len(truth), int(row["groups"])) or pred.dtype.kind not in "iu"
            or np.any((pred < 0) | (pred >= 10)) or np.any((truth < 0) | (truth >= 10))):
        raise ValueError(f"Invalid predictions for {row['run']}")
    pairs = 10 * truth[:, None].astype(int) + pred
    matrix = np.bincount(pairs.ravel(), minlength=100).reshape(10, 10)
    accuracy = matrix.trace() / matrix.sum()
    total = matrix.sum(0) + matrix.sum(1)
    present = total > 0
    f1 = 2 * matrix.diagonal()[present] / total[present]
    np.testing.assert_allclose(accuracy, float(row["accuracy"]), rtol=0, atol=1e-10)
    np.testing.assert_allclose(f1.mean(), float(row["macro_f1"]), rtol=0, atol=1e-10)
    return matrix


def check_tables(folder, config, summary, rotation):
    truth = rotation["labels"]
    rows = read_csv(folder / "scores.csv")
    scores = {(r["run"], r["policy"]): r for r in rows}
    if len(scores) != len(rows):
        raise ValueError("Duplicate run and policy in scores.csv")
    expected = {(run, "uniform") for run in config["run_ids"]}
    for seed in config["seeds"]:
        expected.add((f"max3_s{seed}", "val_choice"))
        for model in ["max3", "mean3", "attention3"]:
            for policy in ["adjacent", "random", "drop_one", "blur_one"]:
                expected.add((f"{model}_s{seed}", policy))
    if set(scores) != expected or any(not 0 <= float(r[k]) <= 1 for r in rows for k in ["accuracy", "macro_f1"]):
        raise ValueError("An expected score is missing or invalid")
    triples = list(combinations(range(12), 3))
    angles = read_csv(folder / "angles.csv")
    degrees = [[int(r[k]) for k in "abc"] for r in angles]
    if degrees != [[30 * j for j in group] for group in triples]:
        raise ValueError("The angle rows do not follow the saved prediction order")
    validation = np.array([float(r["validation"]) for r in angles])
    if not ((validation >= 0) & (validation <= 1)).all():
        raise ValueError("Invalid validation accuracy in angles.csv")
    best = int(validation.argmax())
    marked = [i for i, r in enumerate(angles) if int(r["selected"])]
    if marked != [best] or summary["chosen_degrees"] != degrees[best]:
        raise ValueError("The selected angles differ from the first validation maximum")

    with np.load(folder / "predictions.npz") as saved, np.load(folder / "matrices.npz") as matrices:
        np.testing.assert_array_equal(saved["ids"], rotation["ids"])
        np.testing.assert_array_equal(saved["labels"], truth)
        for run in config["run_ids"]:
            matrix = check_score(saved[run], truth, scores[run, "uniform"])
            np.testing.assert_array_equal(matrix, matrices[run])
        by_angle = []
        for i, seed in enumerate(config["seeds"]):
            run = f"max3_s{seed}"
            all_pred = saved[run + "_all"]
            check_score(all_pred, truth, scores[run, "random"])
            check_score(all_pred[:, [best]], truth, scores[run, "val_choice"])
            check_score(rotation["adjacent_0"][i], truth, scores[run, "adjacent"])
            by_angle.append((all_pred == truth[:, None]).mean(axis=0))
            for name, base in [("adjacent", (0, 1, 2)), ("uniform", (0, 4, 8)),
                               ("selected", triples[best])]:
                turns = [tuple(sorted((j + start) % 12 for j in base)) for start in range(12)]
                cols = [triples.index(group) for group in turns]
                np.testing.assert_array_equal(all_pred[:, cols], rotation[name + "_0"][i])
            np.testing.assert_array_equal(saved[run], rotation["uniform_0"][i, :, :4])
            np.testing.assert_array_equal(saved[f"max4_s{seed}"], rotation["square_0"][i, :, :3])
    np.testing.assert_allclose(np.mean(by_angle, axis=0), [float(r["test"]) for r in angles], rtol=0, atol=1e-10)

    rows = read_csv(folder / "rotation.csv")
    turns = {(r["layout"], int(r["grid_offset"]), int(r["turn"])): float(r["accuracy"]) for r in rows}
    if len(turns) != 96 or len(rows) != 96:
        raise ValueError("Expected 96 distinct layout, grid and angle rows")
    for offset in (0, config["extra_azimuth_degrees"]):
        for layout in ["adjacent", "uniform", "selected", "square"]:
            pred = rotation[f"{layout}_{offset}"]
            expected = [turns[layout, offset, offset + 30 * j] for j in range(12)]
            if pred.shape != (len(config["seeds"]), len(truth), 12) or np.any((pred < 0) | (pred >= 10)):
                raise ValueError(f"Check class predictions for {layout}, {offset} degrees")
            np.testing.assert_allclose((pred == truth[None, :, None]).mean(axis=(0, 1)), expected)
    print("Verified uniform confusion matrices and F1, all 220 triples and 96 rotation rows.")


def check_results(name):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    rotation = json.loads((folder / "rotation.json").read_text())
    objects = read_csv(folder / "per_object.csv")
    groups = [r["group"] for r in objects]
    predictions = np.load(folder / "rotation_predictions.npz")
    ids, truth = predictions["ids"], predictions["labels"]
    np.testing.assert_array_equal(ids, [r["id"] for r in objects])
    classes = sorted({r["label"] for r in objects})
    np.testing.assert_array_equal(truth, [classes.index(r["label"]) for r in objects])
    if len(set(ids)) != summary["test_objects"] or len(ids) != len(set(ids)):
        raise ValueError("Unexpected number of distinct test IDs")
    no_match = check_split(config, objects)
    check_tables(folder, config, summary, predictions)

    # 从每个物体每个角度的类别重新算准确率，不需要读取图上标出的数字。
    gains = []
    for shift in ["0", str(config["extra_azimuth_degrees"])]:
        rates = {}
        for layout in ["adjacent", "uniform", "selected", "square"]:
            labels = predictions[layout + "_" + shift]
            correct = labels == truth[None, :, None]
            rates[layout] = correct.mean(axis=(0, 2))
            np.testing.assert_allclose(rates[layout].mean(), rotation[shift][layout])
        gain = rates["uniform"] - rates["adjacent"]
        gains.append(gain)
        np.testing.assert_allclose(gain.mean(), rotation[shift]["gain"])
        if shift == "0":
            for layout in ["adjacent", "uniform"]:
                values = [float(r[layout]) for r in objects]
                np.testing.assert_allclose(rates[layout], values)
                np.testing.assert_allclose(rates[layout].mean(), summary[layout])
            np.testing.assert_allclose(gain, [float(r["difference"]) for r in objects], atol=1e-12)
            np.testing.assert_allclose(gain.mean(), summary["effect"])
            np.testing.assert_allclose(summary["interval"], rotation[shift]["interval"])
            counts = [(gain > 1e-9).sum(), (gain < -1e-9).sum(), (abs(gain) <= 1e-9).sum()]
            np.testing.assert_array_equal(counts, [summary[k] for k in ["improved", "worse", "tied"]])
        ci = interval(gain, groups, config)
        np.testing.assert_allclose(ci, rotation[shift]["interval"])
        print(f"Grid +{shift} deg   adjacent {rates['adjacent'].mean():.2%}   "
              f"uniform {rates['uniform'].mean():.2%}   gain {100*gain.mean():.2f} pp   "
              f"95% CI [{100*ci[0]:.2f}, {100*ci[1]:.2f}]")
    change = gains[1] - gains[0]
    np.testing.assert_allclose(change.mean(), rotation["change"]["effect"])
    np.testing.assert_allclose(interval(change, groups, config), rotation["change"]["interval"])
    print(f"Verified {len(ids)} test IDs across {len(set(groups))} silhouette groups.")
    unique, index = np.unique(groups, return_inverse=True)
    means = np.bincount(index, weights=gains[0]) / np.bincount(index)
    equal = summary["equal_groups"]
    if len(unique) != equal["n"]:
        raise ValueError("Wrong number of silhouette groups")
    np.testing.assert_allclose(means.mean(), equal["effect"])
    np.testing.assert_allclose(interval(means, unique, config), equal["interval"])
    print(f"Uniform minus adjacent with one vote per group: {means.mean()*100:+.2f} pp.")
    if no_match is not None and no_match.any():
        # 保留完整主结果，另算排除原始训练侧有近似形状的测试物体之后的差值。
        reduced = gains[0][no_match]
        lo, hi = interval(reduced, np.array(groups)[no_match], config)
        print(f"Sensitivity check, {len(reduced)} test IDs with no excluded training match: "
              f"{100*reduced.mean():+.2f} pp, 95% CI [{100*lo:.2f}, {100*hi:.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    if __package__:
        from .run_names import MAIN
    else:
        from run_names import MAIN
    parser.add_argument("--name", default=MAIN)
    check_results(parser.parse_args().name)
