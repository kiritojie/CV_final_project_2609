"""Recalculate the main results from saved class predictions. No data download."""

import argparse
import csv
import hashlib
import json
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
    check_split(config, objects)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="v2")
    check_results(parser.parse_args().name)
