"""Compare two fixed three-view layouts at the same start and again 15 degrees later.

Run with Python 3.12 and NumPy from the extracted study folder.
Both grids were evaluated previously. No weights or angles are selected here.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np


RUN = "run_20261220_100312"
LAYOUTS = ["adjacent", "uniform"]


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_data(root, name):
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("Choose a folder under runs/")
    folder = root / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    objects = read_csv(folder / "per_object.csv")
    ids = [r["id"] for r in objects]
    groups = np.array([r["group"] for r in objects])
    classes = sorted(set(r["label"] for r in objects))
    if len(ids) != 908 or len(set(ids)) != 908 or len(set(groups)) != 882:
        raise ValueError("Expected 908 test objects in 882 silhouette groups")
    if len(classes) != 10:
        raise ValueError("Expected ten classes")
    if config["seeds"] != [17, 42, 73] or config["extra_azimuth_degrees"] != 15:
        raise ValueError("Check the training seeds and camera grid")

    predictions = {}
    with np.load(folder / "rotation_predictions.npz") as data:
        np.testing.assert_array_equal(ids, data["ids"])
        truth = data["labels"]
        np.testing.assert_array_equal([classes.index(r["label"]) for r in objects], truth)
        for layout in LAYOUTS:
            # 交替填入 0°、30°、… 和 15°、45°、…，得到 24 个连续起点。
            p = np.empty((3, len(ids), 24), dtype=int)
            for shift in [0, 15]:
                labels = data[f"{layout}_{shift}"]
                if labels.shape != (3, len(ids), 12) or labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels > 9)):
                    raise ValueError("Unexpected label array")
                p[:, :, shift // 15::2] = labels
            predictions[layout] = p

    # 均匀布局转动 120° 后，三张图片只有顺序发生变化。
    uniform = predictions["uniform"]
    np.testing.assert_array_equal(uniform[:, :, 8:], uniform[:, :, :-8])
    return config, groups, truth, predictions


def compare_turns(predictions, truth):
    # 每个起点跟下一格比较。最后一格 345° 要和 0° 配对。
    rows = []
    hits = {}
    paired = {}
    for layout in LAYOUTS:
        labels = predictions[layout]
        correct = labels == truth[None, :, None]
        after = np.roll(correct, -1, axis=2)
        both = correct & after
        hits[layout] = correct.sum(axis=(0, 1))
        paired[layout] = both.mean(axis=(0, 2))
        for t in range(24):
            k = (t + 1) % 24
            first, second = correct[:, :, t], correct[:, :, k]
            rows.append(dict(layout=layout, start=15*t, end=15*k, total=first.size,
                             correct=int(first.sum()), both_right=int((first & second).sum()),
                             lost=int((first & ~second).sum()), recovered=int((~first & second).sum()),
                             both_wrong=int((~first & ~second).sum()),
                             label_changed=int((labels[:, :, t] != labels[:, :, k]).sum())))

    delta = hits["uniform"] - hits["adjacent"]
    print("Starts won / tied / lost by uniform:", (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum())
    print("Starts won by adjacent:", (np.flatnonzero(delta < 0)*15).tolist())
    return rows, paired["uniform"] - paired["adjacent"]


def group_interval(gaps, groups, config):
    # 每个物体先平均三个种子和所有起点，抽样时保留同轮廓组的全部物体。
    _, index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(index)
    sums = np.bincount(index, weights=gaps)
    rng = np.random.default_rng(config["bootstrap_seed"])
    estimates = []
    for _ in range(config["bootstrap_resamples"]):
        chosen = rng.integers(len(sizes), size=len(sizes))
        estimates.append(sums[chosen].sum() / sizes[chosen].sum())
    return np.percentile(estimates, [2.5, 97.5])


def verify_starts(rows, reference):
    rates = {}
    for row in reference:
        if row["layout"] not in LAYOUTS:
            continue
        start = int(row["turn"])
        key = row["layout"], start
        if key in rates or start % 30 != int(row["grid_offset"]):
            raise ValueError("Repeated or misaligned starting angle")
        rates[key] = float(row["accuracy"])
    for row in rows:
        rate = rates.pop((row["layout"], row["start"]), -1)
        if not np.isclose(row["correct"] / row["total"], rate, atol=1e-10, rtol=0):
            raise ValueError("Single-shot rates differ from rotation.csv")
    if rates:
        raise ValueError("Unexpected starting angles")


def csv_text(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def analyze(root, name=RUN):
    config, groups, truth, pred = read_data(root, name)
    rows, gaps = compare_turns(pred, truth)
    verify_starts(rows, read_csv(root / "runs" / name / "rotation.csv"))
    saved = root / "experiments" / "turn15" / name / "headings.csv"
    if saved.is_file() and saved.read_text(encoding="utf-8") != csv_text(rows):
        raise ValueError("The archived heading counts do not match")
    for layout in LAYOUTS:
        subset = [r for r in rows if r["layout"] == layout]
        fields = ["total", "correct", "both_right", "lost", "recovered", "both_wrong", "label_changed"]
        totals = {key: sum(r[key] for r in subset) for key in fields}
        print(layout, totals)
    low, high = group_interval(gaps, groups, config)
    print(f"Both-correct gain {100*gaps.mean():+.4f} points, paired 95% interval [{100*low:.4f}, {100*high:.4f}]")
    return rows, pred, gaps, low, high


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Directory containing runs/")
    parser.add_argument("--name", default=RUN)
    parser.add_argument("--csv", type=Path, help="Write 48 rows to a new file")
    args = parser.parse_args()
    rows, *_ = analyze(args.root, args.name)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            f.write(csv_text(rows))
