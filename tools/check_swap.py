"""Recount the camera swap from labels. No data download or PyTorch required."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .run_names import MAIN as RUN
    from .check_desks import paired_results, read_rows
else:
    from run_names import MAIN as RUN
    from check_desks import paired_results, read_rows


ROOT = Path(__file__).resolve().parents[1]
CLASSES = {"bathtub", "bed", "chair", "desk", "dresser", "monitor", "night_stand", "sofa", "table", "toilet"}
LAYOUTS = ["adjacent", "pair", "opposite"]


def compare(rows, saved):
    if len(rows) != len(saved):
        raise ValueError("The number of matched cases changed")
    for row, ref in zip(rows, saved):
        for key, value in row.items():
            if key.startswith("p_desk_"):
                if abs(float(ref[key]) - float(value)) <= 0.0001:
                    continue
            elif str(value) == str(ref[key]):
                continue
            raise ValueError(f"Check {key} for {row['id']} at {row['start']} degrees")


def check_pairs(rows, reference, ids, seeds):
    paired_results(reference, seeds, ids)
    original = {}
    for row in reference:
        key = row["id"], int(row["seed"]), int(row["start"])
        original.setdefault(key, {})[row["layout"]] = row["prediction"]

    for row in rows:
        key = row["id"], int(row["seed"]), int(row["start"])
        if key not in original or row["truth"] != "desk":
            raise ValueError(f"Unexpected or repeated case {key}")
        saved = original.pop(key)
        for layout in ("adjacent", "opposite"):
            if row[layout] != saved[layout]:
                raise ValueError(f"Triple prediction changed at {key}")
        for layout in LAYOUTS:
            if row[layout] not in CLASSES:
                raise ValueError(f"Unknown class at {key}")
            probability = float(row["p_desk_" + layout])
            if not 0 <= probability <= 1:
                raise ValueError(f"Invalid desk probability at {key}")
            if (row[layout] == "desk" and probability < 0.09999) or (row[layout] != "desk" and probability > 0.5):
                raise ValueError(f"Inconsistent desk score at {key}")
    if original:
        raise ValueError("Missing matched cases")


def summarize(rows):
    # 每一行固定同一张书桌、同一个种子和同一个起点。
    patterns = Counter()
    desks = {}
    for row in rows:
        correct = tuple(int(row[k] == "desk") for k in LAYOUTS)
        patterns[correct] += 1
        counts = desks.setdefault(row["id"], Counter())
        counts["trials"] += 1
        for layout, hit in zip(LAYOUTS, correct):
            counts[layout] += hit
    return patterns, desks


def paired_gap(desks):
    # 每张书桌只贡献一个差值。重复起点和不同种子并不增加物体数。
    gaps = []
    for obj in sorted(desks):
        counts = desks[obj]
        value = (counts["opposite"] - counts["adjacent"]) / counts["trials"]
        gaps.append(100 * value)
    return interval(gaps)


def interval(gaps):
    gaps = np.array(gaps)
    if len(gaps) < 2:
        raise ValueError("At least two desks are required")
    rng = np.random.default_rng(460)
    draw = rng.integers(0, len(gaps), size=(5000, len(gaps)))
    low, high = np.percentile(gaps[draw].mean(axis=1), [2.5, 97.5])
    leave_one_out = (gaps.sum() - gaps) / (len(gaps) - 1)
    return gaps.mean(), low, high, leave_one_out.min(), leave_one_out.max()


def check(name=RUN, rows=None):
    folder = ROOT / "runs" / name
    if rows is None:
        rows = read_rows(ROOT / "experiments/desk_swap" / name / "decisions.csv")
    seeds = json.loads((folder / "config.json").read_text())["seeds"]
    totals = read_rows(folder / "desk_totals.csv")
    ids = sorted(r["id"] for r in totals if r["mode"] == "rotated")
    if len(set(ids)) != 19 or len(ids) != 19 or seeds != [17, 42, 73]:
        raise ValueError("Expected the recorded 19 desks and three seeds")
    check_pairs(rows, read_rows(folder / "desk_predictions.csv"), ids, seeds)
    patterns, desks = summarize(rows)
    print(f"{len(rows)} matched decisions on {len(desks)} validation desks")
    for layout in LAYOUTS:
        labels = Counter(r[layout] for r in rows)
        print(layout, dict(labels.most_common()))
    print("Adjacent / opposite     pair right   pair wrong")
    for a, b, label in [(0, 1, "Recovered"), (1, 0, "Lost"), (1, 1, "Both right"), (0, 0, "Both wrong")]:
        print(f"{label:20}{patterns[a, 1, b]:10}{patterns[a, 0, b]:12}")
    changed = sum(r["adjacent"] != r["opposite"] and "desk" not in (r["adjacent"], r["opposite"]) for r in rows)
    print("Both wrong with different labels:", changed)
    mean, lo, hi, smallest, largest = paired_gap(desks)
    print(f"Opposite minus adjacent {mean:+.2f} pp, desk bootstrap 95% [{lo:.2f}, {hi:.2f}]")
    print(f"Leaving out one desk at a time [{smallest:.2f}, {largest:.2f}] pp")
    return patterns, desks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=RUN)
    check(parser.parse_args().name)
