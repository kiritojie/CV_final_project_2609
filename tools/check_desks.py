"""Audit the validation CSVs with the Python standard library only."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = {"adjacent": (0, 30, 60), "opposite": (0, 60, 180), "uniform": (0, 120, 240)}


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paired_results(rows, seeds, ids):
    # 每个物体、随机种子、起点对应三次可配对的预测。
    predictions = {}
    for r in rows:
        obj, seed, start, layout = r["id"], int(r["seed"]), int(r["start"]), r["layout"]
        key = obj, seed, start, layout
        if key in predictions or layout not in OFFSETS or r["truth"] != "desk":
            raise ValueError(f"Unexpected or repeated row {key}")
        expected = [(start + d) % 360 for d in OFFSETS[layout]]
        if [int(r[k]) for k in "abc"] != expected:
            raise ValueError(f"Wrong camera angles for {key}")
        predictions[key] = r["prediction"]
    keys = set(product(ids, seeds, range(0, 360, 30), OFFSETS))
    if set(predictions) != keys:
        raise ValueError("Missing or extra desk, seed, starting angle or layout")

    totals, swaps = {}, Counter()
    for obj, seed, start in product(ids, seeds, range(0, 360, 30)):
        correct = {}
        for layout in OFFSETS:
            value = predictions[obj, seed, start, layout]
            if layout == "uniform" and value != predictions[obj, seed, start % 120, layout]:
                raise ValueError("Reordering the same three views changed a max prediction")
            correct[layout] = value == "desk"
        swaps[correct["adjacent"], correct["opposite"]] += 1
        for mode in ["fixed", "rotated"]:
            if mode == "fixed" and start != 0:
                continue
            t = totals.setdefault((mode, obj), Counter())
            t["trials"] += 1
            t.update(correct)
    return totals, swaps


def check(name):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    rows = read_rows(folder / "desk_predictions.csv")
    saved = read_rows(folder / "desk_totals.csv")
    ids = sorted({row["id"] for row in saved})
    split = ROOT / "cache/v2/split.csv"
    if split.is_file():
        if hashlib.sha256(split.read_bytes()).hexdigest() != config["split_sha256"]:
            raise ValueError("Training split does not match")
        val = sorted(r["id"] for r in read_rows(split) if r["split"] == "val" and r["label"] == "desk")
        if val != ids:
            raise ValueError("The study must include exactly the validation desks")
        print("Verified validation desk IDs against the split.")
    else:
        print("No local split. Checking the published tables only.")
    if not ids or len(saved) != len(ids) * 2:
        raise ValueError("Expected two totals per desk")
    totals, swaps = paired_results(rows, config["seeds"], ids)
    for r in saved:
        t = totals.pop((r["mode"], r["id"]))
        if any(int(r[field]) != t[field] for field in ["trials", *OFFSETS]):
            raise ValueError(f"Incorrect desk counts for {r['id']}")
    print(f"Verified {len(rows)} predictions and {len(saved)} object summaries.")
    for mode in ["fixed", "rotated"]:
        subset = [row for row in saved if row["mode"] == mode]
        n = sum(int(r["trials"]) for r in subset)
        for layout in OFFSETS:
            correct = sum(int(r[layout]) for r in subset)
            print(mode, layout, f"{correct}/{n}  {correct/n:.2%}")
    print("Moving one camera from 30 to 180 degrees, all starts")
    print("Recovered", swaps[False, True], "lost", swaps[True, False],
          "both correct", swaps[True, True], "both wrong", swaps[False, False])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    check(parser.parse_args().name)
