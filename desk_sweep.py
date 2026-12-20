"""Keep two views 60 degrees apart. Try every other position for the third camera."""

import argparse
from collections import Counter
import json

import torch

from desk_angles import desk_features, save_or_check
from desk_swap import predict
from model import load_head
from prepare import CLASSES, ROOT
from tools.check_swap import interval, read_rows
from tools.run_names import MAIN


OFFSETS = [d for d in range(0, 360, 30) if d not in (0, 60)]


def triple(start, third):
    if start not in range(0, 360, 30) or third not in OFFSETS:
        raise ValueError("Choose three different views on the 30 degree grid")
    return [start, (start + 60) % 360, (start + third) % 360]


def measure(folder, source):
    config = json.loads((folder / "config.json").read_text())
    x, ids = desk_features(config, source)
    rows = []
    for seed in config["seeds"]:
        head = load_head(folder / f"max3_s{seed}.pt")
        for start in range(0, 360, 30):
            cases = [dict(id=obj, seed=seed, start=start, truth="desk") for obj in ids]
            for d in OFFSETS:
                indices = [angle // 30 for angle in triple(start, d)]
                labels, scores = predict(head, x, indices)
                for i, row in enumerate(cases):
                    row[f"view_{d}"] = CLASSES[labels[i]]
                    row[f"p_{d}"] = f"{scores[i]:.6f}"
            rows.extend(cases)
    return rows


def totals(rows, pairs):
    # 每个相对角度都统计同样的 19 张书桌、三个种子和 12 个起点。
    previous = {(r["id"], int(r["seed"]), int(r["start"])): r for r in pairs}
    by_desk = {}
    for r in rows:
        key = r["id"], int(r["seed"]), int(r["start"])
        if key not in previous or r["truth"] != "desk":
            raise ValueError(f"Unknown or repeated case {key}")
        pair = previous.pop(key)
        for d, layout in [(30, "adjacent"), (180, "opposite")]:
            if r[f"view_{d}"] != pair[layout] or r[f"p_{d}"] != pair["p_desk_" + layout]:
                raise ValueError(f"Prediction does not match the previous comparison at {key}")
        counts = by_desk.setdefault(r["id"], Counter())
        counts["n"] += 1
        for d in OFFSETS:
            label, score = r[f"view_{d}"], float(r[f"p_{d}"])
            if label not in CLASSES or not 0 <= score <= 1:
                raise ValueError(f"Invalid prediction at {key} with offset {d}")
            counts[d] += int(label == "desk")
    if previous or not by_desk:
        raise ValueError("Incomplete sweep")
    return by_desk


def summarize(folder, by_desk):
    # 全部类别只读取已有的验证准确率。没有使用测试集结果来挑角度。
    rates = {}
    angles = folder / "angles.csv"
    if angles.is_file():
        for row in read_rows(angles):
            key = tuple(int(row[k]) for k in "abc")
            rates[key] = float(row["validation"])
        if len(rates) != 220:
            raise ValueError("Expected all 220 validation layouts")
    else:
        print("No angles.csv yet. Showing validation desks only.")
    n = sum(desk["n"] for desk in by_desk.values())
    print("Offset   Desks correct   Desk recall   All validation objects")
    results = []
    for d in OFFSETS:
        groups = [tuple(sorted(triple(a, d))) for a in range(0, 360, 30)]
        overall = sum(rates[group] for group in groups) / len(groups) if rates else None
        context = f"{overall:.2%}" if rates else "n/a"
        hits = sum(desk[d] for desk in by_desk.values())
        print(f"{d:4}°     {hits:4}/{n}         {hits/n:.2%}          {context}")
        results.append([d, hits, n, overall])

    changes = []
    for obj in sorted(by_desk):
        counts = by_desk[obj]
        nearby = (counts[150] + counts[210]) / 2
        changes.append(100 * (counts[180] - nearby) / counts["n"])
    avg, low, high, _, _ = interval(changes)
    print(f"180 vs mean of 150 and 210: {avg:+.2f} pp, 95% desk interval [{low:.2f}, {high:.2f}]")
    return results


def run(name=MAIN, source=None, save=False):
    folder = ROOT / "runs" / name
    out = ROOT / "experiments/desk_swap" / name
    pairs = read_rows(out / "decisions.csv")
    if source:
        torch.set_num_threads(2)
        rows = measure(folder, source)
        counts = totals(rows, pairs)
        save_or_check(out / "sweep.csv", rows, save)
    else:
        counts = totals(read_rows(out / "sweep.csv"), pairs)
    return summarize(folder, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MAIN)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-cache", action="store_const", const="cache", dest="source")
    source.add_argument("--from-pack", action="store_const", const="pack", dest="source")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save and not args.source:
        parser.error("Choose --from-cache or --from-pack when saving new predictions")
    run(args.name, args.source, args.save)
