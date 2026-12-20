"""用已经保存的预测，比较逐张识别和合并特征之后的结果。"""

import argparse
import json

import numpy as np

from model import adjacent_views, all_triples, spaced_views
from prepare import CLASSES, ROOT
from tools.run_names import MAIN


def count_cases(data, seeds, groups):
    triples = all_triples()
    truth = data["labels"]
    total = 0
    any_right = 0
    recovered = 0
    missed = 0

    for seed in seeds:
        single = data[f"max1_s{seed}"]
        pooled = data[f"max3_s{seed}_all"]
        for group in groups:
            # 一行是一件物体。数一数三张图单独看时能认对几张。
            correct = single[:, group] == truth[:, None]
            votes = correct.sum(axis=1)
            fused_right = pooled[:, triples.index(group)] == truth
            total += len(truth)
            any_right += int((votes > 0).sum())
            recovered += int(((votes == 0) & fused_right).sum())
            missed += int(((votes >= 2) & ~fused_right).sum())
    return total, any_right, recovered, missed


def show_example(data, sample_id):
    i = data["ids"].tolist().index(sample_id)
    print("Object", sample_id, "  Ground truth", CLASSES[data["labels"][i]])
    group = (0, 4, 8)
    for index in group:
        pred = data["max1_s17"][i, index]
        print(f"max1_s17  {30 * index:3} deg   {CLASSES[pred]}")
    column = all_triples().index(group)
    print("max3_s17  pooled   ", CLASSES[data["max3_s17_all"][i, column]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MAIN)
    parser.add_argument("--id", default="night_stand_0220")
    args = parser.parse_args()
    folder = ROOT / "runs" / args.name
    seeds = json.loads((folder / "config.json").read_text())["seeds"]
    with np.load(folder / "predictions.npz") as data:
        show_example(data, args.id)
        for name, groups in [("Adjacent", adjacent_views()), ("Uniform", spaced_views(3))]:
            total, any_right, recovered, missed = count_cases(data, seeds, groups)
            print(name, "| decisions", total, "| at least one single view correct", f"{any_right/total:.2%}")
            print("  All three wrong, pooled right", recovered)
            print("  Majority right, pooled wrong", missed)


if __name__ == "__main__":
    main()
