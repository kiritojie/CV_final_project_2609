"""从原始 CSV 读一个区间，检查自己对曲线的理解。只用 Python 标准库。"""

import argparse
import csv
from pathlib import Path

from tools.run_names import MAIN


ROOT = Path(__file__).resolve().parent


def read_run(path, run):
    rows = []
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["run"] == run:
                rows.append(row)
    if not rows:
        raise ValueError(f"Cannot find {run} in {path.name}")
    return rows


def show_interval(rows, start, end):
    if not 1 <= start <= end <= len(rows):
        raise ValueError(f"Choose epochs between 1 and {len(rows)}")

    # 轮数从 1 开始，列表下标从 0 开始。区间包含首尾两轮。
    print("Epoch    Train loss    Validation")
    for row in rows[start - 1:end]:
        loss = float(row["train_loss"])
        accuracy = float(row["val_accuracy"])
        print(f"{row['epoch']:>5}    {loss:10.4f}    {accuracy:10.2%}")

    # 从整个训练记录中选权重，平局时保留先出现的那一轮。
    best = rows[0]
    for row in rows:
        if float(row["val_accuracy"]) > float(best["val_accuracy"]):
            best = row
    print("Selected epoch over the full run:", best["epoch"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MAIN)
    parser.add_argument("--run", default="max3_s17")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()

    path = ROOT / "runs" / args.name / "history.csv"
    rows = read_run(path, args.run)
    print(args.name, args.run)
    end = len(rows) if args.end is None else args.end
    show_interval(rows, args.start, end)


if __name__ == "__main__":
    main()
