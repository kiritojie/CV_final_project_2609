"""Match each run name to its settings, validation result and saved checkpoint."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def check_runs(name):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    with (folder / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        loss = float(row["train_loss"])
        correct, total = int(row["correct"]), int(row["total"])
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Invalid loss in {row['run']}")
        if not 0 <= correct <= total or total == 0 or correct / total != float(row["val_accuracy"]):
            raise ValueError(f"Invalid validation counts in {row['run']}")
    index = []
    epochs = list(range(1, config["epochs"] + 1))
    for method in config["models"]:
        for seed in config["seeds"]:
            run = f"{method}_s{seed}"
            history = [r for r in rows if r["run"] == run]
            if [int(r["epoch"]) for r in history] != epochs:
                raise ValueError(f"Check epoch sequence for {run}")

            # max returns the first row on a tie, just like the training loop.
            best = max(history, key=lambda row: int(row["correct"]))
            file = folder / (run + ".pt")
            head = torch.load(file, map_location="cpu", weights_only=True)
            if (head["run"] != run or head["epoch"] != int(best["epoch"])
                    or head["pooling"] + str(head["views"]) != method):
                raise ValueError(f"Check selected checkpoint for {run}")
            index.append(dict(run=run, model=method, seed=seed, epochs=config["epochs"],
                              batch_size=config["batch_size"], lr=config["learning_rate"],
                              weight_decay=config["weight_decay"], selected_epoch=head["epoch"],
                              val_accuracy=best["val_accuracy"], checkpoint=file.name,
                              sha256=hashlib.sha256(file.read_bytes()).hexdigest()))

    if len(rows) != len(index) * len(epochs):
        raise ValueError("Unexpected rows in the training log")
    if "run_ids" in config and config["run_ids"] != [r["run"] for r in index]:
        raise ValueError("Run names do not match the saved configuration")
    if (ROOT / "configs" / (name + ".csv")).is_file():
        with (ROOT / "configs" / (name + ".csv")).open() as f:
            saved = list(csv.DictReader(f))
        if saved != [{key: str(value) for key, value in row.items()} for row in index]:
            raise ValueError("Checkpoint hash or settings differ from the recorded run index")
    print(f"Matched {len(index)} checkpoints with {len(rows)} training records.")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="v2")
    parser.add_argument("--output", type=Path, help="Save the run index as a new CSV")
    args = parser.parse_args()
    results = check_runs(args.name)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
