"""Rebuild the plots from the training log and evaluation tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt

from prepare import REFERENCE


ROOT = Path(__file__).resolve().parent
BLUE = "#006B88"
ORANGE = "#B74C13"
INK = "#192F42"
STYLE = {
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#ACBAC3", "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlesize": 10, "grid.color": "#DFE7EB",
    "axes.axisbelow": True, "font.family": "DejaVu Sans", "savefig.dpi": 240,
}


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("Saved", path.name)


def plot_loss(folder, out, seed=17):
    """Plot the two training runs exactly as logged, with no smoothing."""
    rows = read_csv(folder / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), layout="constrained")
    for method, color, style in [(f"max1_s{seed}", ORANGE, "--"), (f"max3_s{seed}", BLUE, "-")]:
        run = [r for r in rows if r["run"] == method]
        if not run:
            raise ValueError(f"No training history for {method}")
        epoch = [int(r["epoch"]) for r in run]
        loss = [float(r["train_loss"]) for r in run]
        val = [100 * float(r["val_accuracy"]) for r in run]
        axes[0].plot(epoch, loss, color=color, ls=style, label=method)
        axes[1].plot(epoch, val, color=color, ls=style)
        best = int(np.argmax(val))
        axes[1].scatter(epoch[best], val[best], color=color, s=26, zorder=4)
    for ax in axes:
        ax.grid(axis="y")
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, max(epoch) + 1)
    axes[0].set_title("A   Training cross-entropy")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    axes[1].set_title("B   Validation accuracy (%)")
    axes[1].set_ylim(top=min(100.5, max(97, axes[1].get_ylim()[1])))
    save(fig, out / "loss.png")


def plot_counts(folder, out):
    scores = read_csv(folder / "scores.csv")
    budgets = [1, 2, 3, 4, 6, 12]
    values = []
    for count in budgets:
        values.append([100 * float(r["accuracy"]) for r in scores
                       if r["run"].startswith(f"max{count}_") and r["policy"] == "uniform"])
    values = np.array(values)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    left.plot(budgets, values.mean(1), "o-", color=BLUE, ms=4, lw=2)
    for x, runs in zip(budgets, values):
        left.scatter([x] * len(runs), runs, s=12, color=INK, alpha=.5)
    left.set_xticks(budgets)
    left.set_xlabel("Views per prediction")
    left.set_ylabel("Test accuracy (%)")
    left.set_title("A   Equally spaced views")
    left.set_ylim(80, 94)
    left.grid(axis="y")

    turns = read_csv(folder / "rotation.csv")
    squares = {int(r["turn"]): 100*float(r["accuracy"]) for r in turns
               if r["layout"] == "square" and int(r["turn"]) < 90}
    angles = sorted(squares)
    for start in angles:
        value = squares[start]
        on_grid = start % 30 == 0
        right.scatter(start, value, marker="o" if on_grid else "D",
                      color=BLUE if on_grid else ORANGE, s=28)
        right.text(start, value + .6, f"{value:.1f}", ha="center", fontsize=8)
    right.set_title("B   Rotate the four-camera square")
    right.set_xticks(angles, [f"{i}°" for i in angles])
    right.set_xlabel("Starting azimuth of four cameras")
    right.set_xlim(-9, 84)
    right.set_ylim(80, 95)
    right.grid(axis="y")
    save(fig, out / "counts.png")


def plot_rotation(folder, out):
    """每个点用固定的三个分类头。右图按轮廓组配对抽样。"""
    rows = read_csv(folder / "rotation.csv")
    results = json.loads((folder / "rotation.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.6, 1]})
    for key, label, color, marker in [("adjacent", "Adjacent", ORANGE, "^"),
                                       ("uniform", "Uniform", BLUE, "o"),
                                       ("selected", "Validation layout", "#635378", "s")]:
        points = [(int(r["turn"]), 100*float(r["accuracy"])) for r in rows if r["layout"] == key]
        x, y = zip(*sorted(points))
        left.plot(x, y, lw=1.1, color=color, marker=marker, ms=3, label=label)
    left.set_title("A   Same spacing, different starts")
    left.set_xlabel("Rotation of the camera rig")
    left.set_ylabel("Test accuracy (%)")
    ticks = list(range(0, 360, 60)) + [345]
    left.set_xticks(ticks, [f"{d}°" for d in ticks])
    left.set_ylim(80, 94)
    left.set_xlim(-8, 353)
    left.legend(loc="lower center", ncol=3, columnspacing=.8, fontsize=7, frameon=False)
    left.grid(axis="y")

    for i, key in enumerate(["0", "15"]):
        point = 100 * results[key]["gain"]
        lo, hi = [100*x for x in results[key]["interval"]]
        right.errorbar(i, point, yerr=[[point-lo], [hi-point]], color=BLUE, capsize=5, fmt="o")
        right.text(i + .11, point, f"+{point:.2f}", va="center", fontsize=9, color=INK)
    right.set_title("B   Uniform minus adjacent")
    right.set_ylabel("Gain (percentage points)")
    right.set_xticks([0, 1], ["Original", "+15°"])
    right.set_xlabel("Camera grid")
    right.set_xlim(-.5, 1.8)
    right.set_ylim(0, 3.5)
    right.grid(axis="y")
    save(fig, out / "rotation.png")


def plot_angles(folder, out):
    rows = read_csv(folder / "angles.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.15), layout="constrained")
    for row in rows:
        angles = [int(row[k]) for k in "abc"]
        gaps = sorted(np.diff(angles + [angles[0] + 360]))
        color, marker, size = "#A2B6C1", "o", 10
        if gaps == [30, 30, 300]:
            color, marker, size = ORANGE, "^", 32
        if gaps == [120, 120, 120]:
            color, marker, size = BLUE, "s", 32
        x = 100 * float(row["validation"])
        y = 100 * float(row["test"])
        left.scatter(x, y, marker=marker, s=size, c=color, zorder=size)
        if row["selected"] == "1":
            left.scatter(x, y, edgecolors=INK, facecolors="none", s=80, zorder=40)
    left.set_title("A   All 220 triples")
    left.set_xlabel("Validation accuracy (%)")
    left.set_ylabel("Test accuracy (%)")
    left.margins(.08)
    left.grid()
    for symbol, color, label in [("^", ORANGE, "Adjacent"), ("s", BLUE, "Uniform"),
                                  ("o", "none", "Selected on validation")]:
        left.plot([], [], marker=symbol, color=INK if color == "none" else color,
                  markerfacecolor=color, ls="", label=label)
    left.legend(loc="lower right", fontsize=7, framealpha=1, edgecolor="white")
    cases = read_csv(folder / "per_object.csv")
    effects = []
    for name in sorted({r["label"] for r in cases}):
        effects.append((100 * np.mean([float(r["difference"]) for r in cases
                                       if r["label"] == name]), name.replace("_", " ")))
    effects.sort()
    right.axvline(0, color=INK, lw=.8)
    for i, (value, _) in enumerate(effects):
        color = BLUE if value > 0 else ORANGE
        right.hlines(i, 0, value, color=color, lw=1.6)
        right.plot(value, i, "o", ms=4, color=color)
        right.text(value + (.19 if value > 0 else -.19), i, f"{value:+.1f}",
                   ha="left" if value > 0 else "right", va="center", size=8)
    right.set_title("B   Uniform minus adjacent")
    right.set_yticks(range(len(effects)), [name for _, name in effects], fontsize=8)
    right.set_xlabel("Recall difference (percentage points)")
    right.set_xlim(-3.3, 6.8)
    right.grid(axis="x")
    save(fig, out / "angles.png")


def plot_confusion(folder, out):
    from prepare import CLASSES
    matrices = np.load(folder / "matrices.npz")
    fig, ax = plt.subplots(figsize=(5.3, 4.5), layout="constrained")
    matrix = sum(matrices[key] for key in matrices if key.startswith("max3_"))
    pct = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    names = [s.replace("_", " ") for s in CLASSES]
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(10), names, rotation=38, ha="right", fontsize=8)
    ax.set_yticks(range(10), names, fontsize=8)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground truth")
    ax.set_title("Uniform three-view max pooling  /  row share (%)", pad=8)
    for i in range(10):
        for j in range(10):
            if pct[i, j] >= 0.5:
                ax.text(j, i, f"{pct[i,j]:.0f}", ha="center", va="center", size=8,
                        color="white" if pct[i,j] > 55 else INK)
    save(fig, out / "confusion.png")


def plot(name=REFERENCE, loss_only=False, output=None, seed=17):
    folder = ROOT / "runs" / name
    out = Path(output) if output else folder / "figures"
    out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        plot_loss(folder, out, seed)
        if not loss_only:
            plot_counts(folder, out)
            plot_rotation(folder, out)
            plot_angles(folder, out)
            plot_confusion(folder, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=REFERENCE)
    parser.add_argument("--seed", type=int, default=17, help="Seed shown on the loss curve")
    parser.add_argument("--loss-only", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    plot(args.name, args.loss_only, args.output, args.seed)
