"""The three training layouts are the rows in both panels."""

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt
import numpy as np

from plot import BLUE, INK, ORANGE, ROOT, STYLE, read_csv, save
from tools.run_names import MATCHED

NAMES = ["adjacent", "opposite", "uniform"]
TICKS = ["Adjacent", "Opposite", "Uniform"]


def collect(folder, subset):
    rows = read_csv(folder / "scores.csv")
    scores = np.full((3, 3, 3), np.nan)
    for r in rows:
        if r["subset"] == subset:
            seed = [17, 42, 73].index(int(r["seed"]))
            i, j = NAMES.index(r["train"]), NAMES.index(r["view"])
            scores[seed, i, j] = 100 * int(r["correct"]) / int(r["total"])
    if not np.isfinite(scores).all():
        raise ValueError("A training and validation pair is missing")
    return scores


def matrices(folder, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.27), layout="constrained")
    # 两张图用同一个颜色范围。每格也直接印出数值。
    colors = mpl.colors.LinearSegmentedColormap.from_list("teals", ["#F4F8F7", "#76B9AA", "#004653"])
    for ax, subset, title in zip(axes, ["all", "desk"], ["A   352 objects", "B   19 desks"]):
        values = collect(folder, subset).mean(axis=0)
        ax.imshow(values, vmin=85, vmax=97, cmap=colors, aspect="auto")
        for i in range(3):
            for j in range(3):
                value = values[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        color="white" if value > 94 else INK, fontsize=10, fontweight="bold")
        ax.set_title(title, pad=8)
        ax.set_xticks(range(3), TICKS, fontsize=8)
        ax.set_yticks(range(3), TICKS, fontsize=8)
        ax.set_xlabel("Validation layout")
        ax.set_ylabel("Training layout")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for boundary in [0.5, 1.5]:
            ax.axhline(boundary, color="white", lw=2)
            ax.axvline(boundary, color="white", lw=2)
    save(fig, out / "layouts.png")


def losses_and_effect(folder, out):
    log = read_csv(folder / "history.csv")
    paired = [r for r in read_csv(folder / "paired.csv") if r["subset"] == "all"]
    scores = collect(folder, "all")
    gain = scores[:, :, 2] - scores[:, :, 0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 2.55), layout="constrained")
    colors = [ORANGE, "#675488", BLUE]
    for i, name in enumerate(NAMES):
        rows = [r for r in log if r["run"] == name + "_s17"]
        if [int(r["epoch"]) for r in rows] != list(range(1, 37)):
            raise ValueError(f"Check logged epochs for {name}")
        left.plot(range(1, 37), [float(r["train_loss"]) for r in rows], color=colors[i],
                  ls=["--", "-.", "-"][i], lw=1.45, label=TICKS[i])
        row = next(r for r in paired if r["train"] == name)
        m, lo, hi = [float(row[k]) for k in ["mean_pp", "low_pp", "high_pp"]]
        right.plot([lo, hi], [i, i], lw=2.2, color=INK)
        right.scatter(m, i, marker="D", color=INK, s=28, zorder=3)
        right.text(hi + 0.07, i, f"{m:+.2f}", va="center", fontsize=8.5, color=INK)
        for seed, marker in enumerate(["o", "^", "s"]):
            right.scatter(gain[seed, i], i + .18 + seed * .15, marker=marker, s=17, color=BLUE,
                          label=str([17, 42, 73][seed]) if i == 0 else None)
    left.set_title("C   Training loss, seed 17")
    left.set_xlabel("Epoch")
    left.set_ylabel("Cross-entropy")
    left.set_xticks([1, 6, 12, 18, 24, 30, 36])
    left.set_ylim(bottom=0)
    left.grid(axis="y")
    left.legend(frameon=False, fontsize=8)
    right.set_title("D   Uniform minus adjacent")
    right.axvline(0, color="#61777D", lw=1, ls="--")
    right.set_yticks(range(3), TICKS, fontsize=8)
    right.set_ylim(3.34, -.38)
    right.set_xlim(-.5, 2.65)
    right.set_xticks([-.5, 0, .5, 1, 1.5, 2, 2.5])
    right.set_xlabel("Validation gain (percentage points)")
    right.grid(axis="x")
    right.legend(frameon=False, ncol=3, loc="lower center", fontsize=8,
                 handlelength=.9, columnspacing=1, borderaxespad=0.1)
    save(fig, out / "gains.png")


def plot(name=MATCHED, output=None):
    folder = ROOT / "runs" / name
    out = Path(output) if output else folder / "figures"
    out.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE):
        matrices(folder, out)
        losses_and_effect(folder, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MATCHED)
    parser.add_argument("--output")
    args = parser.parse_args()
    plot(args.name, args.output)
