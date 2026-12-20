"""Plot the camera swap by desk and by the outcome on the retained pair."""

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt

from plot import BLUE, INK, ORANGE, STYLE, save
from tools.check_swap import check, ROOT, RUN


def plot(name=RUN, output=None):
    patterns, desks = check(name)
    out = Path(output) if output else ROOT / "experiments/desk_swap" / name
    out.mkdir(exist_ok=True, parents=True)
    changes = []
    for obj, counts in desks.items():
        gap = counts["opposite"] - counts["adjacent"]
        if gap:
            changes.append((gap, obj))
    changes.sort()
    ties = len(desks) - len(changes)

    with mpl.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 2.95), layout="constrained")
        left.set_title(f"A   Change by desk  ({ties} tied)", pad=9)
        left.axvline(0, color=INK, lw=.9)
        for i, (gap, obj) in enumerate(changes):
            left.barh(i, gap, height=.62, color=BLUE if gap > 0 else ORANGE)
            offset = .35 if gap > 0 else -.35
            left.text(gap + offset, i, f"{gap:+d}", ha="left" if gap > 0 else "right", va="center")
        left.set_yticks(range(len(changes)), [obj for gap, obj in changes])
        left.set_xlim(min([-5] + [d for d, _ in changes]) - 3, max([5] + [d for d, _ in changes]) + 3)
        left.set_xlabel("Opposite − adjacent (correct out of 36)")
        left.grid(axis="x")

        right.set_title("B   When only one triple is correct", pad=9)
        totals = []
        for i, (a, b) in enumerate([(0, 1), (1, 0)]):
            start = 0
            for hit, color, label in [(0, BLUE, "Pair wrong"), (1, "#65737F", "Pair correct")]:
                count = patterns[a, hit, b]
                right.barh(i, count, left=start, height=.47, color=color, label=label if i == 0 else None)
                if count:
                    right.text(start + count / 2, i, str(count), ha="center", va="center", color="white", weight="bold")
                start += count
            totals.append(start)
        right.set_yticks([0, 1], [f"Recovered\n{totals[0]} cases", f"Lost\n{totals[1]} cases"])
        right.set_ylim(1.6, -1.05)
        right.set_xlim(0, max(totals + [1]) * 1.08)
        right.set_xlabel("Decisions across all seeds and starts")
        right.grid(axis="x")
        right.legend(frameon=False, loc="upper center", ncols=2, handlelength=1.1, columnspacing=1, fontsize=8.5)
        save(fig, out / "swap.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.name, args.output)
