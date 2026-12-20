"""Identify the two result folders used for replay. The feature cache stays at cache/v2."""

from pathlib import Path


RUNS = Path(__file__).resolve().parents[1] / "runs"
MAIN = "run_20261220_100312"
MATCHED = MAIN + "_balanced"

# A review export can contain a different single run.
if not (RUNS / MAIN).is_dir():
    choices = [p.parent.name for p in RUNS.glob("*/max3_s17.pt")]
    MAIN = choices[0] if len(choices) == 1 else "v2"
    MATCHED = MAIN + "_balanced" if (RUNS / (MAIN + "_balanced")).is_dir() else "balanced36"
