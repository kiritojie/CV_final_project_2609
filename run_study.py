"""Check the two recorded experiments or train new heads from local features."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DESK_RUN = "live_20261219_181754"


def run(*args):
    print("\n>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def train_new():
    # 每次训练新建一个目录，保留旧的模型、曲线和原始日志。
    if not (ROOT / "cache/v2/features.pt").is_file():
        raise FileNotFoundError("Prepare the full features first. See the training steps in README.md.")
    name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    print("Fresh training and validation:", name, flush=True)
    run("train.py", "--name", name)
    run("tools/check_runs.py", "--name", name, "--source", "--output", f"configs/{name}.csv")
    run("plot.py", "--name", name, "--loss-only")
    run("read_log.py", "--name", name, "--run", "max3_s17", "--start", "31", "--end", "34")
    run("desk_angles.py", "--name", name, "--save")
    run("tools/check_desks.py", "--name", name)
    print("\nNew training log and validation results:", ROOT / "runs" / name)


def check_saved():
    run("tools/check_runs.py", "--name", "v2", "--source")
    run("tools/check_runs.py", "--name", DESK_RUN, "--source")
    run("tools/check_results.py", "--name", "v2")
    run("tools/check_desks.py", "--name", DESK_RUN)
    run("plot.py", "--name", "v2", "--loss-only", "--output", "output/curve_check")
    # GitHub 只放代码和实验记录。本地工作包还含有三组可离线复算的特征。
    if (ROOT / "samples/features24.pt").is_file():
        run("main.py", "--id", "desk_0205")
        run("sample.py")
    if (ROOT / "samples/desk_val.pt").is_file():
        run("desk_angles.py", "--name", DESK_RUN, "--from-pack")
    if (ROOT / "samples/first_batch.pt").is_file():
        run("learn_step.py", "--from-pack")
    run("test_viewfusion.py")
    print("\nChecks passed. Regenerated curve:", ROOT / "output/curve_check/loss.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Fit new classifiers and check validation")
    if parser.parse_args().train:
        train_new()
    else:
        check_saved()
