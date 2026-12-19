"""Check the recorded experiments or train new heads from local features."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DESK_RUN = "live_20261219_181754"


def run(*args):
    print("\n>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def check_files():
    # 这是解压版的校验清单。允许另存自己的报告，不修改原始数据和权重。
    manifest = ROOT / "SHA256SUMS.txt"
    if not manifest.is_file():
        return
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        if not name.startswith(("samples/", "runs/", "configs/", "cache/")):
            continue
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing file from the archive: {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Archive file differs: {name}")
        checked += 1
    print("Matched archived data, weights and run files:", checked, flush=True)


def train_new(balanced=False):
    # 每次训练新建一个目录，保留旧的模型、曲线和原始日志。
    if not (ROOT / "cache/v2/features.pt").is_file():
        raise FileNotFoundError("Prepare the full features first. See the training steps in README.md.")
    name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    print("Fresh training and validation:", name, flush=True)
    if balanced:
        name += "_balanced"
        run("balanced.py", "--name", name)
        run("check_balanced.py", "--name", name, "--from-cache", "--save")
        run("plot_balanced.py", "--name", name)
        print("\nNew matched training log and validation results:", ROOT / "runs" / name)
        return
    run("train.py", "--name", name)
    run("tools/check_runs.py", "--name", name, "--source", "--output", f"configs/{name}.csv")
    run("plot.py", "--name", name, "--loss-only")
    run("read_log.py", "--name", name, "--run", "max3_s17", "--start", "31", "--end", "34")
    run("desk_angles.py", "--name", name, "--save")
    run("tools/check_desks.py", "--name", name)
    print("\nNew training log and validation results:", ROOT / "runs" / name)


def check_saved():
    check_files()
    # 复查时只加载一次 PyTorch，避免每条命令在 Windows 上都重新启动。
    import torch
    import check_balanced
    import desk_angles
    import learn_step
    import main
    import plot
    import plot_balanced
    import sample
    from tools import check_desks, check_results, check_runs

    torch.set_num_threads(2)
    out = ROOT / "output/curve_check"
    for name in ["v2", DESK_RUN]:
        print("\nChecking", name)
        check_runs.check_runs(name, source=True)
    check_results.check_results("v2")
    check_desks.check(DESK_RUN)
    plot.plot("v2", output=out)

    # GitHub 只放代码和实验记录。本地工作包还含有三组可离线复算的特征。
    if (ROOT / "samples/features24.pt").is_file():
        main.show_example("desk_0205", [0, 120, 240])
        sample.replay()
    else:
        print("Cached test features not present. Skipping feature replay.")
    if (ROOT / "samples/resnet18_features.pt").is_file():
        sample.replay(source="images")
        main.show_example(None, [0, 120, 240], image=ROOT / "samples/images/desk_0205.png")
    else:
        print("Local encoder not present. Skipping PNG replay.")
    have_desks = (ROOT / "samples/desk_val.pt").is_file()
    if have_desks:
        desk_angles.run(DESK_RUN, "pack", False)
    if (ROOT / "samples/first_batch.pt").is_file():
        learn_step.main("pack")
    check_balanced.verify("balanced36", "pack" if have_desks else None)
    plot_balanced.plot(output=out)
    run("test_viewfusion.py")
    print("\nCompleted the checks listed above. Regenerated plots:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_true", help="Repeat the 35-epoch training and validation")
    modes.add_argument("--balanced", action="store_true", help="Repeat the 36-epoch matched experiment")
    args = parser.parse_args()
    if args.train or args.balanced:
        train_new(args.balanced)
    else:
        check_saved()
