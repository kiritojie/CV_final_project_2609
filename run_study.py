"""Check the recorded experiments or train new heads from local features."""

import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import subprocess
import sys

from tools.run_names import MAIN, MATCHED


ROOT = Path(__file__).resolve().parent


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
        if not name.startswith(("samples/", "runs/", "configs/", "cache/", "experiments/desk_swap/",
                                "experiments/turn15/")):
            continue
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing file from the archive: {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Archive file differs: {name}")
        checked += 1
    print("Matched archived data, weights and run files:", checked, flush=True)


def train_balanced(name):
    run("balanced.py", "--name", name)
    run("check_balanced.py", "--name", name, "--from-cache", "--save")
    run("plot_balanced.py", "--name", name)
    print("\nNew matched training log and validation results:", ROOT / "runs" / name)


def train_new(name):
    print("Fresh training and validation:", name, flush=True)
    run("train.py", "--name", name)
    run("tools/check_runs.py", "--name", name, "--source", "--output", f"configs/{name}.csv")
    run("plot.py", "--name", name, "--loss-only")
    run("read_log.py", "--name", name, "--run", "max3_s17", "--start", "31", "--end", "34")
    run("desk_angles.py", "--name", name, "--save")
    run("tools/check_desks.py", "--name", name)
    print("\nNew training log and validation results:", ROOT / "runs" / name)


def full_run(name):
    # 两套实验用不同目录。只有原来的 35 轮实验进入测试集。
    if not (ROOT / "cache/v2/blur.pt").is_file():
        raise FileNotFoundError("Run features.py to prepare both the clean and the blurred views.")
    matched = name + "_balanced"
    train_new(name)
    train_balanced(matched)
    if not (ROOT / "samples/desk_val.pt").is_file():
        run("desk_angles.py", "--name", name, "--make-pack")
    run("desk_angles.py", "--name", name, "--from-pack")
    run("check_balanced.py", "--name", matched, "--from-pack")
    run("desk_swap.py", "--name", name, "--save")
    # evaluate.py 先生成 angles.csv，之后可把书桌结果与整体验证准确率并排显示。
    run("evaluate.py", "--name", name)
    run("desk_sweep.py", "--name", name, "--from-pack", "--save")
    run("plot_swap.py", "--name", name)
    run("desk_demo.py", "--name", name, "--balanced", matched, "--swap")

    for script in ["followup.py", "rotation.py"]:
        run(script, "--name", name)
    # 保留已有样例包。第一次从原始数据运行时才建立样例。
    make = [] if (ROOT / "samples/features24.pt").is_file() else ["--make-pack"]
    run("sample.py", "--name", name, "--save", *make)
    run("sample.py", "--name", name, "--from-images")
    run("turn_check.py", "--name", name, "--csv", f"experiments/turn15/{name}/headings.csv")
    run("turn_demo.py", "--name", name)
    run("tools/check_results.py", "--name", name)
    run("plot.py", "--name", name)
    run("main.py", "--name", name, "--id", "desk_0205")
    print("\nFull run verified. Main test results:", ROOT / "runs" / name / "summary.json")
    print("Raw loss log:", ROOT / "runs" / name / "history.csv")
    print("Validation-only study:", ROOT / "runs" / matched / "scores.csv")
    print("Rotation viewer:", ROOT / "demo_data" / f"Turns_{name}.html")
    print("Desk viewer:", ROOT / "demo_data" / f"Desks_{name}_{matched}_swap.html")


def check_saved():
    check_files()
    # 复查时只加载一次 PyTorch，避免每条命令在 Windows 上都重新启动。
    import torch
    import check_balanced
    import desk_angles
    import desk_swap
    import desk_sweep
    import learn_step
    import main
    import plot
    import plot_balanced
    import plot_swap
    import sample
    import turn_check
    import turn_demo
    from tools import check_desks, check_results, check_runs

    torch.set_num_threads(2)
    out = ROOT / "output/curve_check"
    print("\nChecking", MAIN)
    check_runs.check_runs(MAIN, source=True)
    check_results.check_results(MAIN)
    _, predictions, *_ = turn_check.analyze(ROOT, MAIN)
    check_desks.check(MAIN)
    plot.plot(MAIN, output=out)

    # GitHub 只放代码和实验记录。本地工作包还含有三组可离线复算的特征。
    if (ROOT / "samples/features24.pt").is_file():
        main.show_example("desk_0205", [0, 120, 240], MAIN)
        sample.replay(MAIN)
        turn_demo.check_samples(MAIN, predictions)
    else:
        print("Cached test features not present. Skipping feature replay.")
    if (ROOT / "samples/resnet18_features.pt").is_file():
        sample.replay(MAIN, source="images")
        main.show_example(None, [0, 120, 240], MAIN, image=ROOT / "samples/images/desk_0205.png")
    else:
        print("Local encoder not present. Skipping PNG replay.")
    have_desks = (ROOT / "samples/desk_val.pt").is_file()
    if have_desks:
        desk_angles.run(MAIN, "pack", False)
        desk_swap.run(MAIN)
    else:
        print("No local desk features. Checking saved labels instead.")
    if (ROOT / "samples/first_batch.pt").is_file():
        learn_step.main("pack")
    print("\nChecking", MATCHED)
    check_balanced.verify(MATCHED, "pack" if have_desks else None)
    plot_balanced.plot(MATCHED, output=out)
    plot_swap.plot(MAIN, output=out)
    desk_sweep.run(MAIN, "pack" if have_desks else None)
    run("test_viewfusion.py")
    print("\nCompleted the checks listed above. Regenerated plots:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train", action="store_true", help="Repeat the 35-epoch training and validation")
    modes.add_argument("--balanced", action="store_true", help="Repeat the 36-epoch matched experiment")
    modes.add_argument("--full", action="store_true", help="Repeat both studies and the original test protocol")
    args = parser.parse_args()
    if args.train or args.balanced or args.full:
        if not (ROOT / "cache/v2/features.pt").is_file():
            parser.error("Prepare the full features first. See the training steps in README.md.")
        # 新建目录，保留旧的模型、曲线和原始日志。
        name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        if args.full:
            full_run(name)
        elif args.balanced:
            train_balanced(name + "_balanced")
        else:
            train_new(name)
    else:
        check_saved()
