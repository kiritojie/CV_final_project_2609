"""Collect one complete ViewFusion run and two user-selected documents in a review ZIP."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from package_submission import ROOT, build


def files_for_run(name):
    # 只收集这个实验需要的文件。其它试跑、个人材料、原始网格和预训练网络都不打包。
    files = [
        "main.py", "model.py", "render.py", "prepare.py", "split_groups.py", "features.py",
        "train.py", "evaluate.py", "followup.py", "rotation.py", "sample.py", "plot.py",
        "turn_check.py", "turn_demo.py", "turn_template.html", "tools/language.js",
        "demo.py", "demo_template.html", "practice.py", "read_log.py", "learn_step.py",
        "test_viewfusion.py", "check_env.py", "inspect_views.py", "tools/check_runs.py", "tools/check_results.py",
        "desk_swap.py", "desk_sweep.py", "plot_swap.py", "tools/check_swap.py", "tools/run_names.py",
        "desk_angles.py", "tools/check_desks.py", "offline_encoder.py", "balanced.py", "check_balanced.py",
        "tools/download_data.py", "requirements-windows.txt", "experiment.json", "PROTOCOL.md",
        "cache/v2/audit.json", "cache/v2/split.csv", "cache/v2/pairs.csv",
        "samples/ids.csv", "samples/features24.pt", f"configs/{name}.csv",
    ]
    paths = [Path(f) for f in files]
    for filename in ["image_hashes.csv", "first_batch.pt"]:
        path = Path("samples") / filename
        if (ROOT / path).is_file():
            paths.append(path)
    with (ROOT / "samples/ids.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            paths.append(Path("samples/images") / (row["id"] + ".png"))

    folder = Path("runs") / name
    config = json.loads((ROOT / folder / "config.json").read_text())
    settings = json.loads((ROOT / "experiment.json").read_text())
    if any(config.get(key) != value for key, value in settings.items()):
        raise ValueError("experiment.json differs from the complete run")
    for run in config["run_ids"]:
        paths.append(folder / (run + ".pt"))
    for file in ["config.json", "history.csv", "scores.csv", "per_object.csv", "angles.csv",
                 "summary.json", "predictions.npz", "matrices.npz", "attention.csv",
                 "followup.csv", "followup.json", "quartets_val.csv", "quartets_test.csv",
                 "rotation.csv", "rotation.json", "rotation_predictions.npz", "sample_predictions.csv"]:
        paths.append(folder / file)
    for plot in ["loss", "angles", "confusion", "counts", "rotation"]:
        paths.append(folder / "figures" / (plot + ".png"))
    if (ROOT / folder / "desk_predictions.csv").is_file():
        paths.extend([folder / "desk_predictions.csv", folder / "desk_totals.csv",
                      Path("samples/desk_val.pt")])
    turns = Path("experiments/turn15") / name / "headings.csv"
    if (ROOT / turns).is_file():
        paths.append(turns)
    study = Path("experiments/desk_swap")
    if (ROOT / study / name / "decisions.csv").is_file():
        paths.extend([study / "PLAN.md", study / name / "decisions.csv"])
        if (ROOT / study / name / "sweep.csv").is_file():
            paths.extend([study / "ANGLES.md", study / name / "sweep.csv"])
        if (ROOT / study / name / "swap.png").is_file():
            paths.append(study / name / "swap.png")
    return paths


def files_for_balanced(name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Choose one matched experiment under runs/")
    folder = Path("runs") / name
    files = ["config.json", "history.csv", "scores.csv", "paired.csv", "checkpoints.csv",
             "validation.npz", "figures/layouts.png", "figures/gains.png"]
    for layout in ["adjacent", "opposite", "uniform"]:
        for seed in [17, 42, 73]:
            files.append(f"{layout}_s{seed}.pt")
    return [Path("plot_balanced.py")] + [folder / f for f in files]


def export(name, report, readme, offline_images=False, balanced=None):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Choose a single directory inside runs/")
    if report.suffix.lower() != ".pdf" or not report.read_bytes().startswith(b"%PDF-"):
        raise ValueError("Choose the report PDF")
    output = ROOT / "dist" / f"ViewFusion_{name}_review.zip"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "submission"
        folder.mkdir()
        files = files_for_run(name)
        if offline_images:
            encoder = Path("samples/resnet18_features.pt")
            if not (ROOT / encoder).is_file():
                raise FileNotFoundError("Run offline_encoder.py before exporting with --offline-images")
            files.append(encoder)
        if balanced:
            files.extend(files_for_balanced(balanced))
        for path in files:
            src = ROOT / path
            if path.is_absolute() or ".." in path.parts or not src.resolve().is_relative_to(ROOT):
                raise ValueError(f"Unexpected file outside the project: {path}")
            dest = folder / path
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
        shutil.copyfile(report, folder / report.name)
        shutil.copyfile(readme, folder / "README.md")

        # 在独立目录里检查，防止程序意外读到其它运行的权重或缓存。
        env = os.environ.copy()
        env["NUMBA_CACHE_DIR"] = str(Path(temp) / "numba")
        commands = [["tools/check_runs.py", "--source"], ["tools/check_results.py"], ["sample.py"]]
        if (folder / "experiments/turn15" / name / "headings.csv").is_file():
            commands.append(["turn_check.py"])
        if offline_images:
            commands.append(["sample.py", "--from-images"])
        for command in commands:
            subprocess.run([sys.executable, "-B", *command, "--name", name],
                           cwd=folder, env=env, check=True)
        if (folder / "samples/desk_val.pt").is_file():
            for command in [["tools/check_desks.py"], ["desk_angles.py", "--from-pack"]]:
                subprocess.run([sys.executable, "-B", *command, "--name", name],
                               cwd=folder, env=env, check=True)
        if (folder / "experiments/desk_swap" / name / "decisions.csv").is_file():
            subprocess.run([sys.executable, "-B", "desk_swap.py", "--name", name],
                           cwd=folder, env=env, check=True)
        if (folder / "experiments/desk_swap" / name / "sweep.csv").is_file():
            subprocess.run([sys.executable, "-B", "desk_sweep.py", "--from-pack", "--name", name],
                           cwd=folder, env=env, check=True)
        if balanced:
            command = ["check_balanced.py", "--name", balanced]
            if (folder / "samples/desk_val.pt").is_file():
                command.append("--from-pack")
            subprocess.run([sys.executable, "-B", *command], cwd=folder, env=env, check=True)
        archive = build(Path(temp), review=True, review_name=name)
        archive.replace(output)
    print("Review archive:", output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Full run folder under runs/")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--readme", type=Path, required=True)
    parser.add_argument("--offline-images", action="store_true", help="Include the local ResNet-18 feature encoder")
    parser.add_argument("--balanced", help="Also include a named matched validation experiment")
    args = parser.parse_args()
    export(args.name, args.report, args.readme, args.offline_images, args.balanced)
