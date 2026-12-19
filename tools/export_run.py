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
        "demo.py", "demo_template.html", "practice.py", "read_log.py", "learn_step.py",
        "test_viewfusion.py", "check_env.py", "inspect_views.py", "tools/check_runs.py", "tools/check_results.py",
        "desk_angles.py", "tools/check_desks.py",
        "tools/download_data.py", "requirements-windows.txt", "experiment.json", "PROTOCOL.md",
        "cache/v2/audit.json", "cache/v2/split.csv", "cache/v2/pairs.csv",
        "samples/ids.csv", "samples/features24.pt", f"configs/{name}.csv",
    ]
    paths = [Path(f) for f in files]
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
    return paths


def export(name, report, readme):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Choose a single directory inside runs/")
    if report.suffix.lower() != ".pdf" or not report.read_bytes().startswith(b"%PDF-"):
        raise ValueError("Choose the report PDF")
    output = ROOT / "dist" / f"ViewFusion_{name}_review.zip"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "submission"
        folder.mkdir()
        for path in files_for_run(name):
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
        for command in [["tools/check_runs.py", "--source"], ["tools/check_results.py"], ["sample.py"]]:
            subprocess.run([sys.executable, "-B", *command, "--name", name],
                           cwd=folder, env=env, check=True)
        if (folder / "samples/desk_val.pt").is_file():
            for command in [["tools/check_desks.py"], ["desk_angles.py", "--from-pack"]]:
                subprocess.run([sys.executable, "-B", *command, "--name", name],
                               cwd=folder, env=env, check=True)
        archive = build(Path(temp), review=True, review_name=name)
        archive.replace(output)
    print("Review archive:", output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Full run folder under runs/")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--readme", type=Path, required=True)
    args = parser.parse_args()
    export(args.name, args.report, args.readme)
