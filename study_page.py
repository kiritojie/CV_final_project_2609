"""Rebuild the bilingual page for the recorded study using the original CSV files."""

import csv
import json
from pathlib import Path

from desk_sweep import run
from tools.run_names import MAIN, MATCHED
from turn_check import analyze


ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def matrix():
    rows = read_rows(ROOT / "runs" / MATCHED / "scores.csv")
    layouts = ["adjacent", "opposite", "uniform"]
    result = {}
    for subset in ["all", "desk"]:
        grid = []
        for train in layouts:
            cells = []
            for view in layouts:
                group = [r for r in rows if (r["subset"], r["train"], r["view"]) == (subset, train, view)]
                if len(group) != 3:
                    raise ValueError("Expected one score for each of the three seeds")
                cells.append([sum(int(r[k]) for r in group) for k in ["correct", "total"]])
            grid.append(cells)
        result[subset] = grid
    return result


def history(name, expected):
    rows = read_rows(ROOT / "runs" / name / "history.csv")
    if len(rows) != expected:
        raise ValueError("Check the number of training records")
    result = {}
    for row in rows:
        values = [float(row["train_loss"])]
        if "correct" in row:
            values.extend([int(row["correct"]), int(row["total"])])
            if abs(float(row["val_accuracy"]) - values[1] / values[2]) > 1e-8:
                raise ValueError("Validation accuracy differs from the counts")
        series = result.setdefault(row["run"], [])
        if len(series) + 1 != int(row["epoch"]):
            raise ValueError("Unexpected epoch number")
        series.append(values)
    return result


def local_files(folder):
    # A public checkout only shows links to available files.
    choices = {
        "DeskLab.html": f"demo_data/Desks_{MAIN}_{MATCHED}_swap.html",
        "TurnLab.html": f"demo_data/Turns_{MAIN}.html",
        "Explorer.html": f"demo_data/ViewFusion_{MAIN}.html",
    }
    for name in ["ViewFusion.pdf", "ViewFusion_edit.html", "SHA256SUMS.txt", "samples/images/desk_0205.png"]:
        choices[name] = name
    result = {}
    for name, other in choices.items():
        path = name if (folder / name).is_file() else other
        result[name] = path if (folder / path).is_file() else None
    return result


def build(folder=ROOT):
    # The written comparisons refer to these two runs. Other logs can be opened in the page.
    if MAIN != "run_20261220_100312" or MATCHED != MAIN + "_balanced":
        raise ValueError("Use the recorded runs for this page")
    analyze(ROOT, MAIN)
    logs = {MAIN: history(MAIN, 840), MATCHED: history(MATCHED, 324)}
    html = (ROOT / "study_template.html").read_text(encoding="utf-8")
    html = html.replace("/*LANGUAGE*/", (ROOT / "tools/language.js").read_text(encoding="utf-8"))
    for key, data in [("LAYOUT_SCORES", matrix()), ("POSITIONS", run(MAIN)),
                      ("HISTORY", logs), ("LOCAL", local_files(folder))]:
        text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        html = html.replace("/*" + key + "*/", text)
    return html


if __name__ == "__main__":
    page = ROOT / "ViewFusion_local.html"
    page.write_text(build(), encoding="utf-8")
    print("Open", page)
