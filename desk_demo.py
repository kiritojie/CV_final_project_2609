"""Build an offline viewer for the validation desks from the saved predictions."""

import argparse
import base64
import csv
import json

import cv2
import numpy as np

from desk_angles import ANGLES
from prepare import CLASSES, ROOT, load_views
from tools.check_desks import check


def add_experiment(data, config, other):
    folder = ROOT / "runs" / other
    settings = json.loads((folder / "config.json").read_text())
    if settings["split_sha256"] != config["split_sha256"] or settings["layouts"] != ANGLES:
        raise ValueError("The training layouts or split do not match")
    with np.load(folder / "validation.npz") as saved:
        np.testing.assert_array_equal(saved["seeds"], data["seeds"])
        np.testing.assert_array_equal(saved["layouts"], list(ANGLES))
        mask = saved["labels"] == CLASSES.index("desk")
        names = saved["ids"][mask]
        np.testing.assert_array_equal(names, list(data["desks"]))
        pred = saved["predictions"][:, :, :, mask, :]
        for i, obj in enumerate(names):
            data["desks"][obj]["balanced"] = pred[:, :, :, i, :].tolist()
    data.update(balanced=other, classes=CLASSES)


def add_swap(data, name):
    from tools.check_swap import check, read_rows

    rows = read_rows(ROOT / "experiments/desk_swap" / name / "decisions.csv")
    check(name, rows)
    data["swap"] = {}
    for row in rows:
        key = "-".join([row["id"], row["seed"], row["start"]])
        scores = {k: float(row["p_desk_" + k]) for k in ["adjacent", "pair", "opposite"]}
        data["swap"][key] = dict(pair=row["pair"], scores=scores)

    # Also support changing the third offset if the ten-position results exist.
    sweep = ROOT / "experiments/desk_swap" / name / "sweep.csv"
    if sweep.is_file():
        from desk_sweep import OFFSETS, totals

        positions = read_rows(sweep)
        totals(positions, rows)
        data["positions"] = OFFSETS
        for row in positions:
            key = "-".join([row["id"], row["seed"], row["start"]])
            data["swap"][key]["views"] = {d: [row[f"view_{d}"], float(row[f"p_{d}"])] for d in OFFSETS}


def build(name, other=None, swap=False):
    check(name)
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    desks = {}
    with (folder / "desk_predictions.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            obj = row["id"]
            if obj not in desks:
                images = []
                for img in load_views(obj):
                    ok, png = cv2.imencode(".png", img)
                    if not ok:
                        raise ValueError(f"Unable to encode {obj}")
                    images.append(base64.b64encode(png).decode("ascii"))
                desks[obj] = {"images": images, "predictions": {}}
            key = "-".join([row["seed"], row["layout"], row["start"]])
            desks[obj]["predictions"][key] = row["prediction"]

    data = dict(name=name, desks=desks, angles=ANGLES, seeds=config["seeds"])
    if other:
        add_experiment(data, config, other)
    if swap:
        add_swap(data, name)
    template = (ROOT / "desk_template.html").read_text(encoding="utf-8")
    suffix = "_" + other if other else ""
    if swap:
        suffix += "_swap"
    output = ROOT / "demo_data" / f"Desks_{name}{suffix}.html"
    output.parent.mkdir(exist_ok=True)
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print("Open", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--balanced", help="Optional second run with matched image counts")
    parser.add_argument("--swap", action="store_true", help="Include the retained-pair comparison")
    args = parser.parse_args()
    build(args.name, args.balanced, args.swap)
