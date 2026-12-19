"""Build an offline viewer for the validation desks from the saved predictions."""

import argparse
import base64
import csv
import json

import cv2

from desk_angles import ANGLES
from prepare import ROOT, load_views
from tools.check_desks import check


def build(name):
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
    template = (ROOT / "desk_template.html").read_text(encoding="utf-8")
    output = ROOT / "demo_data" / f"Desks_{name}.html"
    output.parent.mkdir(exist_ok=True)
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print("Open", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    build(parser.parse_args().name)
