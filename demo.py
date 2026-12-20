"""Build a private, self-contained HTML explorer from the seed 17 checkpoints."""

import argparse
import base64
import json
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from model import all_triples, load_head
from prepare import ARCHIVE, CLASSES, ROOT, VIEWS, check_archive, load_views, read_mesh
from tools.run_names import MAIN
from render import read_off, render
from sample import load_pack, sample_rows


def b64(data):
    return base64.b64encode(data).decode("ascii")


def object_graphics(archive, row):
    sample_id = row["id"]
    raw = read_mesh(archive, f"ModelNet10/{row['label']}/test/{sample_id}.off")
    vertices, faces = read_off(raw)
    # Only the interactive preview uses quantized geometry. Inference uses the original images.
    points = np.round(vertices[faces] * 32767).astype("<i2")
    if (VIEWS / (sample_id + ".png")).exists():
        views = load_views(sample_id)
    else:
        views = render(raw)
    pngs = [b64(cv2.imencode(".png", img)[1]) for img in views]
    shifted = render(raw, range(15, 360, 30))
    extra = [b64(cv2.imencode(".png", img)[1]) for img in shifted]
    return dict(mesh=b64(points), png=pngs, shifted=extra)


@torch.no_grad()
def predictions(heads, features):
    groups = all_triples()
    x = features[torch.tensor(groups)]
    labels = []
    for model in heads:
        top = model(x).softmax(1).max(1)
        labels.append(list(zip(top.indices.tolist(), top.values.tolist())))
    weights = heads[-1].view_weights(x).tolist()
    result = {}
    for i, group in enumerate(groups):
        key = "-".join(map(str, group))
        result[key] = {"models": [[CLASSES[v[i][0]], round(v[i][1], 6)] for v in labels],
                       "weights": [round(p, 6) for p in weights[i]]}
    return result


def build(name=MAIN):
    check_archive()
    folder = ROOT / "runs" / name
    torch.set_num_threads(2)
    heads = [load_head(folder / f"{method}_s17.pt") for method in ["max3", "mean3", "attention3"]]
    features = load_pack()
    examples = []
    with ZipFile(ARCHIVE) as archive:
        for i, row in enumerate(sample_rows()):
            entry = object_graphics(archive, row)
            entry.update(row)
            entry["pred"] = predictions(heads, features[i, ::2])
            entry["shiftedPred"] = predictions(heads, features[i, 1::2])
            examples.append(entry)
    plots = {key: b64((folder / "figures" / (key + ".png")).read_bytes())
             for key in ["loss", "angles", "counts", "confusion", "rotation"]}
    results = json.loads((folder / "summary.json").read_text())
    rotation = json.loads((folder / "rotation.json").read_text())
    data = dict(objects=examples, results=results, rotation=rotation, plots=plots, run=name)
    template = (ROOT / "demo_template.html").read_text(encoding="utf-8")
    template = template.replace("/*LANGUAGE*/", (ROOT / "tools/language.js").read_text(encoding="utf-8"))
    output = ROOT / "demo_data" / f"ViewFusion_{name}.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))),
                      encoding="utf-8")
    print("Open", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MAIN)
    build(parser.parse_args().name)
