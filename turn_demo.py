"""Build an offline turn-by-turn viewer from the ten local sheets and the saved predictions."""

import argparse
import base64
import json

import numpy as np
import torch

from model import load_head, predict_groups
from prepare import CLASSES, ROOT
from sample import SAMPLES, load_pack, sample_rows
from tools.run_names import MAIN
from turn_check import LAYOUTS, analyze, csv_text, read_csv


def check_samples(name, predictions):
    # 直接按每 15° 一张的样例图顺序取三张，和保存的预测逐项核对。
    features = load_pack()
    folder = ROOT / "runs" / name
    ids = [r["id"] for r in read_csv(folder / "per_object.csv")]
    index = [ids.index(r["id"]) for r in sample_rows()]
    seeds = json.loads((folder / "config.json").read_text())["seeds"]
    for i, seed in enumerate(seeds):
        head = load_head(folder / f"max3_s{seed}.pt")
        for layout, step in [("adjacent", 2), ("uniform", 8)]:
            groups = [(a, (a + step) % 24, (a + 2 * step) % 24) for a in range(24)]
            labels = predict_groups(head, features, groups)
            np.testing.assert_array_equal(labels.numpy(), predictions[layout][i, index, :])
    print(f"Matched {len(index)*len(seeds)*2*24} sample labels across 24 starts.")
    return index, seeds


def build(name):
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Use a run name with letters, digits, underscores or hyphens")
    torch.set_num_threads(2)
    rows, predictions, _, low, high = analyze(ROOT, name)
    index, seeds = check_samples(name, predictions)
    samples = {}
    for row, i in zip(sample_rows(), index):
        obj = row["id"]
        sheet = (SAMPLES / "images" / (obj + ".png")).read_bytes()
        item = dict(label=row["label"], sheet="data:image/png;base64," + base64.b64encode(sheet).decode())
        for layout in LAYOUTS:
            item[layout] = predictions[layout][:, i, :].tolist()
        samples[obj] = item

    counts = {layout: [r for r in rows if r["layout"] == layout] for layout in LAYOUTS}
    data = dict(samples=samples, classes=CLASSES, seeds=seeds, rows=counts, ci=[low, high],
                script=(ROOT / "turn_check.py").read_text(encoding="utf-8"), csv=csv_text(rows))
    template = (ROOT / "turn_template.html").read_text(encoding="utf-8")
    template = template.replace("/*LANGUAGE*/", (ROOT / "tools/language.js").read_text(encoding="utf-8"))
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    html = template.replace("<!--RUN-->", name).replace("/*DATA*/", payload)
    path = ROOT / "demo_data" / f"Turns_{name}.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(html, encoding="utf-8")
    print("Open", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=MAIN)
    build(parser.parse_args().name)
