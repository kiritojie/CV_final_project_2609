"""Replay ten held-out objects from feature vectors, PNG sheets or CAD files."""

import argparse
import csv
import math
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from features import encode, load_encoder, load_features
from model import load_head
from prepare import ARCHIVE, CLASSES, REFERENCE, ROOT, check_archive, load_views
from render import SIZE, render

SAMPLES = ROOT / "samples"
SETTINGS = [
    ("max1", [0]),
    ("max3", [0, 1, 2]),
    ("max3", [0, 4, 8]),
    ("mean3", [0, 4, 8]),
    ("attention3", [0, 4, 8]),
]


def sample_rows():
    with (SAMPLES / "ids.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_sheet(path, images):
    # 每行放 4 张原尺寸图片，先从左到右，再从上到下，每次加 30°。
    rows = [np.hstack(images[i:i+4]) for i in (0, 4, 8)]
    ok, png = cv2.imencode(".png", np.vstack(rows))
    if not ok:
        raise OSError(f"Cannot save {path.name}")
    path.write_bytes(png.tobytes())


def read_sheet(path):
    sheet = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if sheet is None or sheet.shape != (3*SIZE, 4*SIZE):
        raise ValueError(f"Expected a 4 by 3 sheet of {SIZE}-pixel views in {path.name}")
    images = []
    for row in np.vsplit(sheet, 3):
        images.extend(np.hsplit(row, 4))
    return np.stack(images)


def save_pack():
    data = load_features()
    folder = SAMPLES / "images"
    folder.mkdir(exist_ok=True)
    ids, features = [], []
    for row in sample_rows():
        i = data["ids"].index(row["id"])
        if data["split"][i] != "test" or CLASSES[data["labels"][i]] != row["label"]:
            raise ValueError("Check sample ID and ground truth")
        ids.append(row["id"])
        features.append(data["features"][i])
        write_sheet(folder / (row["id"] + ".png"), load_views(row["id"]))
    torch.save({"ids": ids, "features": torch.stack(features)}, SAMPLES / "features.pt")


def from_images():
    encoder = load_encoder("cuda" if torch.cuda.is_available() else "cpu")
    features = []
    for row in sample_rows():
        images = read_sheet(SAMPLES / "images" / (row["id"] + ".png"))
        features.append(encode(encoder, images))
    return torch.stack(features)


def from_cad():
    check_archive()
    folder = SAMPLES / "images"
    folder.mkdir(exist_ok=True)
    encoder = load_encoder("cuda" if torch.cuda.is_available() else "cpu")
    features = []
    with ZipFile(ARCHIVE) as archive:
        for row in sample_rows():
            path = f"ModelNet10/{row['label']}/test/{row['id']}.off"
            images = render(archive.read(path))
            write_sheet(folder / (row["id"] + ".png"), images)
            features.append(encode(encoder, images))
    return torch.stack(features)


def load_pack():
    if not (SAMPLES / "features.pt").exists():
        print("Building held-out features from the official ModelNet10 meshes...")
        features = from_cad()
        torch.save({"ids": [r["id"] for r in sample_rows()], "features": features},
                   SAMPLES / "features.pt")
    data = torch.load(SAMPLES / "features.pt", map_location="cpu", weights_only=True)
    if data["ids"] != [r["id"] for r in sample_rows()]:
        raise ValueError("Sample order differs from the saved pack")
    if data["features"].shape != (len(data["ids"]), 12, 512):
        raise ValueError("Expected 12 feature vectors per sample")
    return data["features"]


@torch.no_grad()
def predict(folder, x):
    rows = []
    samples = sample_rows()
    for method, indices in SETTINGS:
        run = method + "_s17"
        head = load_head(folder / (run + ".pt"))
        scores = head(x[:, indices])
        probs = torch.softmax(scores, dim=1)
        angles = " ".join(str(30*i) for i in indices)
        for i, sample in enumerate(samples):
            label = int(probs[i].argmax())
            rows.append(dict(id=sample["id"], truth=sample["label"], run=run,
                             degrees=angles, prediction=CLASSES[label],
                             probability=f"{probs[i, label].item():.6f}"))
    return rows


def write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_rows(rows, reference):
    if len(rows) != len(reference):
        raise ValueError("Prediction count changed")
    for new, old in zip(rows, reference):
        for key in ("id", "truth", "run", "degrees", "prediction"):
            if new[key] != old[key]:
                raise ValueError(f"Check {key} for {new['id']} in {new['run']}")
        # CPU 与 GPU 的卷积运算存在小量浮点差异。
        if not math.isclose(float(new["probability"]), float(old["probability"]), abs_tol=0.0001):
            raise ValueError(f"Check score for {new['id']} in {new['run']}")


def replay(name=REFERENCE, source="features", save=False):
    torch.set_num_threads(2)
    folder = ROOT / "runs" / name
    if source == "cad":
        features = from_cad()
    elif source == "images":
        features = from_images()
    else:
        features = load_pack()
    rows = predict(folder, features)
    expected = folder / "sample_predictions.csv"
    if save:
        if expected.exists():
            raise FileExistsError("Predictions already exist. Omit --save to check them.")
        write_predictions(expected, rows)
    else:
        with expected.open(encoding="utf-8") as f:
            reference = list(csv.DictReader(f))
        compare_rows(rows, reference)
        print(f"Verified {len(rows)} labels and scores against {expected.name}.")
    for r in rows:
        if r["id"] == "desk_0205":
            print(r["id"], r["truth"], r["run"], r["degrees"], "->", r["prediction"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=REFERENCE)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--from-cad", dest="source", action="store_const", const="cad")
    inputs.add_argument("--from-images", dest="source", action="store_const", const="images")
    inputs.add_argument("--make-pack", action="store_true", help="Select from the full feature cache")
    parser.set_defaults(source="features")
    parser.add_argument("--save", action="store_true", help="Write reference predictions for this run")
    args = parser.parse_args()
    if args.make_pack:
        save_pack()
    replay(args.name, args.source, args.save)
