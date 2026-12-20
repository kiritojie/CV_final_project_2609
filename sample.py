"""Replay ten held-out objects from feature vectors, PNG sheets or CAD files."""

import argparse
import csv
import hashlib
import math
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from features import encode, load_features
from model import load_head, save_torch
from offline_encoder import sample_encoder
from prepare import ARCHIVE, CACHE, CLASSES, ROOT, check_archive, load_views, read_mesh
from tools.run_names import MAIN
from render import SIZE, render

SAMPLES = ROOT / "samples"
PACK = SAMPLES / "features24.pt"
IMAGE_INDEX = SAMPLES / "image_hashes.csv"
SAMPLE_ANGLES = range(0, 360, 15)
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
    # 样例把原始与偏转后的视角交错排放。4 行 6 列，每次加 15°。
    rows = [np.hstack(images[i:i+6]) for i in (0, 6, 12, 18)]
    ok, png = cv2.imencode(".png", np.vstack(rows))
    if not ok:
        raise OSError(f"Cannot save {path.name}")
    path.write_bytes(png.tobytes())


def read_sheet(path):
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f"Empty image: {path.name}")
    sheet = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if sheet is None or sheet.shape != (4*SIZE, 6*SIZE):
        raise ValueError(f"Expected a 6 by 4 sheet of {SIZE}-pixel views in {path.name}")
    images = []
    for row in np.vsplit(sheet, 4):
        images.extend(np.hsplit(row, 6))
    return np.stack(images)


def keep_sheet(path, images):
    if not path.exists():
        write_sheet(path, images)
    elif not np.array_equal(read_sheet(path), images):
        raise ValueError(f"{path.name} differs from its CAD render. Original file kept.")


def read_images():
    # 即使用离线特征，也先确认压缩包里的样本图与原始 24 个视角一致。
    rows = sample_rows()
    if IMAGE_INDEX.exists():
        with IMAGE_INDEX.open(encoding="utf-8") as file:
            checks = list(csv.DictReader(file))
        if [(r["id"], r["label"]) for r in checks] != [(r["id"], r["label"]) for r in rows]:
            raise ValueError("The image index and sample IDs or labels disagree")
    else:
        checks = None
    images = []
    for i, row in enumerate(rows):
        obj = row["id"]
        array = read_sheet(SAMPLES / "images" / (obj + ".png"))
        if checks is not None and hashlib.sha256(array).hexdigest() != checks[i]["pixels_sha256"]:
            raise ValueError(f"Check the pixels or view order in {obj}.png")
        images.append(array)
    return images


def index_images(rows, images):
    with IMAGE_INDEX.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "label", "pixels_sha256"])
        for row, array in zip(rows, images, strict=True):
            writer.writerow([row["id"], row["label"], hashlib.sha256(array).hexdigest()])


def save_pack():
    data = load_features()
    shifted = torch.load(CACHE / "shift_15.pt", map_location="cpu", weights_only=True)
    if (shifted["split_sha256"] != data["split_sha256"] or shifted["encoder"] != data["encoder"]):
        raise ValueError("Run rotation.py again with the current feature cache.")
    folder = SAMPLES / "images"
    folder.mkdir(exist_ok=True)
    ids, features, sheets = [], [], []
    with ZipFile(ARCHIVE) as archive:
        for row in sample_rows():
            sample_id = row["id"]
            i = data["ids"].index(sample_id)
            j = shifted["ids"].index(sample_id)
            if data["split"][i] != "test" or CLASSES[data["labels"][i]] != row["label"]:
                raise ValueError("Check sample ID and ground truth")
            ids.append(sample_id)
            # 偶数位置来自训练用的相机角度。奇数位置来自新的测试角度。
            x = torch.empty(24, 512)
            x[::2] = data["features"][i]
            x[1::2] = shifted["features"][j]
            features.append(x)
            images = np.empty((24, SIZE, SIZE), dtype=np.uint8)
            images[::2] = load_views(sample_id)
            raw = read_mesh(archive, f"ModelNet10/{row['label']}/test/{sample_id}.off")
            images[1::2] = render(raw, range(15, 360, 30))
            keep_sheet(folder / (sample_id + ".png"), images)
            sheets.append(images)
    if not IMAGE_INDEX.exists():
        index_images(sample_rows(), sheets)
    read_images()
    save_torch({"ids": ids, "features": torch.stack(features)}, PACK)


def from_images():
    sheets = read_images()
    encoder = sample_encoder("cuda" if torch.cuda.is_available() else "cpu")
    return torch.stack([encode(encoder, images) for images in sheets])


def from_cad():
    check_archive()
    folder = SAMPLES / "images"
    folder.mkdir(exist_ok=True)
    encoder = sample_encoder("cuda" if torch.cuda.is_available() else "cpu")
    features = []
    sheets = []
    with ZipFile(ARCHIVE) as archive:
        for row in sample_rows():
            path = f"ModelNet10/{row['label']}/test/{row['id']}.off"
            images = render(read_mesh(archive, path), SAMPLE_ANGLES)
            path = folder / (row["id"] + ".png")
            keep_sheet(path, images)
            sheets.append(images)
            features.append(encode(encoder, images))
    if not IMAGE_INDEX.exists():
        index_images(sample_rows(), sheets)
    read_images()
    return torch.stack(features)


def load_pack():
    if IMAGE_INDEX.is_file() and PACK.is_file():
        read_images()
    if not PACK.exists():
        have_images = all((SAMPLES / "images" / (r["id"] + ".png")).exists() for r in sample_rows())
        features = from_images() if have_images else from_cad()
        save_torch({"ids": [r["id"] for r in sample_rows()], "features": features}, PACK)
    data = torch.load(PACK, map_location="cpu", weights_only=True)
    if data["ids"] != [r["id"] for r in sample_rows()]:
        raise ValueError("Sample order differs from the saved pack")
    if (data["features"].shape != (len(data["ids"]), 24, 512)
            or not torch.isfinite(data["features"]).all()):
        raise ValueError("Expected 24 finite feature vectors per sample")
    return data["features"]


@torch.no_grad()
def predict_grid(folder, x, offset):
    rows = []
    samples = sample_rows()
    for method, indices in SETTINGS:
        run = method + "_s17"
        head = load_head(folder / (run + ".pt"))
        scores = head(x[:, indices])
        probs = torch.softmax(scores, dim=1)
        angles = " ".join(str(30*i + offset) for i in indices)
        for i, sample in enumerate(samples):
            label = int(probs[i].argmax())
            rows.append(dict(id=sample["id"], truth=sample["label"], run=run,
                             degrees=angles, prediction=CLASSES[label],
                             probability=f"{probs[i, label].item():.6f}"))
    return rows


def predict(folder, features):
    original = predict_grid(folder, features[:, ::2], 0)
    shifted = predict_grid(folder, features[:, 1::2], 15)
    return original + shifted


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


def replay(name=MAIN, source="features", save=False):
    torch.set_num_threads(2)
    folder = ROOT / "runs" / name
    if source == "cad":
        features = from_cad()
    elif source == "images":
        features = from_images()
    else:
        features = load_pack()
    if source != "features" and PACK.is_file():
        reference = load_pack()
        error = (features - reference).abs().amax(dim=(1, 2))
        if not torch.isfinite(error).all() or error.max() > 0.0001:
            obj = sample_rows()[int(error.argmax())]["id"]
            raise ValueError(f"Image features do not match the saved pack for {obj}")
        print(f"Matched all {len(features)*24} views, maximum feature difference {error.max():.7f}.")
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
    parser.add_argument("--name", default=MAIN)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--from-cad", dest="source", action="store_const", const="cad")
    inputs.add_argument("--from-images", dest="source", action="store_const", const="images")
    inputs.add_argument("--make-pack", action="store_true", help="Select from the full feature cache")
    parser.set_defaults(source="features")
    parser.add_argument("--save", action="store_true", help="Write reference predictions for this run")
    args = parser.parse_args()
    if args.save and (ROOT / "runs" / args.name / "sample_predictions.csv").exists():
        parser.error("Results exist. Omit --save to verify without replacing them.")
    if args.make_pack:
        save_pack()
    replay(args.name, args.source, args.save)
