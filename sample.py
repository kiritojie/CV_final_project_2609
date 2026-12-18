"""Replay ten held-out examples using cached descriptors or the original meshes."""

import argparse
import csv
from zipfile import ZipFile

import torch

from features import encode, load_encoder
from model import load_head
from prepare import ARCHIVE, CACHE, CLASSES, ROOT, check_archive
from render import render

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


def save_pack():
    data = torch.load(CACHE / "features.pt", weights_only=True)
    ids, features = [], []
    for row in sample_rows():
        i = data["ids"].index(row["id"])
        if data["split"][i] != "test" or CLASSES[data["labels"][i]] != row["label"]:
            raise ValueError("Check sample ID and ground truth")
        ids.append(row["id"])
        features.append(data["features"][i])
    torch.save({"ids": ids, "features": torch.stack(features)}, SAMPLES / "features.pt")


def from_cad():
    check_archive()
    encoder = load_encoder("cuda" if torch.cuda.is_available() else "cpu")
    features = []
    with ZipFile(ARCHIVE) as archive:
        for row in sample_rows():
            path = f"ModelNet10/{row['label']}/test/{row['id']}.off"
            images = render(archive.read(path))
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


def replay(name="v1", raw=False, save=False):
    torch.set_num_threads(2)
    folder = ROOT / "runs" / name
    rows = predict(folder, from_cad() if raw else load_pack())
    expected = folder / "sample_predictions.csv"
    if save:
        write_predictions(expected, rows)
    else:
        with expected.open(encoding="utf-8") as f:
            reference = list(csv.DictReader(f))
        if len(rows) != len(reference):
            raise ValueError("Prediction count changed")
        for new, old in zip(rows, reference):
            for key in ("id", "truth", "run", "degrees", "prediction"):
                if new[key] != old[key]:
                    raise ValueError(f"Check {key} for {new['id']} in {new['run']}")
        print(f"Verified all {len(rows)} predictions against {expected.name}.")
    for r in rows:
        if r["id"] == "desk_0205":
            print(r["id"], r["truth"], r["run"], r["degrees"], "->", r["prediction"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="v1")
    parser.add_argument("--from-cad", action="store_true", help="Start from original OFF files")
    parser.add_argument("--make-pack", action="store_true", help="Select from the full feature cache")
    parser.add_argument("--save", action="store_true", help="Write reference predictions for this run")
    args = parser.parse_args()
    if args.make_pack:
        save_pack()
    replay(args.name, args.from_cad, args.save)
