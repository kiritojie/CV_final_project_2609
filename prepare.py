"""Download ModelNet10, render each object and split by object ID."""

import argparse
import csv
import hashlib
import random
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2

from render import SIZE, render


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "ModelNet10.zip"
URL = "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
SHA256 = "9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51"
CACHE = ROOT / "cache"
VIEWS = CACHE / "views"
CLASSES = ["bathtub", "bed", "chair", "desk", "dresser",
           "monitor", "night_stand", "sofa", "table", "toilet"]


def check_archive():
    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        print("Downloading ModelNet10 from Princeton...")
        temp = ARCHIVE.with_suffix(".partial")
        urllib.request.urlretrieve(URL, temp)
        with temp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError("Incomplete ModelNet10 download")
        temp.replace(ARCHIVE)
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected ModelNet10 archive. Check the download.")


def load_views(sample_id):
    image = cv2.imread(str(VIEWS / (sample_id + ".png")), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (12 * SIZE, SIZE):
        raise ValueError(f"Missing or unreadable views for {sample_id}")
    return image.reshape(12, SIZE, SIZE)


def save_object(archive, name):
    sample_id = Path(name).stem
    file = VIEWS / (sample_id + ".png")
    if file.exists():
        images = load_views(sample_id)
    else:
        images = render(archive.read(name))
        # 每个物体一张长图，从上到下是 0°, 30°, ..., 330°。
        strip = images.reshape(12 * SIZE, SIZE)
        ok, data = cv2.imencode(".png", strip, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError(sample_id)
        temp = file.with_suffix(".part")
        temp.write_bytes(data.tobytes())
        temp.replace(file)

    if (images == 255).all(axis=(1, 2)).any():
        raise ValueError(f"Blank view for {sample_id}")
    label, split = name.split("/")[1:3]
    return dict(id=sample_id, label=label, split=split, views_sha256=hashlib.sha256(images).hexdigest())


def make_split(rows, seed=460):
    # 同一几何模型可能有两个文件名，甚至两个不同标签。
    # 官方测试集不动，训练侧有完全相同的 12 张图时去掉重复组。
    counts = Counter(r["views_sha256"] for r in rows)
    for row in rows:
        if row["split"] == "train" and counts[row["views_sha256"]] > 1:
            row["split"] = "excluded"

    rng = random.Random(seed)
    for label in CLASSES:
        group = [r for r in rows if r["label"] == label and r["split"] == "train"]
        rng.shuffle(group)
        for row in group[:round(0.1 * len(group))]:
            row["split"] = "val"
    return rows


def read_split():
    with (CACHE / "split.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def prepare(workers=6):
    check_archive()
    VIEWS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows = []
    with ZipFile(ARCHIVE) as archive:
        names = sorted(s for s in archive.namelist()
                       if s.startswith("ModelNet10/") and s.endswith(".off"))
        if len(names) != 4899 or len(set(Path(s).stem for s in names)) != len(names):
            raise ValueError("Unexpected object list")
        with ThreadPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(lambda s: save_object(archive, s), names), 1):
                rows.append(row)
                if i % 100 == 0 or i == len(names):
                    print(f"{i}/{len(names)} objects in {perf_counter() - start:.1f}s", flush=True)
    make_split(rows)
    with (CACHE / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(Counter(r["split"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    prepare(parser.parse_args().workers)
