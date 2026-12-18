"""Download ModelNet10, render each object and split by object ID."""

import argparse
import csv
import hashlib
import json
import random
import urllib.request
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

from render import SIZE, render
from split_groups import make_groups


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "ModelNet10.zip"
URL = "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
SHA256 = "9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51"
REFERENCE = "v2"
CACHE = ROOT / "cache" / REFERENCE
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
    # Windows 的 OpenCV 有时读不到中文路径。先让 Python 读文件，再解码图片。
    path = VIEWS / (sample_id + ".png")
    pixels = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if not pixels.size:
        raise ValueError(f"Empty image for {sample_id}")
    image = cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (12 * SIZE, SIZE):
        raise ValueError(f"Missing or unreadable views for {sample_id}")
    return image.reshape(12, SIZE, SIZE)


def rotation_key(images):
    """相机起点改变时，12 个视角只是循环移位。取同一个起点来做比较。"""
    keys = [hashlib.sha256(image).digest() for image in images]
    rotations = [keys[i:] + keys[:i] for i in range(len(keys))]
    first = min(rotations)
    return hashlib.sha256(b"".join(first)).hexdigest()


def read_mesh(archive, name):
    try:
        return archive.read(name)
    except (BadZipFile, zlib.error, EOFError):
        # 读取失败时先核对原始 ZIP，再用独立文件句柄重读一次。仍然失败就停止。
        print("Checking archive before retrying", name, flush=True)
        check_archive()
        with ZipFile(ARCHIVE) as retry:
            return retry.read(name)


def save_object(name, raw):
    sample_id = Path(name).stem
    file = VIEWS / (sample_id + ".png")
    if raw is None:
        images = load_views(sample_id)
    else:
        images = render(raw)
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
    # 背景像素为 255。保留每张图的完整轮廓，忽略表面明暗。
    masks = images < 255
    return dict(id=sample_id, label=label, split=split,
                views_sha256=hashlib.sha256(images).hexdigest(),
                rotated_pixels=rotation_key(images), mask_sha256=rotation_key(np.packbits(masks, axis=2)),
                areas=np.count_nonzero(masks, axis=(1, 2)))


def make_split(rows, seed=460):
    # 官方测试集不变。训练侧排除轮廓组内所有重复项，包括标签冲突的情况。
    counts = Counter(r["group"] for r in rows)
    for row in rows:
        if row["split"] == "train" and counts[row["group"]] > 1:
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


def split_digest():
    return hashlib.sha256((CACHE / "split.csv").read_bytes()).hexdigest()


def render_objects(archive, names, workers, use_cache):
    # 只有主线程读取压缩包。渲染任务按原顺序取回，避免打乱后面的随机划分。
    pending = deque()
    with ThreadPoolExecutor(workers) as pool:
        for name in names:
            cached = use_cache and (VIEWS / (Path(name).stem + ".png")).is_file()
            raw = None if cached else read_mesh(archive, name)
            pending.append(pool.submit(save_object, name, raw))
            # 限制排队的模型数量，不需要一次把全部网格读到内存。
            if len(pending) >= 8 * workers:
                yield pending.popleft().result()
        for task in pending:
            yield task.result()


def prepare(workers=6, fresh=False):
    check_archive()
    VIEWS.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "experiment.json").read_text())
    renderer = (ROOT / "render.py").read_text(encoding="utf-8")
    render_hash = hashlib.sha256(renderer.encode()).hexdigest()
    audit = CACHE / "audit.json"
    old = json.loads(audit.read_text()) if audit.exists() else {}
    use_cache = not fresh and old.get("renderer") == render_hash
    print("Checking saved views" if use_cache else "Rendering from CAD", flush=True)
    start = perf_counter()
    rows = []
    with ZipFile(ARCHIVE) as archive:
        names = sorted(s for s in archive.namelist()
                       if s.startswith("ModelNet10/") and s.endswith(".off"))
        if len(names) != 4899 or len(set(Path(s).stem for s in names)) != len(names):
            raise ValueError("Unexpected object list")
        for i, row in enumerate(render_objects(archive, names, workers, use_cache), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(names):
                print(f"{i}/{len(names)} objects in {perf_counter() - start:.1f}s", flush=True)
    print("Checking for overlapping objects", flush=True)
    pairs = make_groups(rows, load_views, config["silhouette_iou"])
    with (CACHE / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["first", "second", "iou", "shift", "reflected"])
        writer.writeheader()
        writer.writerows(pairs)
    make_split(rows, config["split_seed"])
    with (CACHE / "split.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    test_groups = {r["group"] for r in rows if r["split"] == "test"}
    excluded = [r for r in rows if r["split"] == "excluded"]
    report = dict(renderer=render_hash, archive=SHA256, split_seed=config["split_seed"],
                  split_sha256=split_digest(), counts=Counter(r["split"] for r in rows),
                  silhouette_iou=config["silhouette_iou"], matching_pairs=len(pairs),
                  test_groups=len(test_groups),
                  excluded_matching_test=sum(r["group"] in test_groups for r in excluded))
    audit.write_text(json.dumps(report, indent=2))
    print(report["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fresh", action="store_true", help="Rebuild all images from CAD")
    args = parser.parse_args()
    prepare(args.workers, args.fresh)
