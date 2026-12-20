"""在 PyCharm 里直接运行。默认从测试包读取 desk_0205 的三个视角。"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from features import encode
from model import load_head
from offline_encoder import sample_encoder
from prepare import ROOT, CLASSES
from tools.run_names import MAIN
from render import SIZE
from sample import load_pack, read_sheet, sample_rows


def angle_indices(angles):
    if len(angles) != 3 or len(set(angles)) != 3:
        raise ValueError("Choose three different angles")
    if any(a not in range(0, 360, 15) for a in angles):
        raise ValueError("Use 0, 15, ..., 345 degrees")
    return [a // 15 for a in angles]


def read_input(path, angles):
    """接受一张 224 × 224 灰度图，或者一张含 24 个视角的样例图。"""
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f"Empty image: {path.name}")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Cannot decode this image")
    if image.shape == (SIZE, SIZE):
        images = image[None, :, :]
    else:
        images = read_sheet(path)[angle_indices(angles)]
    encoder = sample_encoder("cpu")
    return encode(encoder, images)


@torch.no_grad()
def show_example(sample_id, angles, name=MAIN, image=None):
    if image is None:
        rows = sample_rows()
        ids = [r["id"] for r in rows]
        if sample_id not in ids:
            raise ValueError("Choose an object from samples/ids.csv")
        i = ids.index(sample_id)
        views = load_pack()[i, angle_indices(angles)]
        print("Object", sample_id, "  Ground truth", rows[i]["label"])
    else:
        views = read_input(image, angles)
        print("Input", image.name)

    # 补上 batch 维度。一张图用单视角基线，三张图比较三种融合方法。
    x = views.unsqueeze(0)
    if len(views) == 1:
        methods = ["max1"]
    else:
        methods = ["max3", "mean3", "attention3"]
        print("Views (degrees)", angles)

    for method in methods:
        run = method + "_s17"
        model = load_head(ROOT / "runs" / name / (run + ".pt"))
        scores = model(x)
        probabilities = torch.softmax(scores, dim=1)
        label = int(probabilities.argmax(dim=1).item())
        print(f"{run:16} {CLASSES[label]:12} {probabilities[0, label]:.1%}")
        if method == "attention3":
            weights = model.view_weights(x)[0]
            for angle, weight in zip(angles, weights):
                print(f"  {angle:3} deg   weight {weight:.1%}")


def main():
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--id", default="desk_0205")
    inputs.add_argument("--image", type=Path, help="Single 224 x 224 image or a sample view sheet")
    parser.add_argument("--angles", nargs=3, type=int, default=[0, 120, 240])
    parser.add_argument("--name", default=MAIN)
    args = parser.parse_args()
    torch.set_num_threads(2)
    show_example(args.id, args.angles, args.name, args.image)


if __name__ == "__main__":
    main()
