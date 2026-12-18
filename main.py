"""在 PyCharm 直接运行，默认查看 desk_0205 的三个视角。"""

import argparse

import torch

from model import load_head
from prepare import ROOT, CLASSES
from sample import load_pack, sample_rows


def angle_indices(angles):
    if len(set(angles)) != 3 or any(a not in range(0, 360, 30) for a in angles):
        raise ValueError("Choose three different angles from 0, 30, ..., 330.")
    return [a // 30 for a in angles]


@torch.no_grad()
def show_example(sample_id, angles, name="v1"):
    rows = sample_rows()
    ids = [r["id"] for r in rows]
    if sample_id not in ids:
        raise ValueError("Choose an object from samples/ids.csv")
    i = ids.index(sample_id)
    indices = angle_indices(angles)
    x = load_pack()[i, indices].unsqueeze(0)  # [1, 3, 512]
    print("Object", sample_id, "  Ground truth", rows[i]["label"])
    print("Views (degrees)", angles)

    for method in ["max", "mean", "attention"]:
        path = ROOT / "runs" / name / f"{method}3_s17.pt"
        model = load_head(path)
        scores = model(x)
        probabilities = torch.softmax(scores, dim=1)
        label = int(probabilities.argmax(dim=1).item())
        print(f"{method:10} {CLASSES[label]:12} {probabilities[0, label]:.1%}")
        if method == "attention":
            weights = model.view_weights(x)[0]
            for angle, weight in zip(angles, weights):
                print(f"  {angle:3} deg   weight {weight:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="desk_0205")
    parser.add_argument("--angles", nargs=3, type=int, default=[0, 120, 240])
    parser.add_argument("--name", default="v1")
    args = parser.parse_args()
    show_example(args.id, args.angles, args.name)
