"""练习：固定三张图，只用验证集比较自己选的角度。需要本机特征缓存。"""

import argparse

import torch

from features import get_split, load_features
from model import load_head
from prepare import REFERENCE, ROOT


def make_layouts(angles):
    # 验证集沿用训练时的 12 个相机位置，每格 30°。
    if len(angles) != 3 or len(set(angles)) != 3:
        raise ValueError("Choose three different angles")
    if any(a not in range(0, 360, 30) for a in angles):
        raise ValueError("Use multiples of 30 degrees from 0 to 330")

    layouts = []
    for start in range(12):
        group = []
        for angle in angles:
            index = (angle // 30 + start) % 12
            group.append(index)
        layouts.append(group)
    return layouts


@torch.no_grad()
def accuracy(model, x, y, angles):
    correct = 0
    layouts = make_layouts(angles)
    for group in layouts:
        scores = model(x[:, group])
        prediction = scores.argmax(dim=1)
        correct += (prediction == y).sum().item()
    return correct / (len(y) * len(layouts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--angles", nargs=3, type=int, default=[0, 60, 120])
    parser.add_argument("--name", default=REFERENCE)
    args = parser.parse_args()

    torch.set_num_threads(2)
    x, y, _ = get_split(load_features(), "val", "cpu")
    model = load_head(ROOT / "runs" / args.name / "max3_s17.pt")
    print("Validation only | max3_s17 | objects", len(y))
    for angles in [[0, 30, 60], args.angles, [0, 120, 240]]:
        result = accuracy(model, x, y, angles)
        print(angles, f"{result:.2%}")


if __name__ == "__main__":
    main()
