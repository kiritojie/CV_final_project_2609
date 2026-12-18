"""练习用。在 CPU 上观察 max3_s17 的第一批数据，只更新一次，不保存权重。"""

import json

import torch
from torch import nn

from features import get_split
from model import ViewClassifier
from prepare import CACHE, ROOT
from train import random_views


def main():
    torch.set_num_threads(2)
    config = json.loads((ROOT / "experiment.json").read_text())
    data = torch.load(CACHE / "features.pt", weights_only=True)
    x, y, ids = get_split(data, "train", "cpu")

    # 与 train.py 一样，先打乱物体顺序，再为每个物体随机抽三个角度。
    torch.manual_seed(17)
    rng = torch.Generator().manual_seed(17)
    model = ViewClassifier("max")
    order = torch.randperm(len(x), generator=rng)
    batch = order[:config["batch_size"]]
    views = random_views(x, 3, rng)[batch]
    labels = y[batch]

    print("First training ID", ids[batch[0]])
    print("View features", list(views.shape))
    print("After max pooling", list(views.max(dim=1).values.shape))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    scores = model(views)
    loss = criterion(scores, labels)
    print("Class scores", list(scores.shape))
    print("Loss before update", loss.item())

    # 在 PyCharm 里给下面三行打断点，查看同一个权重和它的梯度。
    weight = model.classifier[1].weight
    optimizer.zero_grad()
    print("Weight before update", weight[0, 0].item())
    loss.backward()
    print("Gradient", weight.grad[0, 0].item())
    optimizer.step()
    print("Weight after update", weight[0, 0].item())

    # 再算一次相同样本的损失。这只能说明这批训练样本上的变化。
    with torch.no_grad():
        new_loss = criterion(model(views), labels)
        print("Loss on the same batch after update", new_loss.item())


if __name__ == "__main__":
    main()
