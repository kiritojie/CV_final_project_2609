"""View selection and the trainable part of ViewFusion."""

from itertools import combinations

import torch
from torch import nn


def spaced_views(count):
    """从 12 个角度等间隔选 count 个。只返回不重复的起点。"""
    if count not in (1, 2, 3, 4, 6, 12):
        raise ValueError("Choose a divisor of 12")
    step = 12 // count
    return [tuple(range(start, 12, step)) for start in range(step)]


def adjacent_views():
    return [tuple(sorted([i, (i + 1) % 12, (i + 2) % 12])) for i in range(12)]


def all_triples():
    return list(combinations(range(12), 3))


class ViewClassifier(nn.Module):
    """Use the same linear classifier structure after each pooling method."""

    def __init__(self, pooling):
        super().__init__()
        self.pooling = pooling
        self.classifier = nn.Sequential(
            nn.LayerNorm(512, elementwise_affine=False),
            nn.Linear(512, 10),
        )
        if pooling == "attention":
            self.score = nn.Sequential(
                nn.LayerNorm(512, elementwise_affine=False),
                nn.Linear(512, 32),
                nn.Tanh(),
                nn.Linear(32, 1, bias=False),
            )

    def view_weights(self, x):
        # 每个视角得到一个分数，在视角这一维上做 softmax。
        return torch.softmax(self.score(x).squeeze(-1), dim=1)

    def forward(self, x):
        # x 的形状为 [batch, views, 512]。每件物体只输出一组类别分数。
        if self.pooling == "max":
            fused = x.max(dim=1).values
        elif self.pooling == "mean":
            fused = x.mean(dim=1)
        elif self.pooling == "attention":
            weights = self.view_weights(x)
            fused = (x * weights.unsqueeze(-1)).sum(dim=1)
        else:
            raise ValueError("Unknown pooling method")
        return self.classifier(fused)


def load_head(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ViewClassifier(saved["pooling"])
    model.load_state_dict(saved["weights"])
    return model.to(device).eval()


@torch.no_grad()
def predict_groups(model, x, groups):
    """Return one prediction per object and camera group, without voting."""
    indices = torch.tensor(groups, device=x.device)
    k = indices.shape[1]
    labels = []
    for batch in x.split(32):
        views = batch[:, indices].reshape(-1, k, 512)
        logits = model(views)
        labels.append(logits.argmax(dim=1).reshape(len(batch), len(groups)))
    return torch.cat(labels)


def save_torch(data, path):
    # 统一传入打开的文件，避免中英文路径改变 .pt 内部目录名和校验值。
    with path.open("wb") as file:
        torch.save(data, file)
