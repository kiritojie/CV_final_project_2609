"""Create a local, full-precision image encoder for the small replay folder."""

import hashlib

import torch
from torch import nn
from torchvision.models import resnet18

from features import ENCODER, load_encoder
from model import save_torch
from prepare import ROOT

ORIGINAL = ROOT / "data/torch/hub/checkpoints/resnet18-f37072fd.pth"
ORIGINAL_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
BACKBONE = ROOT / "samples/resnet18_features.pt"


def sample_encoder(device):
    # 公开仓库用官方权重。本地实验包只保存用于生成 512 维特征的部分。
    if not BACKBONE.exists():
        return load_encoder(device)
    data = torch.load(BACKBONE, map_location="cpu", weights_only=True)
    if data["encoder"] != ENCODER or data["original_sha256"] != ORIGINAL_SHA:
        raise ValueError("Unexpected offline encoder. Check the reference weights.")
    model = resnet18(weights=None)
    model.fc = nn.Identity()
    model.load_state_dict(data["weights"], strict=True)
    if str(device).startswith("cuda"):
        torch.backends.cudnn.allow_tf32 = False
    return model.to(device).eval().requires_grad_(False)


def export_encoder():
    if not ORIGINAL.is_file():
        raise FileNotFoundError("Run tools/download_data.py first")
    with ORIGINAL.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ORIGINAL_SHA:
            raise ValueError("The ImageNet checkpoint differs from the expected file")
    model = load_encoder("cpu")
    weights = model.state_dict()
    if not BACKBONE.exists():
        save_torch(dict(encoder=ENCODER, original_sha256=ORIGINAL_SHA, weights=weights), BACKBONE)
    # 与训练时用的模型逐个张量比较，既不量化也不重新训练。
    restored = sample_encoder("cpu").state_dict()
    for key, value in weights.items():
        if value.dtype != restored[key].dtype or not torch.equal(value, restored[key]):
            raise ValueError(f"Saved feature encoder differs at {key}")
    print(f"Matched {len(weights)} encoder tensors. Saved {BACKBONE.name}")


if __name__ == "__main__":
    export_encoder()
