"""Run the frozen ResNet once per image. Keep all views of one object together."""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

from model import save_torch
from prepare import CACHE, CLASSES, ROOT, load_views, read_split, split_digest

ENCODER = "resnet18-imagenet1k-v1-fp32"


def load_encoder(device):
    # 保持卷积精度一致，减小 GPU 批量提特征和 CPU 单张复查之间的误差。
    if str(device).startswith("cuda"):
        torch.backends.cudnn.allow_tf32 = False
    torch.hub.set_dir(str(ROOT / "data" / "torch" / "hub"))
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()  # 保留最后一层之前的 512 维特征。
    net.requires_grad_(False)
    return net.to(device).eval()


@torch.inference_mode()
def encode(net, images):
    """[N, H, W] uint8 grayscale input -> [N, 512] float features."""
    device = next(net.parameters()).device
    x = torch.from_numpy(images).to(device).float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    # 每个灰度像素复制到三个通道，再按 ImageNet 参数归一化。
    x = (x.unsqueeze(1) - mean) / std
    return net(x).cpu()


def read_images(sample_id, blur):
    images = load_views(sample_id)
    if blur:
        images = np.stack([cv2.GaussianBlur(img, (37, 37), 6) for img in images])
    return images


def extract(blur=False):
    audit = json.loads((CACHE / "audit.json").read_text())
    if split_digest() != audit["split_sha256"]:
        raise ValueError("The split changed. Run prepare.py before extracting features.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_encoder(device)
    rows = [r for r in read_split() if r["split"] != "excluded"]
    if blur:
        rows = [r for r in rows if r["split"] == "test"]
    ids = [r["id"] for r in rows]
    features = []
    start = perf_counter()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(rows), 8):
            batch = ids[i:i + 8]
            views = list(pool.map(lambda obj: read_images(obj, blur), batch))
            x = encode(net, np.concatenate(views))
            features.append(x.reshape(len(batch), 12, 512))
            if i % 400 == 0:
                print(f"{device}  {i}/{len(rows)} objects  {perf_counter() - start:.1f}s", flush=True)
    data = {
        "ids": ids,
        "encoder": ENCODER,
        "split_sha256": audit["split_sha256"],
        "split_seed": audit["split_seed"],
        "silhouette_iou": audit["silhouette_iou"],
        "labels": torch.tensor([CLASSES.index(r["label"]) for r in rows]),
        "split": [r["split"] for r in rows],
        "features": torch.cat(features),
    }
    if not torch.isfinite(data["features"]).all():
        raise ValueError("Invalid feature values")
    target = CACHE / ("blur.pt" if blur else "features.pt")
    save_torch(data, target)
    print(target.name, data["features"].shape, f"{perf_counter() - start:.1f}s")


def load_features(blur=False):
    """换划分后必须重提特征，防止新标签或新划分配上旧缓存。"""
    path = CACHE / ("blur.pt" if blur else "features.pt")
    if not path.exists():
        raise FileNotFoundError("Run prepare.py and features.py before training or evaluation.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("encoder") != ENCODER or data["split_sha256"] != split_digest():
        raise ValueError("The encoder or split changed. Run features.py again.")
    return data


def get_split(data, split, device):
    idx = [i for i, name in enumerate(data["split"]) if name == split]
    x = data["features"][idx].to(device)
    y = data["labels"][idx].to(device)
    return x, y, [data["ids"][i] for i in idx]


if __name__ == "__main__":
    extract()
    extract(blur=True)
