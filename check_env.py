"""Offline Windows CUDA check. Synthetic inputs only, no experimental results."""

import io
import platform

import torch
import torchvision
from torch import nn


def check_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the selected Python and NVIDIA driver.")
    device = torch.device("cuda:0")
    print(f"GPU {torch.cuda.get_device_name(device)} | CUDA {torch.version.cuda}")
    torch.manual_seed(460)
    x = torch.rand(4, 3, 32, 32, device=device)
    labels = torch.tensor([0, 1, 0, 1], device=device)

    def small_network():
        return nn.Sequential(
            nn.Conv2d(3, 8, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(8, 2)
        ).to(device)

    model = small_network()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    before = model[0].weight.detach().clone()
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), labels)
    loss.backward()
    opt.step()
    if not torch.isfinite(loss) or torch.equal(before, model[0].weight):
        raise RuntimeError("The optimizer step failed.")

    with torch.no_grad():
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = small_network()
        restored.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
        torch.testing.assert_close(restored.eval()(x), model.eval()(x))
        boxes = torch.tensor([[0., 0., 3., 3.], [0., 0., 3., 3.]], device=device)
        keep = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.1], device=device), 0.5)
        if keep.tolist() != [0]:
            raise RuntimeError("Unexpected torchvision CUDA result.")
    torch.cuda.synchronize()
    print("PASS  CUDA forward, backward, optimizer, checkpoint replay and torchvision NMS")


def check_tools():
    import cv2
    import ipykernel
    import numpy as np
    import sklearn
    from matplotlib.figure import Figure
    from PIL import Image
    from sklearn.metrics import accuracy_score

    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    figure = Figure(figsize=(2, 2))
    figure.subplots().imshow(cv2.GaussianBlur(image, (3, 3), 1), cmap="gray")
    png = io.BytesIO()
    figure.savefig(png, format="png")
    png.seek(0)
    with Image.open(png) as saved:
        saved.verify()
    if accuracy_score([0, 1], [0, 0]) != 0.5:
        raise RuntimeError("Metric check failed.")
    print(f"PASS  Image and plot I/O | OpenCV {cv2.__version__} | "
          f"scikit-learn {sklearn.__version__} | ipykernel {ipykernel.__version__}")


if __name__ == "__main__":
    print(f"Python {platform.python_version()} | torch {torch.__version__} | "
          f"torchvision {torchvision.__version__}")
    check_gpu()
    check_tools()
    print("PASS  Environment ready. Synthetic check only.")
