"""把整组相机旋转 15° 后重新渲染。使用原来的权重，只改变观察方向。"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import torch

from evaluate import check_split, object_groups, paired_interval, write_table
from features import ENCODER, encode, get_split, load_encoder, load_features
from model import load_head, predict_groups, save_torch
from prepare import ARCHIVE, CACHE, REFERENCE, ROOT, check_archive, read_mesh, read_split
from render import render


def shifted_features(ids, offset, device, split_hash, workers):
    path = CACHE / f"shift_{offset}.pt"
    if path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("encoder") == ENCODER and data["ids"] == ids and data["split_sha256"] == split_hash:
            return data["features"].to(device)

    check_archive()
    encoder = load_encoder(device)
    angles = [30*i + offset for i in range(12)]
    rows = [r for r in read_split() if r["split"] == "test"]
    if ids != [r["id"] for r in rows]:
        raise ValueError("Test IDs changed")

    features = []
    with ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(rows), 8):
            batch = rows[i:i+8]
            jobs = []
            for row in batch:
                name = f"ModelNet10/{row['label']}/test/{row['id']}.off"
                jobs.append(pool.submit(render, read_mesh(archive, name), angles))
            images = np.concatenate([job.result() for job in jobs])
            x = encode(encoder, images)
            features.append(x.reshape(len(batch), 12, 512))
            if i % 80 == 0:
                print(f"New camera views for {i + len(batch)}/{len(rows)} objects", flush=True)
    x = torch.cat(features)
    save_torch(dict(ids=ids, split_sha256=split_hash, encoder=ENCODER, features=x), path)
    return x.to(device)


def rotations(layout):
    """给所有相机加同一个偏移。保留 12 个起点，均匀布局会重复。"""
    return [tuple((i + start) % 12 for i in layout) for start in range(12)]


def evaluate_grid(folder, x, y, layouts, seeds, offset, table, predictions):
    accuracy = {}
    for layout, base in layouts.items():
        groups = rotations(base)
        labels = []
        for seed in seeds:
            run = f"max{len(base)}_s{seed}"
            head = load_head(folder / (run + ".pt"), x.device)
            labels.append(predict_groups(head, x, groups).cpu().numpy())
        labels = np.stack(labels)  # [seed, object, starting angle]
        predictions[f"{layout}_{offset}"] = labels.astype("uint8")
        correct = labels == y.cpu().numpy()[None, :, None]
        accuracy[layout] = correct.mean(axis=(0, 2))
        for i in range(12):
            table.append(dict(layout=layout, grid_offset=offset, turn=30*i + offset,
                              accuracy=correct[:, :, i].mean()))
    return accuracy


def run(name, workers):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    primary = json.loads((folder / "summary.json").read_text())
    data = load_features()
    check_split(data, config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, ids = get_split(data, "test", device)
    offset = config["extra_azimuth_degrees"]
    new_x = shifted_features(ids, offset, device, config["split_sha256"], workers)

    pick = [angle // 30 for angle in primary["chosen_degrees"]]
    layouts = {"adjacent": [0, 1, 2], "uniform": [0, 4, 8],
               "selected": pick, "square": [0, 3, 6, 9]}
    table, predictions, results, gains = [], {}, {}, []
    groups = object_groups(ids)
    for shift, features in [(0, x), (offset, new_x)]:
        rates = evaluate_grid(folder, features, y, layouts, config["seeds"], shift, table, predictions)
        gain = rates["uniform"] - rates["adjacent"]
        gains.append(gain)
        stats = {key: float(value.mean()) for key, value in rates.items()}
        stats["gain"] = float(gain.mean())
        stats["interval"], _ = paired_interval(gain, groups, config)
        results[str(shift)] = stats

    if not np.isclose(results["0"]["gain"], primary["effect"], atol=1e-10):
        raise ValueError("Original camera comparison did not reproduce")
    change = gains[1] - gains[0]
    interval, _ = paired_interval(change, groups, config)
    results["change"] = dict(effect=float(change.mean()), interval=interval)
    write_table(folder / "rotation.csv", table)
    np.savez_compressed(folder / "rotation_predictions.npz", ids=ids, labels=y.cpu().numpy(), **predictions)
    (folder / "rotation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=REFERENCE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.name, args.workers)
