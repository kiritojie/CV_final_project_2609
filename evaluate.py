"""Evaluate each fixed camera policy without voting across its starting angles."""

import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from features import get_split
from model import adjacent_views, all_triples, load_head, predict_groups, spaced_views
from prepare import CACHE, CLASSES, ROOT, read_split


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(run, policy, truth, pred):
    # 每件物体都在相同数量的方案下测试。先展开，再统计混淆矩阵和 F1。
    target = np.repeat(truth, pred.shape[1])
    guess = pred.flatten()
    return dict(run=run, policy=policy, groups=pred.shape[1],
                accuracy=float(np.mean(guess == target)),
                macro_f1=float(f1_score(target, guess, average="macro")))


def choose_triple(folder, val, seeds, device):
    x, y, _ = val
    groups = all_triples()
    counts = np.zeros(len(groups), dtype=int)
    for seed in seeds:
        head = load_head(folder / f"max3_s{seed}.pt", device)
        pred = predict_groups(head, x, groups)
        counts += (pred == y[:, None]).sum(dim=0).cpu().numpy()
    best = int(np.argmax(counts))
    return best, counts / (len(y) * len(seeds))


def paired_interval(differences, config):
    # 一次重采样的单位是一件物体，它的所有视角和随机种子始终放在一起。
    rng = np.random.default_rng(config["bootstrap_seed"])
    estimates = []
    for _ in range(config["bootstrap_resamples"]):
        sample = rng.choice(differences, size=len(differences), replace=True)
        estimates.append(sample.mean())
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def unique_render_check(ids, diff, config):
    """Give each distinct twelve-view rendering one vote as a sensitivity check."""
    hashes = {row["id"]: row["views_sha256"] for row in read_split() if row["split"] == "test"}
    by_hash = {}
    for sample_id, value in zip(ids, diff):
        by_hash.setdefault(hashes[sample_id], []).append(value)
    changes = np.array([np.mean(v) for v in by_hash.values()])
    return dict(n=len(changes), effect=float(changes.mean()), interval=paired_interval(changes, config))


@torch.no_grad()
def damaged_views(head, x, blur):
    """Move the damaged camera around the ring. Every view is damaged once."""
    blurred_pred, missing_pred, weights = [], [], []
    for start in range(12):
        group = [start, (start + 4) % 12, (start + 8) % 12]
        clean = x[:, group]
        blurred = clean.clone()
        blurred[:, 0] = blur[:, start]
        blurred_pred.append(head(blurred).argmax(1))
        missing_pred.append(head(clean[:, 1:]).argmax(1))
        if head.pooling == "attention":
            weights.append([head.view_weights(clean)[:, 0].mean().item(),
                            head.view_weights(blurred)[:, 0].mean().item()])
    return (torch.stack(blurred_pred, 1).cpu().numpy(),
            torch.stack(missing_pred, 1).cpu().numpy(), weights)


def evaluate(name):
    folder = ROOT / "runs" / name
    config = json.loads((folder / "config.json").read_text())
    seeds = config["seeds"]
    if set(config["models"]) != {"max1", "max2", "max3", "max4", "max6", "max12",
                                 "mean3", "attention3"}:
        raise ValueError("Use a full experiment for the study, not a practice run.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(CACHE / "features.pt", weights_only=True)
    val = get_split(data, "val", device)
    groups = all_triples()
    chosen, val_scores = choose_triple(folder, val, seeds, device)
    print("Chosen on validation (degrees)", [30*i for i in groups[chosen]], flush=True)

    x, y, ids = get_split(data, "test", device)
    blur = torch.load(CACHE / "blur.pt", weights_only=True)
    if ids != blur["ids"] or not torch.equal(y.cpu(), blur["labels"]):
        raise ValueError("Blurred and clean object IDs must match")
    blurred = blur["features"].to(device)
    truth = y.cpu().numpy()
    scores, attention, predictions = [], [], {}
    angle_scores, adjacent, uniform = [], [], []
    matrices = {}
    for method in config["models"]:
        count = int("".join(c for c in method if c.isdigit()))
        for seed in seeds:
            run = f"{method}_s{seed}"
            head = load_head(folder / (run + ".pt"), device)
            if count == 3:
                all_pred = predict_groups(head, x, groups).cpu().numpy()
                pred = all_pred[:, [groups.index(g) for g in spaced_views(3)]]
                close = all_pred[:, [groups.index(g) for g in adjacent_views()]]
                scores.append(metrics(run, "adjacent", truth, close))
                scores.append(metrics(run, "random", truth, all_pred))
                bad, missing, weights = damaged_views(head, x, blurred)
                scores.append(metrics(run, "blur_one", truth, bad))
                scores.append(metrics(run, "drop_one", truth, missing))
                if weights:
                    before, after = np.mean(weights, axis=0)
                    attention.append(dict(run=run, clean=before, blurred=after))
                if method == "max3":
                    predictions[run + "_all"] = all_pred.astype("uint8")
                    adjacent.append((close == truth[:, None]).mean(1))
                    uniform.append((pred == truth[:, None]).mean(1))
                    angle_scores.append((all_pred == truth[:, None]).mean(0))
                    scores.append(metrics(run, "val_choice", truth, all_pred[:, [chosen]]))
            else:
                pred = predict_groups(head, x, spaced_views(count)).cpu().numpy()
            scores.append(metrics(run, "uniform", truth, pred))
            predictions[run] = pred.astype("uint8")
            matrices[run] = confusion_matrix(np.repeat(truth, pred.shape[1]), pred.flatten())
            print(run, f"uniform {scores[-1]['accuracy']:.2%}", flush=True)

    # 每种策略先在同一物体上平均，再相减，避免把相邻视角当作独立物体。
    a, u = np.mean(adjacent, 0), np.mean(uniform, 0)
    diff = u - a
    per_object = [dict(id=obj, label=CLASSES[truth[i]], adjacent=a[i],
                       uniform=u[i], difference=diff[i]) for i, obj in enumerate(ids)]
    angles = []
    for i, group in enumerate(groups):
        a1, a2, a3 = [30*j for j in group]
        angles.append(dict(a=a1, b=a2, c=a3, validation=val_scores[i],
                           selected=int(i == chosen), test=np.mean(angle_scores, 0)[i]))
    summary = dict(test_objects=len(ids), chosen_degrees=[30*i for i in groups[chosen]],
                   uniform=float(u.mean()), adjacent=float(a.mean()), effect=float(diff.mean()),
                   interval=paired_interval(diff, config),
                   distinct_renders=unique_render_check(ids, diff, config),
                   improved=int((diff > 1e-9).sum()), worse=int((diff < -1e-9).sum()),
                   tied=int((abs(diff) <= 1e-9).sum()))
    write_table(folder / "scores.csv", scores)
    write_table(folder / "per_object.csv", per_object)
    write_table(folder / "angles.csv", angles)
    write_table(folder / "attention.csv", attention)
    np.savez_compressed(folder / "matrices.npz", **matrices)
    np.savez_compressed(folder / "predictions.npz", ids=ids, labels=truth, **predictions)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="v1")
    evaluate(parser.parse_args().name)
