"""把多视角轮廓几乎一致的物体归在一起，避免分到训练集和测试集两侧。"""

import numpy as np


def best_overlap(a, b):
    """a 和 b 各有 12 张二值图。把 12 张图的交集相加，再除以总并集。"""
    total_area = np.count_nonzero(a) + np.count_nonzero(b)
    if total_area == 0:
        raise ValueError("Cannot group blank objects")

    best = -1
    for reflected in (False, True):
        # 镜像会同时改变环绕方向和每张图的左右方向。
        views = b[::-1, :, ::-1] if reflected else b
        for shift in range(12):
            aligned = np.roll(views, shift, axis=0)
            intersection = np.count_nonzero(a & aligned)
            iou = intersection / (total_area - intersection)
            if iou > best:
                best = iou
                best_shift = shift
                best_reflected = reflected
    return best, best_shift, best_reflected


def possible_matches(areas, i, threshold):
    """先用面积排除不可能达到阈值的组合，避免逐像素比较几百万对物体。"""
    # 同样大小的轮廓最有可能重合。对排好序的面积配对，得到 IoU 的上界。
    largest_intersection = np.minimum(areas[:i], areas[i]).sum(axis=1)
    smallest_union = np.maximum(areas[:i], areas[i]).sum(axis=1)
    return np.flatnonzero(largest_intersection >= threshold * smallest_union)


def make_groups(rows, load_views, threshold):
    """只用图像信息分组。若 A 与 B 匹配，B 与 C 匹配，三者在同一组。"""
    areas = np.sort([row.pop("areas") for row in rows], axis=1)
    groups = np.arange(len(rows))
    matches = []
    for i, row in enumerate(rows):
        candidates = possible_matches(areas, i, threshold)
        if not len(candidates):
            continue
        a = load_views(row["id"]) < 255
        for j in candidates:
            b = load_views(rows[j]["id"]) < 255
            iou, shift, reflected = best_overlap(a, b)
            if iou >= threshold:
                groups[groups == groups[i]] = groups[j]
                matches.append(dict(first=row["id"], second=rows[j]["id"], iou=iou,
                                    shift=shift, reflected=int(reflected)))
    for i, row in enumerate(rows):
        row["group"] = int(groups[i])
    return matches
