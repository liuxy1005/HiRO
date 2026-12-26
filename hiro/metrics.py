import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import VIDEO


def peak(heat):
    h, w = heat.shape[-2:]
    index = heat.flatten(-2).argmax(-1)
    return torch.stack((index % w / w, index // w / h), -1)


def point_auc(heat, points, size):
    w, h = size.tolist()
    score = F.interpolate(heat[None, None], (h, w), mode="bilinear", align_corners=False).flatten()
    xy = torch.minimum((points.double() * size).long(), size - 1)
    positive = (xy[:, 1] * w + xy[:, 0]).unique()
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[positive] = True
    neg = score[~mask]
    return float(
        np.mean([float(((neg < v).sum() + 0.5 * (neg == v).sum()) / neg.numel()) for v in score[positive]])
    )


def region_auc(heat, gaze, end):
    score = F.interpolate(heat[None, None], (64, 64), mode="bilinear", align_corners=False)[0, 0]
    x, y = (gaze * 64).tolist()
    target = np.zeros((64, 64), bool)
    target[max(int(y - 9), 0) : min(int(y + 10), end), max(int(x - 9), 0) : min(int(x + 10), end)] = True
    return float(roc_auc_score(target.ravel(), score.numpy().ravel()))


def measure(dataset, heat, y):
    points, size = y["points"][0], y["size"][0]
    gaze = points.mean(0)
    pred = peak(heat)
    distance = float((pred - gaze).norm())
    if dataset == "vat":
        return dict(auc=region_auc(heat, gaze, 63), l2=distance)
    auc = point_auc(heat, points, size)
    if dataset == "gf":
        return dict(auc=auc, avg_l2=distance, min_l2=float((pred - points).norm(dim=1).min()))
    if dataset == "childplay":
        return dict(point_auc=auc, region_auc=region_auc(heat, gaze, 64), l2=distance)
    return dict(auc=auc, l2=distance)


def aggregate(dataset, rows):
    inside = [r for r in rows if r["inside"]]
    result = dict(samples=len(rows), in_frame=len(inside))
    for key in ("auc", "avg_l2", "min_l2", "l2", "point_auc", "region_auc"):
        if inside and key in inside[0]:
            result[key] = float(np.mean([r[key] for r in inside]))
    if dataset in VIDEO:
        result["ap"] = (
            float(average_precision_score([r["inside"] for r in rows], [r["inout"] for r in rows]))
            if 0 < len(inside) < len(rows)
            else None
        )
    return result
