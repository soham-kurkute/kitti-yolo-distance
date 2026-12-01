"""Detection metrics: IoU, matching, precision/recall, average precision."""
from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    """Intersection over Union of two boxes given as (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_matrix(preds, gts) -> np.ndarray:
    m = np.zeros((len(preds), len(gts)))
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            m[i, j] = iou(p, g)
    return m


def greedy_match(pred_boxes, pred_scores, gt_boxes, iou_thr: float):
    """Match detections to ground truth, highest confidence first.

    Each detection takes the still-free GT box with the highest IoU; the match
    is accepted if IoU >= iou_thr. Every GT box can be matched only once, so a
    second detection on the same car counts as a false positive.

    Returns (matches, iou_mat) where matches[i] = gt index or -1.
    """
    order = np.argsort(-np.asarray(pred_scores)) if len(pred_scores) else []
    ious = iou_matrix(pred_boxes, gt_boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    matches = -np.ones(len(pred_boxes), dtype=int)
    for i in order:
        if len(gt_boxes) == 0:
            break
        cand = np.where(~taken, ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            matches[i] = j
            taken[j] = True
    return matches, ious


def precision_recall(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    return p, r


def average_precision(scores, is_tp, n_gt: int, n_points: int = 40) -> float:
    """Interpolated AP (KITTI uses 40 recall points since 2019)."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(is_tp, dtype=float)[order]
    fp = 1.0 - tp
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    ap = 0.0
    for r in np.linspace(1.0 / n_points, 1.0, n_points):
        p = precision[recall >= r]
        ap += (p.max() if p.size else 0.0) / n_points
    return float(ap)
