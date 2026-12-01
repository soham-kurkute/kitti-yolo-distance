"""Per-image evaluation: which detections are correct, and how far is each car."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import distance_from_box, distance_from_box_height
from .metrics import greedy_match, iou

# KITTI "moderate" difficulty for cars: box at least 25 px high, at most
# partly occluded, at most 30 % truncated. Harder cars are ignored (neither
# rewarded nor punished), which is how the official benchmark works.
MODERATE = dict(min_height=25.0, max_occlusion=1, max_truncation=0.30)


@dataclass
class EvalConfig:
    iou_thr: float = 0.5
    difficulty: str = "all"           # "all" or "moderate"
    target_cls: str = "Car"
    # Classes whose boxes do not count as false positives if YOLO fires on
    # them (YOLO's COCO "car" also covers vans). DontCare = unlabelled regions.
    ignore_cls: tuple = ("Van", "DontCare")


def _is_valid(obj, cfg: EvalConfig) -> bool:
    if obj.cls != cfg.target_cls:
        return False
    if cfg.difficulty == "moderate":
        return (obj.height_px >= MODERATE["min_height"]
                and obj.occluded <= MODERATE["max_occlusion"]
                and obj.truncated <= MODERATE["max_truncation"])
    return True


def _ioa(det, region) -> float:
    """Intersection over the detection's own area."""
    ix = max(0.0, min(det[2], region[2]) - max(det[0], region[0]))
    iy = max(0.0, min(det[3], region[3]) - max(det[1], region[1]))
    area = (det[2] - det[0]) * (det[3] - det[1])
    return ix * iy / area if area > 0 else 0.0


def evaluate_image(sample, detections, cfg: EvalConfig):
    """Label every detection as TP / FP / ignored and every valid car as found or missed.

    Returns (det_rows, n_valid_gt) where det_rows holds one dict per detection.
    """
    valid = [o for o in sample.objects if _is_valid(o, cfg)]
    hard = [o for o in sample.objects if o.cls == cfg.target_cls and not _is_valid(o, cfg)]
    other = [o for o in sample.objects if o.cls in cfg.ignore_cls]

    boxes = [d.box for d in detections]
    scores = [d.score for d in detections]
    matches, ious = greedy_match(boxes, scores, [o.box for o in valid], cfg.iou_thr)

    rows = []
    for i, det in enumerate(detections):
        row = dict(image=sample.name, x1=det.box[0], y1=det.box[1], x2=det.box[2], y2=det.box[3],
                   score=det.score, status="FP", iou=float(ious[i].max()) if len(valid) else 0.0,
                   gt_index=-1, d_est=distance_from_box(sample.K, det.box),
                   d_est_height=distance_from_box_height(sample.K, det.box),
                   d_gt=np.nan, gt_truncated=np.nan, gt_occluded=np.nan)
        j = matches[i]
        if j >= 0:
            g = valid[j]
            row.update(status="TP", iou=float(ious[i, j]), gt_index=j, d_gt=g.distance,
                       gt_truncated=g.truncated, gt_occluded=g.occluded)
        else:
            # Not a valid car: is it on a hard car, a van, or a DontCare area?
            too_small = (cfg.difficulty == "moderate"
                          and det.box[3] - det.box[1] < MODERATE["min_height"])
            if too_small or any(iou(det.box, o.box) >= cfg.iou_thr for o in hard):
                # official KITTI rule: detections below the difficulty's min
                # height are neither rewarded nor punished
                row["status"] = "ignored"
            elif any((iou(det.box, o.box) >= cfg.iou_thr) if o.cls != "DontCare"
                     else (_ioa(det.box, o.box) >= 0.5) for o in other):
                row["status"] = "ignored"
        rows.append(row)

    missed = [dict(image=sample.name, x1=o.box[0], y1=o.box[1], x2=o.box[2], y2=o.box[3],
                   d_gt=o.distance, truncated=o.truncated, occluded=o.occluded)
              for j, o in enumerate(valid) if j not in set(matches.tolist())]
    return rows, len(valid), missed
