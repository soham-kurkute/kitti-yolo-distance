"""Run YOLOv8 car detection + monocular distance estimation and evaluate it.

Examples
--------
Course data (20 scenes):
    python run.py --data data/KITTI_Selection --format course --out results/course

Larger check on official KITTI training images:
    python run.py --data data/kitti/training --format kitti --out results/kitti300
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kitti_distance.data import load_course, load_kitti  # noqa: E402
from kitti_distance.detector import CarDetector, Detection  # noqa: E402
from kitti_distance.evaluate import EvalConfig, evaluate_image  # noqa: E402
from kitti_distance.metrics import average_precision, precision_recall  # noqa: E402

GREEN, RED = (0, 200, 0), (0, 0, 255)


def detect_all(samples, weights, cache: Path, imgsz: int):
    """Run YOLO once and cache the raw detections (conf >= 0.05) as JSON."""
    if cache.exists():
        raw = json.loads(cache.read_text())
        if raw.get("weights") == weights and raw.get("imgsz") == imgsz:
            return {k: [Detection(tuple(b), s) for b, s in v] for k, v in raw["dets"].items()}
    det = CarDetector(weights, imgsz=imgsz)
    out = {s.name: det(s.image_path) for s in samples}
    cache.write_text(json.dumps({"weights": weights, "imgsz": imgsz,
                                 "dets": {k: [[d.box, d.score] for d in v] for k, v in out.items()}}))
    return out


def evaluate(samples, dets, cfg: EvalConfig, conf_thr: float):
    rows, missed, scenes = [], [], []
    n_gt_total = 0
    for s in samples:
        r, n_gt, m = evaluate_image(s, dets[s.name], cfg)
        rows += r
        missed += m
        n_gt_total += n_gt
        op = [x for x in r if x["score"] >= conf_thr]
        tp = sum(x["status"] == "TP" for x in op)
        fp = sum(x["status"] == "FP" for x in op)
        fn = n_gt - tp
        p, rc = precision_recall(tp, fp, fn)
        ious = [x["iou"] for x in op if x["status"] == "TP"]
        scenes.append(dict(image=s.name, gt_cars=n_gt, TP=tp, FP=fp, FN=fn, precision=p, recall=rc,
                           mean_iou_tp=float(np.mean(ious)) if ious else np.nan))
    df = pd.DataFrame(rows)
    scored = df[df.status != "ignored"]
    ap = average_precision(scored.score.values, (scored.status == "TP").values, n_gt_total)
    op = df[(df.score >= conf_thr) & (df.status != "ignored")]
    tp, fp = int((op.status == "TP").sum()), int((op.status == "FP").sum())
    p, r = precision_recall(tp, fp, n_gt_total - tp)
    summary = dict(iou_thr=cfg.iou_thr, difficulty=cfg.difficulty, conf_thr=conf_thr, images=len(samples),
                   gt_cars=n_gt_total, TP=tp, FP=fp, FN=n_gt_total - tp, precision=p, recall=r, AP=ap,
                   mean_iou_tp=float(op[op.status == "TP"].iou.mean()))
    return df, pd.DataFrame(scenes), summary, pd.DataFrame(missed)


def distance_stats(tp: pd.DataFrame, col: str):
    d = tp.dropna(subset=[col, "d_gt"])
    err = d[col] - d.d_gt
    rel = err.abs() / d.d_gt
    out = dict(n=len(d), MAE_m=err.abs().mean(), median_AE_m=err.abs().median(), RMSE_m=np.sqrt((err ** 2).mean()),
               bias_m=err.mean(), mean_rel_err=rel.mean(), within_10pct=(rel <= 0.10).mean())
    bins = [(0, 20), (20, 40), (40, 1e9)]
    for lo, hi in bins:
        m = (d.d_gt >= lo) & (d.d_gt < hi)
        key = f"{lo}-{int(hi)}m" if hi < 1e9 else f">{lo}m"
        out[f"MAE_{key}"] = err[m].abs().mean() if m.any() else np.nan
        out[f"n_{key}"] = int(m.sum())
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def draw(sample, df_img, conf_thr, out_path: Path):
    """GT boxes in green, YOLO boxes in red (like the course slides)."""
    img = cv2.imread(str(sample.image_path))
    for o in sample.objects:
        if o.cls == "Car":
            x1, y1, x2, y2 = map(int, o.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), GREEN, 2)
    for _, d in df_img[df_img.score >= conf_thr].iterrows():
        x1, y1, x2, y2 = map(int, (d.x1, d.y1, d.x2, d.y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), RED, 2 if d.status == "TP" else 1)
        cv2.circle(img, ((x1 + x2) // 2, y2), 3, (0, 255, 255), -1)   # the projected point
        if d.status != "TP":      # unmatched boxes: no text, keeps crowded scenes readable
            continue
        yolo = f"{d.d_est:.1f}" if np.isfinite(d.d_est) else "n/a"
        lines = [f"YOLO {yolo}", f"GT {d.d_gt:.1f}"]
        for k, t in enumerate(lines):
            y = max(12, y1 - 6 - 14 * (len(lines) - 1 - k))
            cv2.putText(img, t, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)


def plots(tp: pd.DataFrame, df: pd.DataFrame, n_gt: int, out: Path, title: str):
    # 1) estimated vs ground-truth distance, both methods side by side
    lim = float(np.ceil(tp.d_gt.max() * 1.3 / 10) * 10)
    trunc = tp.y2 >= tp.attrs.get("img_h", 1e9) - 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, col, name in [(axes[0], "d_est", "Ground-plane intersection (brief method)"),
                          (axes[1], "d_est_height", "Box height, assumed car height 1.5 m")]:
        x = tp[col].clip(upper=lim)
        off = tp[col] > lim
        ax.plot([0, lim], [0, lim], color="0.5", lw=1, label="perfect estimate")
        ok = ~trunc & ~off
        ax.scatter(x[ok], tp.d_gt[ok], s=14, alpha=0.7, label="matched car")
        if trunc.any():
            ax.scatter(x[trunc], tp.d_gt[trunc], s=28, marker="x", color="C3", label="box cut by image bottom")
        if off.any():
            ax.scatter(x[off], tp.d_gt[off], s=30, marker=">", color="C1",
                       label=f"estimate > {lim:.0f} m ({int(off.sum())}), drawn at edge")
        ax.set_xlim(0, lim * 1.02); ax.set_ylim(0, lim * 1.02)
        ax.set_xlabel("Distance calculated using camera information [m]")
        ax.set_title(name, fontsize=10); ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Distance provided in ground truth [m]")
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(out / "distance_scatter.png", dpi=150); plt.close(fig)

    # 2) error vs distance
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.axhline(0, color="0.5", lw=1)
    err = (tp.d_est - tp.d_gt).clip(-30, 30)
    ax.scatter(tp.d_gt, err, s=14, alpha=0.7, label="ground-plane method")
    ax.scatter(tp.d_gt, (tp.d_est_height - tp.d_gt).clip(-30, 30), s=10, alpha=0.5, label="box-height baseline")
    ax.legend(fontsize=8)
    ax.set_xlabel("Ground-truth distance [m]"); ax.set_ylabel("Estimate - ground truth [m] (clipped at 30)")
    ax.set_title("Distance error grows with range"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "distance_error.png", dpi=150); plt.close(fig)

    # 3) precision-recall curve
    s = df[df.status != "ignored"].sort_values("score", ascending=False)
    tpc = (s.status == "TP").cumsum().values
    prec, rec = tpc / np.arange(1, len(s) + 1), tpc / max(n_gt, 1)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall, cars, IoU 0.5"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "pr_curve.png", dpi=150); plt.close(fig)


def audit_fps(fp: pd.DataFrame, label_dir: Path, n_tp: int):
    """Explain each false positive using the full, original KITTI annotation.

    The course labels keep only some cars. KITTI itself also marks vans and
    'DontCare' regions (far / unclear objects that were not annotated), and its
    benchmark does not count detections there as errors.
    """
    from kitti_distance.evaluate import _ioa
    from kitti_distance.metrics import iou
    counts = {}
    for _, d in fp.iterrows():
        b, best, best_v = (d.x1, d.y1, d.x2, d.y2), "no KITTI object", 0.0
        for line in (label_dir / f"{d.image}.txt").read_text().splitlines():
            f = line.split()
            g = tuple(map(float, f[4:8]))
            v = _ioa(b, g) if f[0] == "DontCare" else iou(b, g)
            if v >= 0.5 and v > best_v:
                best, best_v = f[0], v
        counts[best] = counts.get(best, 0) + 1
    ignorable = sum(v for k, v in counts.items() if k != "no KITTI object")
    remaining = len(fp) - ignorable
    return dict(fp_total=len(fp), fp_by_kitti_class=counts,
                precision_strict=n_tp / (n_tp + len(fp)),
                precision_kitti_protocol=n_tp / (n_tp + remaining))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["course", "kitti"], default="course")
    ap.add_argument("--ids", help="optional list of image ids (kitti format)")
    ap.add_argument("--weights", default="yolov8m.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold for P/R and distances")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--kitti-labels", help="official KITTI label_2 dir, to audit false positives "
                                           "of the course data (they are original KITTI frames)")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    samples = load_course(a.data) if a.format == "course" else load_kitti(a.data, a.ids)
    dets = detect_all(samples, a.weights, out / "detections_raw.json", a.imgsz)

    difficulties = ["all"] if a.format == "course" else ["all", "moderate"]
    summaries = []
    for diff in difficulties:
        for thr in (0.5, 0.7):
            df, scenes, summ, missed = evaluate(samples, dets, EvalConfig(iou_thr=thr, difficulty=diff), a.conf)
            summaries.append(summ)
            if thr == 0.5 and diff == "all":
                main_df, main_scenes, main_missed = df, scenes, missed
    main_df.to_csv(out / "detections.csv", index=False)
    main_scenes.to_csv(out / "per_scene.csv", index=False)
    main_missed.to_csv(out / "missed_cars.csv", index=False)

    main_df["image"] = main_df["image"].astype(str)
    tp = main_df[(main_df.status == "TP") & (main_df.score >= a.conf)].copy()
    h_img = cv2.imread(str(samples[0].image_path)).shape[0]
    tp.attrs["img_h"] = h_img
    dist = {"ground_plane": distance_stats(tp, "d_est"),
            "box_height_baseline": distance_stats(tp, "d_est_height")}
    n_gt = int(main_scenes.gt_cars.sum())
    plots(tp, main_df, n_gt, out, f"{len(samples)} scenes, {len(tp)} matched cars")

    if not a.no_images:
        (out / "annotated").mkdir(exist_ok=True)
        for s in samples:
            draw(s, main_df[main_df.image == s.name], a.conf, out / "annotated" / f"{s.name}.jpg")

    if a.kitti_labels:
        res_audit = audit_fps(main_df[(main_df.status == "FP") & (main_df.score >= a.conf)],
                              Path(a.kitti_labels), int(main_scenes.TP.sum()))
        (out / "fp_audit.json").write_text(json.dumps(res_audit, indent=2))
        print(json.dumps(res_audit, indent=2))

    worst = tp.assign(abs_err=(tp.d_est - tp.d_gt).abs()).sort_values("abs_err", ascending=False)
    worst.head(10).to_csv(out / "worst_distance_errors.csv", index=False)
    res = dict(weights=a.weights, imgsz=a.imgsz, detection=summaries, distance=dist)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
