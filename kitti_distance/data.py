"""Loading images, calibration and labels.

Two layouts are supported:

* ``kitti``  - the official KITTI object benchmark (image_2/, calib/, label_2/).
               The ground-truth distance is computed from the 3D box exactly as
               the course defines it: minimum bird's-eye distance to the 4
               corners and 4 edge midpoints of the box.
* ``course`` - the reduced "KITTI_Selection" from the RWU Moodle course
               (images/, calib/, labels/). See ``load_course``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import gt_distance_from_3d_box


@dataclass
class GTObject:
    cls: str
    box: tuple            # (x1, y1, x2, y2) in pixels
    distance: float       # ground-truth distance in metres (NaN if unknown)
    truncated: float = 0.0
    occluded: int = 0

    @property
    def height_px(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class Sample:
    name: str
    image_path: Path
    K: np.ndarray                       # 3x3 intrinsic matrix
    objects: list = field(default_factory=list)


# ---------------------------------------------------------------- KITTI ----

def read_kitti_calib(path: Path):
    """Return (K, cam_offset) for the left colour camera (P2).

    P2 = K [I | t]. The labels are given in the reference camera (cam 0), so a
    point X in label coordinates is X + t in camera-2 coordinates.
    """
    vals = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            vals[k.strip()] = np.array([float(x) for x in v.split()])
    P2 = vals["P2"].reshape(3, 4)
    K = P2[:, :3].copy()
    t = np.linalg.inv(K) @ P2[:, 3]
    return K, t


def read_kitti_labels(path: Path) -> list[GTObject]:
    objs = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if not f:
            continue
        cls = f[0]
        trunc, occ = float(f[1]), int(float(f[2]))
        box = tuple(float(x) for x in f[4:8])
        h, w, l = (float(x) for x in f[8:11])
        x, y, z = (float(x) for x in f[11:14])
        ry = float(f[14])
        dist = float("nan")
        if cls != "DontCare":
            # Measured from the reference camera centre, like the course labels
            # (verified: reproduces the course gt_distance to within ~2 cm).
            dist = gt_distance_from_3d_box(x, z, l, w, ry)
        objs.append(GTObject(cls, box, dist, trunc, occ))
    return objs


def load_kitti(root: Path, ids_file: Path | None = None) -> list[Sample]:
    root = Path(root)
    img_dir = root / "image_2"
    ids = sorted(p.stem for p in img_dir.glob("*.png"))
    if ids_file:
        wanted = set(Path(ids_file).read_text().split())
        ids = [i for i in ids if i in wanted]
    samples = []
    for i in ids:
        K, _ = read_kitti_calib(root / "calib" / f"{i}.txt")
        objs = read_kitti_labels(root / "label_2" / f"{i}.txt")
        samples.append(Sample(i, img_dir / f"{i}.png", K, objs))
    return samples


# --------------------------------------------------------------- course ----

def load_course(root: Path) -> list[Sample]:
    """KITTI_Selection from the course.

    calib/<id>.txt  : 3x3 intrinsic matrix K
    labels/<id>.txt : "Car xmin ymin xmax ymax gt_distance" per line
    images/<id>.png
    """
    root = Path(root)
    samples = []
    for img in sorted((root / "images").iterdir()):
        if img.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        K = np.loadtxt(root / "calib" / f"{img.stem}.txt").reshape(3, 3)
        objs = []
        lab = root / "labels" / f"{img.stem}.txt"
        for line in lab.read_text().splitlines():
            f = line.split()
            if len(f) >= 6:
                objs.append(GTObject(f[0], tuple(float(x) for x in f[1:5]), float(f[5])))
        samples.append(Sample(img.stem, img, K, objs))
    return samples
