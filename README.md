# Car detection and distance estimation from a single camera (KITTI)

Detect cars with a pretrained **YOLOv8** model, check the detections against
ground truth (IoU, precision, recall, AP), and estimate how far away each car is
from **one camera image**, using only the camera's intrinsic matrix and the fact
that the camera sits 1.65 m above a flat road.

Course project, Computer Vision, RWU Hochschule Ravensburg-Weingarten (task 2).
Evaluated on the course's 20-scene KITTI selection and, as a larger check, on
300 randomly chosen images of the official KITTI object benchmark.

![Detections on a KITTI frame](docs/kitti_001087_annotated.jpg)

*KITTI frame 001087: ground truth green, YOLOv8 red, yellow dot = the pixel projected onto the road.*

![Distance estimate vs ground truth](results/course/distance_scatter.png)

## Results

All numbers come from `python run.py ...` (see below); raw outputs are in `results/`.
YOLOv8m, COCO weights, no fine-tuning, input size 1280, confidence threshold 0.25.

### Detection

| Data | Cars | Precision | Recall | AP@0.5 | AP@0.7 | Mean IoU (TP) |
|---|---|---|---|---|---|---|
| Course selection, 20 scenes, strict | 98 | 0.52 | 0.84 | 0.77 | 0.61 | 0.82 |
| Course selection, KITTI rules¹ | 98 | 0.63 | 0.84 | | | |
| KITTI 300 images, all cars | 1153 | 0.74 | 0.86 | 0.82 | 0.64 | 0.82 |
| KITTI 300 images, *moderate*² | 642 | 0.78 | 0.97 | 0.93 | 0.75 | 0.83 |

¹ The course labels only contain cars. 27 of the 76 "false positives" lie on vans
or on KITTI *DontCare* areas (far or unclear objects nobody labelled) in the
original KITTI annotation, which the official benchmark does not count as errors.
Of the other 49, 29 are smaller than 25 px (distant cars that are not labelled)
and 11 overlap a labelled car with IoU 0.3–0.5 (box placed too loosely, often on
occluded cars). Per-scene IoU, precision and recall: `results/course/per_scene.csv`.

² KITTI difficulty "moderate": box ≥ 25 px high, at most partly occluded, ≤ 30 %
truncated. AP is my own 40-point re-implementation of the KITTI protocol, so it is
close to, but not identical with, the official devkit.

### Distance (matched cars, IoU ≥ 0.5)

| Data | Method | Median error | MAE 0–20 m | MAE 20–40 m | MAE > 40 m | within 10 % |
|---|---|---|---|---|---|---|
| Course, 82 cars | ground plane (brief method) | 2.1 m | 1.9 m | 4.6 m | 21.2 m³ | 49 % |
| Course, 82 cars | box height (baseline) | 1.4 m | 1.4 m | 2.3 m | 2.9 m | 73 % |
| KITTI 300, 989 cars | ground plane | 2.8 m | 1.7 m | 6.2 m | 13.7 m | 42 % |
| KITTI 300, 992 cars | box height | 1.5 m | 1.4 m | 2.5 m | 3.4 m | 68 % |

³ One car at 67 m is estimated at 255 m; its box bottom is only ~5 px below the horizon.

## How the distance is computed

The camera coordinate system is the world system (R = I, t = 0); x points
right, y down, z forward. For a pixel (u, v) all possible 3D points lie on the ray

    X(s) = s · K⁻¹ (u, v, 1)ᵀ,   s > 0

A single image cannot tell where on this ray the point is. The extra knowledge
is the road: the camera is 1.65 m above it and level with it, so the road is the
plane **y = 1.65 m**. A car touches the road at the bottom edge of its box, so we
take the **bottom-centre pixel** of the YOLO box, cast its ray and intersect:

    r = K⁻¹ (u, v_bottom, 1)ᵀ
    s = 1.65 / r_y          (only if r_y > 0, i.e. the pixel is below the horizon)
    P = s · r
    distance = √(P_x² + P_z²)   (bird's-eye distance, same as the labels)

Code: `kitti_distance/geometry.py`, ~20 lines.

The ground-truth distance is the smallest bird's-eye distance from the camera to
the 4 corners and 4 edge midpoints of the 3D box. I re-implemented this for the
official KITTI labels and it reproduces the course labels to within 2 cm, so both
data sets use the same definition.

## Why it fails where it fails

* **Far cars.** With v measured from the horizon row c_y, the distance is
  d ≈ f·h / (v − c_y), so one pixel of error changes the distance by about
  **d² / (f·h)**: 0.3 m at 20 m, 1.3 m at 40 m, 3.8 m at 67 m (f = 721 px,
  h = 1.65 m). A box bottom that is 2 px off, or a road that rises by 1°,
  is enough to ruin far estimates. This is the main error source (see
  `results/*/distance_error.png`).
* **Slopes and pitch.** The flat-road, level-camera assumption breaks on hills
  and when the car brakes or pitches; the error has a sign that depends on the
  scene, visible as streaks in the scatter plot.
* **Box bottom is not the contact point.** Occluded cars (behind other cars),
  cars cut by the image border and loose YOLO boxes move v_bottom.
* **Very close cars** are cut by the bottom of the image. The camera cannot see
  road closer than about 6 m, so those estimates stop at ~6–7 m (red crosses).
* The **box-height baseline** (d ≈ f · 1.5 m / box height) does better here
  because an error of a few pixels in a 40 px tall box is a small relative error,
  while the same error near the horizon is a huge one. It depends on an assumed
  car height though, and fails for vans, trucks and truncated boxes. Combining
  both (ground plane near, height far) would be a natural next step.

## Run it

```bash
pip install -r requirements.txt
# course data (not included, from Moodle): data/KITTI_Selection/{images,calib,labels}
python run.py --data data/KITTI_Selection --format course --out results/course \
              --kitti-labels data/kitti_training/label_2      # optional FP audit
# 300 random official KITTI training images (downloads ~250 MB, KITTI licence)
python scripts/download_kitti_subset.py --n 300 --out data/kitti_training
python run.py --data data/kitti_training --format kitti --ids data/kitti300_ids.txt --out results/kitti300
pytest tests
```

Outputs per run: `metrics.json`, `per_scene.csv`, `detections.csv`,
`missed_cars.csv`, `worst_distance_errors.csv`, plots, and `annotated/`
images (ground truth green, YOLO red, yellow dot = projected point).

## Code map

| File | What it does |
|---|---|
| `kitti_distance/geometry.py` | ray casting, ground-plane intersection, GT distance from 3D boxes |
| `kitti_distance/metrics.py` | IoU, greedy matching, precision/recall, AP |
| `kitti_distance/evaluate.py` | TP / FP / ignored per detection, KITTI difficulty rules |
| `kitti_distance/data.py` | loaders for the course format and the official KITTI format |
| `kitti_distance/detector.py` | YOLOv8 wrapper, keeps only COCO class "car" |
| `run.py` | runs everything, writes tables, plots and images |

Matching: detections are sorted by confidence; each takes the free ground-truth
box with the highest IoU and counts as correct if IoU ≥ 0.5 (also reported at
0.7, the official KITTI value for cars). One car can only be matched once, so
a double detection counts as a false positive.

## Data and licence

KITTI (Geiger et al., 2012) is licensed CC BY-NC-SA 3.0. The dataset is not part
of this repository; only two annotated example frames in `docs/` are shown, with
attribution, under the same licence. Download: https://www.cvlibs.net/datasets/kitti/ The 20-scene selection was provided via the RWU Moodle course.
