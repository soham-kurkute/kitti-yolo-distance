"""Download KITTI labels + calibration and a random subset of training images.

The full image zip is 12 GB; remotezip fetches single files with HTTP range
requests, so only the chosen images are downloaded. KITTI licence: CC BY-NC-SA 3.0.
"""
import argparse
import io
import os
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from remotezip import RemoteZip

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data/kitti_training")
ap.add_argument("--ids-out", default="data/kitti300_ids.txt")
a = ap.parse_args()
out = Path(a.out)
root = out.parent

for name in ("data_object_label_2.zip", "data_object_calib.zip"):
    if not (out / ("label_2" if "label" in name else "calib")).exists():
        print("downloading", name)
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(BASE + name).read())).extractall(root / "_kitti")
for sub in ("label_2", "calib"):
    src = root / "_kitti" / "training" / sub
    if src.exists():
        out.mkdir(parents=True, exist_ok=True)
        os.replace(src, out / sub)

ids = sorted(p.stem for p in (out / "label_2").glob("*.txt"))
ids = [i for i in ids if any(l.startswith("Car ") for l in open(out / "label_2" / f"{i}.txt"))]
random.seed(a.seed)
sel = sorted(random.sample(ids, a.n))
Path(a.ids_out).write_text("\n".join(sel))
(out / "image_2").mkdir(parents=True, exist_ok=True)


def fetch(chunk):
    with RemoteZip(BASE + "data_object_image_2.zip") as z:
        for i in chunk:
            dst = out / "image_2" / f"{i}.png"
            if not dst.exists():
                dst.write_bytes(z.read(f"training/image_2/{i}.png"))


with ThreadPoolExecutor(8) as ex:
    list(ex.map(fetch, [sel[k::8] for k in range(8)]))
print(f"{len(sel)} images in {out / 'image_2'}, ids in {a.ids_out}")
