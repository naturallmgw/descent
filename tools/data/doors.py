"""Make public/data/door-numbers.csv: MADE-UP photos of hand-painted house numbers for lesson X2.

Each "photo" is a 16 x 16 grey image of one painted digit on a door in the invented town of Riverbend.
The digit shapes come from scikit-learn's handwritten digits (images 1200 onwards only; the lesson
uses images 0 to 1199 as its clean source data, so no shape is in both). Each shape is painted on a
door with its own paint, brush width and wood grain, then photographed one to three times under different light:
an angle that squashes the digit sideways, rotation, shift, a lighting gradient, blur and sensor noise. Some doors have light paint on a dark door.
Deliberate problems for the lesson to find: a few photos uploaded twice, a few unreadable photos and
some wrong labels. Pixels are stored as 256 hex characters (0 to f) per photo to keep the file small.
Run from the site folder:  python tools/data/doors.py
"""
import numpy as np, pandas as pd
from scipy import ndimage
from sklearn.datasets import load_digits

rng = np.random.default_rng(11)
d = load_digits()
shapes, digits = d.images[1200:] / 16, d.target[1200:]
n_doors = 260
pick = rng.choice(len(shapes), n_doors, replace=False)

def paint(shape, paint_level, door_level):
    big = ndimage.zoom(shape, 2, order=1).clip(0, 1)                 # 16 x 16
    if rng.random() < 0.5:                                             # a broad brush: thicker strokes
        big = ndimage.grey_dilation(big, size=(2, 2))
    squash = rng.uniform(0.82, 1.0)                                    # photographed at an angle
    big = ndimage.affine_transform(big, [[1, 0], [0, 1 / squash]], offset=[0, 7.5 - 7.5 / squash], order=1)
    yy, xx = np.mgrid[0:16, 0:16]
    grain = 0.05 * np.sin(yy * rng.uniform(1.5, 2.5) + rng.uniform(0, 6) + 0.3 * np.sin(xx / 3))  # wood grain
    return door_level + grain + (paint_level - door_level) * big.clip(0, 1)

def photograph(img):
    a = ndimage.rotate(img, rng.normal(0, 6), reshape=False, order=1, mode="nearest")
    a = ndimage.shift(a, rng.normal(0, 0.8, 2), order=1, mode="nearest")
    yy, xx = np.mgrid[0:16, 0:16] / 15 - 0.5
    gx, gy = rng.normal(0, 0.12, 2)
    a = a * (rng.uniform(0.8, 1.1)) + gx * xx + gy * yy               # exposure and a lighting gradient
    a = ndimage.gaussian_filter(a, rng.uniform(0.15, 0.5))
    a = a + rng.normal(0, 0.025, a.shape)
    return np.clip(np.round(a * 15), 0, 15).astype(int)

rows = []
pid = 0
for k, i in enumerate(pick):
    door = f"D{k + 1:03d}"
    if rng.random() < 0.3:                                             # light paint on a dark door
        door_level, paint_level = rng.uniform(0.05, 0.2), rng.uniform(0.75, 0.95)
    else:
        door_level, paint_level = rng.uniform(0.65, 0.9), rng.uniform(0.0, 0.2)
    img = paint(shapes[i], paint_level, door_level)
    for _ in range(rng.choice([1, 2, 3], p=[0.3, 0.45, 0.25])):
        pid += 1
        rows.append(dict(photo_id=f"P{pid:04d}", door_id=door, label=int(digits[i]), px=photograph(img)))

n = len(rows)
# unreadable: almost no contrast (overexposed or out of focus)
for j in rng.choice(n, 9, replace=False):
    a = rows[j]["px"].astype(float)
    rows[j]["px"] = np.clip(np.round(a.mean() + 0.12 * (a - a.mean()) + rng.normal(0, 0.4, a.shape)), 0, 15).astype(int)
# wrong labels typed by the collector
wrong = rng.choice(n, 14, replace=False)
for j in wrong:
    rows[j]["label"] = int(rng.choice([c for c in range(10) if c != rows[j]["label"]]))
# a few photos uploaded twice
for j in rng.choice(n, 7, replace=False):
    pid += 1
    rows.append(dict(rows[j], photo_id=f"P{pid:04d}"))

order = rng.permutation(len(rows))
out = pd.DataFrame([{"photo_id": rows[j]["photo_id"], "door_id": rows[j]["door_id"], "label": rows[j]["label"],
                     "pixels": "".join("0123456789abcdef"[v] for v in rows[j]["px"].ravel())} for j in order])
out.to_csv("public/data/door-numbers.csv", index=False)
print(len(out), "photos of", out["door_id"].nunique(), "doors; wrong labels at rows", sorted(int(np.where(order == j)[0][0]) for j in wrong))
