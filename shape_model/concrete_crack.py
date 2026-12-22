"""Crack in concrete (Section 3.7 and Figure 10): four points in ten photographs. A point is marked by two red dots, one on
either side of the crack. The width is read where the line between the dots crosses the crack, and the profile is sampled
perpendicular to the crack, whose direction is the median slope of its centre over 35 pixel columns.

  python concrete_crack.py [PART PARTS]        output: work/crack/concrete_<tag>.csv
"""

import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

from lib import *
from model import *
from paths import IMAGES, work

READING = {1: 0.50, 2: 0.30, 3: 0.40, 4: 0.55}  # crack scale (mm), read after the photographs had been measured
EARLIER = {1: 0.40, 2: 0.30, 3: 0.30, 4: 0.50}  # crack scale (mm), earlier reading


def dots(img, y, s):
    """Centre and radius of the red dots above the label, whose frame begins at y (s = px/mm)."""
    b, g, r = [img[:, :, i].astype(int) for i in range(3)]
    red = ((r - np.maximum(g, b) > 50) & (r > 120)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(red, 8)
    out = []
    for i in range(1, n):
        size_ok = (0.3 * s) ** 2 < st[i, 4] < (3.5 * s) ** 2 and 0.5 < st[i, 2] / max(st[i, 3], 1) < 2.0
        if size_ok and y - 45 * s < cen[i][1] < y - 2 * s:
            out.append((cen[i][0], cen[i][1], np.sqrt(st[i, 4] / np.pi)))
    return sorted(out, key=lambda d: d[0])


def pairs(D, p):
    """Upper and lower dot of each point, from left to right."""
    out, used = [], set()
    for i, a in enumerate(D):
        if i in used:
            continue
        near = [(abs(a[0] - b[0]), k) for k, b in enumerate(D) if k != i and k not in used and 5 * p < abs(a[1] - b[1]) < 20 * p]
        if near and min(near)[0] < 4 * p:
            k = min(near)[1]
            used |= {i, k}
            out.append(sorted([a, D[k]], key=lambda d: d[1]))
    return sorted(out, key=lambda q: q[0][0])


def column(gf, x, ya, yb, p):
    """Profile of pixel column x across the crack between ya and yb, the y of the crack centre, and half its width at 50 % (mm)."""
    col = gf[:, x]
    j = ya + int(np.argmin(cv2.GaussianBlur(col[ya : yb + 1].reshape(-1, 1).astype(np.float32), (1, 9), 0).ravel()))
    W = int(3.45 * p)
    c = seg_darkness(col[j - W : j + W], p)
    a, b = cross_pair(c, W, np.percentile(c[W - 2 : W + 3], 70) / 2)
    half, centre = (b - a) / 2, j - W + (a + b) / 2
    W, jc = int(min(half, 1.3 * p) + 2.2 * p), int(round(centre))
    c = seg_darkness(col[jc - W : jc + W], p)
    return target_profile(c, min(max(j - jc + W, 3), len(c) - 4), p), centre, half / p


def perpendicular(gf, x, ya, yb, p):
    """Five neighbouring profiles across the crack at column x, perpendicular to it, and its inclination (degrees)."""
    y = np.array([column(gf, x + d, ya, yb, p)[1] for d in range(-26, 27)])
    c = y[9:44]  # the 35 columns around x
    t = np.arctan(np.median([(c[j] - c[i]) / (j - i) for i in range(0, 35, 2) for j in range(i + 17, 35, 2)]))
    W = int(4.6 * p)
    u, v = np.arange(-W, W + 1, dtype=np.float32), np.arange(-2, 3, dtype=np.float32)
    mx = (x + v[None] * np.cos(t) - u[:, None] * np.sin(t)).astype(np.float32)
    my = (y[26] + v[None] * np.sin(t) + u[:, None] * np.cos(t)).astype(np.float32)
    patch = cv2.remap(gf, mx, my, cv2.INTER_CUBIC)
    return np.array([column(patch, k, W - int(0.8 * p), W + int(0.8 * p), p)[0] for k in range(5)]), np.degrees(t)


def measure(tag):
    img, gf = load("concrete_crack", tag)
    R = rois(img, gauge=False)
    by, bh = R["BC"][1], R["BC"][3]
    rows, _ = bar_rows(gf, R["frame"], list(range(int(by + 0.12 * bh), int(by + 0.88 * bh))))
    p = float(np.median([q["pxmm"] for q in rows]))
    bank = shape_bank(rows, WIDTHS_THIN, KAPPA, joined=True)  # the concrete is above the texture limit
    fit, out = fit_threshold(*barprof(rows[1::2])), []
    for point, (a, b) in enumerate(pairs(dots(img, R["frame"][1], R["s"]), p), 1):
        ya, yb = int(a[1] + a[2] + 0.4 * p), int(b[1] - b[2] - 0.4 * p)
        x_at = lambda y: int(round(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])))
        x = x_at(column(gf, x_at((ya + yb) / 2), ya, yb, p)[1])
        Z, t = perpendicular(gf, x, ya, yb, p)
        est, lo, hi = [float(v[2]) for v in bank.measure(Z)]
        r = dict(
            tag=tag, point=point, inclination=t, proposed=est, lo=lo, hi=hi, threshold=calibrated(Z, fit)[2], fixed60=width_at(Z, 0.6)[2]
        )
        out.append(r)
    return pd.DataFrame(out).round(4)


def summary(O):
    g = O.groupby("point")[["proposed", "threshold", "fixed60"]]
    T = pd.concat([pd.Series(READING, name="crack_scale"), g.mean(), g.std().add_suffix("_sd")], axis=1)
    print(T.round(3).to_string())
    for name, r in (("crack-scale reading", READING), ("earlier reading", EARLIER)):
        v = O.point.map(r)
        print(f"the 90 % range holds the {name} in {((O.lo - 0.003 <= v) & (v <= O.hi + 0.003)).sum()} of {len(O)} measurements")


if __name__ == "__main__":
    part, parts = [int(v) for v in sys.argv[1:3]] or (0, 1)
    tags = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(IMAGES, "concrete_crack", "*.webp")))
    for n, tag in enumerate(tags):
        out = os.path.join(work("crack"), f"concrete_{tag}.csv")
        if n % parts == part and not os.path.exists(out):
            d = measure(tag)
            d.to_csv(out, index=False)
            print(tag, "width at the four points (mm):", d.proposed.tolist(), flush=True)
    summary(pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(work("crack"), "concrete_*.csv")))]))
