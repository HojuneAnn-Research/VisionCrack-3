"""VisionCrack (Raupov et al. 2025) reproduced from the description in its paper and applied to the same single rows (Table 2, first row):
Gaussian blur and Otsu binarisation of the barcode and gauge regions, pixel widths of the 18 bars averaged in five groups (k-means,
5-95 % trimmed mean), straight line of mm/px against the pixel width, and the black run through the centre of the line in each row.

  python visioncrack.py        output: work/visioncrack.csv (one line per photograph)
"""

import os

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from features import features
from lib import load
from paths import RESULTS, WORK


def binary(region):
    return cv2.threshold(cv2.GaussianBlur(region, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def runs(row):
    """Start and end of the black runs of a binary row."""
    d = np.diff(np.r_[0, (row == 0).astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def trimmed_mean(v):
    lo, hi = np.percentile(v, [5, 95])
    return v[(v >= lo) & (v <= hi)].mean()


def measure(D):
    """Width (mm) of every row of the gauge lines; NaN where no black run holds the centre of the line."""
    g = load(D["surface"], D["tag"])[1].astype(np.uint8)
    x, y, w, h = D["R"]["BC"]
    bars = [r for r in ([e - s for s, e in runs(row) if e - s > 6] for row in binary(g[y : y + h, x : x + w])) if len(r) == 18]
    v = np.array(bars, float).ravel()
    np.random.seed(0)
    cen, group = kmeans2(v.reshape(-1, 1), 5, minit="++", seed=0)
    px = np.array([trimmed_mean(v[group == k]) for k in np.argsort(cen.ravel())])
    a, b = np.polyfit(px, np.array([0.5, 1.0, 1.5, 2.0, 2.5]) / px, 1)
    x, y, w, h = D["R"]["CR"]
    gauge = binary(g[y : y + h, x : x + w])
    W = np.full(len(D["tr"]), np.nan)
    for i, (row, _, x0, half) in enumerate(D["meta"]):
        c = int(x0 + half - x)
        for s, e in runs(gauge[int(row - y)]):
            if s <= c < e:
                W[i] = e - s
                break
    return W * (a * W + b)


if __name__ == "__main__":
    out = []
    for _, s in pd.read_csv(os.path.join(RESULTS, "photographs.csv")).query("use == 'test'").iterrows():
        D = features(s.tag, s.surface)
        e = np.abs(measure(D) - D["tr"])
        read = np.isfinite(e)
        out.append(
            dict(tag=s.tag, surface=s.surface, mae=e[read].mean(), within_005=(e[read] <= 0.05).mean(), rows=len(e), rows_read=read.sum())
        )
    O = pd.DataFrame(out)
    O.round(4).to_csv(os.path.join(WORK, "visioncrack.csv"), index=False)
    print(O.groupby("surface", sort=False)[["mae", "within_005"]].mean().round(3).to_string())
    print("all photographs:", O[["mae", "within_005"]].mean().round(3).to_dict(), "rows read:", O.rows_read.sum(), "of", O.rows.sum())
