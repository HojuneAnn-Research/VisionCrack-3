"""Crack in a painted wall (Section 3.7): five pixel rows centred on the line where the crack scale read 0.40 mm, in ten
photographs with the barcode on transparent film and ten with the same barcode on opaque film.
results/wall_crack_rows.csv gives the pixel row of the line (yb) and the pixel column of the crack (cx) in each photograph.

  python wall_crack.py [wall_crack | wall_crack_opaque_film]        output: work/crack/<folder>.csv
"""

import os
import sys

import cv2
import numpy as np
import pandas as pd

from lib import *
from model import *
from paths import RESULTS, work


def measure(folder, tag, yb, cx, rng):
    img, gf = load(folder, tag)
    R = rois(img, gauge=False)
    by, bh = R["BC"][1], R["BC"][3]
    rows, _ = bar_rows(gf, R["frame"], list(range(int(by + 0.12 * bh), int(by + 0.88 * bh))))
    p = float(np.median([w["pxmm"] for w in rows]))
    bank = shape_bank(rows, WIDTHS_THIN, NO_CLIP, joined=True, rng=rng)  # the wall is below the texture limit
    W, Z = int(2.2 * p), []
    for y in range(yb - 2, yb + 3):
        near = cv2.GaussianBlur(gf[y, cx - 80 : cx + 81].reshape(1, -1), (9, 1), 0).ravel()
        x0 = cx - 80 + int(np.argmin(near)) - W
        Z.append(target_profile(seg_darkness(gf[y, x0 : x0 + 2 * W], p), W, p))
    est, lo, hi = bank.measure(Z)
    fit = fit_threshold(*barprof(rows[1::2]))
    r = dict(film=folder, tag=tag, row=range(-2, 3), proposed=est, lo=lo, hi=hi, threshold=calibrated(Z, fit), fixed60=width_at(Z, 0.6))
    return pd.DataFrame(r).round(4)


if __name__ == "__main__":
    folder = (sys.argv[1:] or ["wall_crack"])[0]
    out, rng = [], np.random.default_rng(0)
    for _, s in pd.read_csv(os.path.join(RESULTS, "wall_crack_rows.csv")).query("folder == @folder").iterrows():
        out.append(measure(folder, s.tag, int(s.yb), int(s.cx), rng))
        print(s.tag, "width of the five rows (mm):", out[-1].proposed.tolist(), flush=True)
    O = pd.concat(out)
    O.to_csv(os.path.join(work("crack"), f"{folder}.csv"), index=False)
    print("row on the line, ten photographs (mm)")
    print(O[O.row == 0][["proposed", "threshold", "fixed60"]].agg(["mean", "std"]).round(3).to_string())
    print("mean of the ten photographs in the five rows:", O.groupby("row").proposed.mean().round(3).tolist())
