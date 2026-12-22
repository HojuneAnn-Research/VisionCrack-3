"""Effect of the inclination of a line, and its correction, on the printed gauge lines of 15 photographs. The rows of a line are
resampled so that they cross it at an angle theta from its perpendicular; barcode, model and templates are those of the photograph.
theta is estimated from the centres of 35 neighbouring rows, and the width is multiplied by its cosine.

  python inclination.py [PART PARTS]        output: work/inclination/<tag>.csv (one line per angle)
"""

import os
import sys

import cv2
import numpy as np
import pandas as pd

from features import features
from gauge import clip_level
from lib import *
from model import *
from paths import RESULTS, work

ANGLES = [0, 5, 10, 15, 20, 30]
WIDTHS_WIDE = np.round(np.arange(0.35, 3.1001, 0.005), 4)  # an inclined line of 2.5 mm is read wider than 2.75 mm


def inclined_rows(gf, x, y, t, tilt, k, p):
    """Rows that cross gauge line k at the angle t (radians) around the point (x, y): positions along the line, profiles, centres."""
    u, v = [np.arange(-int(q * p), int(q * p) + 1).astype(float) for q in (3.2, 2.6)]
    mx = (x + u[None] * np.cos(t) - v[:, None] * np.sin(t)).astype(np.float32)
    my = (y + u[None] * np.sin(t) + v[:, None] * np.cos(t)).astype(np.float32)
    patch = cv2.remap(gf, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(float)
    mid, half, Z, centre = len(u) // 2, int((2.3 if TRUTH[k] <= 1.0 else 3.0) * p), [], []
    for row, dv in zip(patch, v):
        j = int(round(mid + np.tan(t + tilt) * dv))
        lo = max(0, j - half)
        c = seg_darkness(row[lo : min(len(u), j + half + 1)], p)
        i, h = int(np.clip(j - lo, 3, len(c) - 4)), int(0.45 * p)
        if i - h > 0:  # darkest position near the expected centre
            i = i - h + int(np.argmax(cv2.GaussianBlur(c[i - h : i + h + 1].reshape(1, -1), (9, 1), 0).ravel()))
        a, b = cross_pair(c, i, np.percentile(c[max(0, i - 2) : i + 3], 70) / 2)
        centre.append(lo + (a + b) / 2 - mid)
        Z.append(target_profile(c, i, p))
    return v, np.array(Z), np.array(centre)


def measure(D):
    gf, p, R = load(D["surface"], D["tag"])[1], D["p"], D["R"]
    bank = shape_bank(D["rows"], clip=clip_level(D["surface"]))
    wide = Bank(bank.dec, bank.codes, WIDTHS_WIDE, bank.clip)
    wide.tau, wide.tau_range = bank.tau, bank.tau_range
    cy, ch = R["CR"][1], R["CR"][3]
    centre, y1, y2, ym = gauge_lines(gf, R), cy + 0.25 * ch, cy + 0.75 * ch, cy + ch / 2
    out = []
    for theta in ANGLES:
        for k in range(14):
            tilt = np.arctan((centre(y2)[k] - centre(y1)[k]) / (y2 - y1))  # small tilt of the line in the photograph
            v, Z, c = inclined_rows(gf, float(centre(ym)[k]), ym, np.radians(theta), tilt, k, p)
            keep = np.arange(26, len(v) - 26, 2)
            est = wide.measure(Z[keep])[0]
            for w, a in zip(est, keep):
                s = [(c[j] - c[i]) / (v[j] - v[i]) for i in range(a - 17, a + 18, 2) for j in range(i + 17, a + 18, 2)]
                out.append((theta, TRUTH[k], w, w * np.cos(np.arctan(np.median(s)))))
    O = pd.DataFrame(out, columns=["theta", "printed", "read", "corrected"])
    e = pd.DataFrame(
        dict(
            theta=O.theta,
            not_corrected=(O["read"] - O.printed).abs(),
            corrected=(O.corrected - O.printed).abs(),
            ratio=O["read"] / O.printed,
        )
    )
    return e.groupby("theta").mean().reset_index().assign(tag=D["tag"], surface=D["surface"])


if __name__ == "__main__":
    part, parts = [int(v) for v in sys.argv[1:3]] or (0, 1)
    for i, s in pd.read_csv(os.path.join(RESULTS, "thin_bars.csv")).iterrows():
        out = os.path.join(work("inclination"), f"{s.tag}.csv")
        if i % parts == part and not os.path.exists(out):
            d = measure(features(s.tag, s.surface))[["tag", "surface", "theta", "not_corrected", "corrected", "ratio"]]
            d.round(4).to_csv(out, index=False)
            print(d.round(4).to_string(index=False), flush=True)
