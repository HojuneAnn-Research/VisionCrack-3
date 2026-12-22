"""Printed gauge on five surfaces (Table 2 and Sections 3.2 to 3.4): every pixel row of the 14 lines in the 44 test photographs.

  python gauge.py            measure all photographs (about 1 min each)
  python gauge.py 0 2        first half; run "python gauge.py 1 2" next to it for the second half
  python gauge.py summary    averages by surface of the photographs measured so far

work/gauge_rows/<tag>.csv has one line per pixel row and gauge line, with the printed width and the measured widths:
  proposed (range lo, hi)   templates of the shape model trained on the bars of the same photograph
  threshold                 threshold chosen and calibrated on the bars
  calibrated60, fixed60     width at 60 % of the plateau, with and without calibration on the bars
  gaussian_blur             rectangle blurred by a Gaussian whose width is fitted to the bars
"""

import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import erf

from features import features
from lib import *
from model import *
from paths import RESULTS, work

METHODS = ["fixed60", "gaussian_blur", "calibrated60", "threshold", "proposed"]


def clip_level(surface):
    """A4 paper is below the texture limit of the paper (0.025), the other four surfaces are above it."""
    return NO_CLIP if surface == "A4_paper" else KAPPA


def gaussian_blur(Z, P, Wd, clip):
    """Widths from a rectangle blurred by a Gaussian; its standard deviation is fitted to the bars P of thickness Wd."""

    def model(w, s, sd):
        x = X[None, :] - s[:, None]
        q = np.sqrt(2) * sd
        return 0.5 * (erf((x + w[:, None] / 2) / q) - erf((x - w[:, None] / 2) / q))

    sds, Pc = np.arange(0.02, 0.301, 0.01), np.maximum(P, clip)
    err = [((np.maximum(model(Wd, np.zeros(len(Wd)), sd), clip) - Pc) ** 2).sum(1).mean() for sd in sds]
    w, s = [v.ravel() for v in np.meshgrid(WIDTHS, SHIFTS, indexing="ij")]
    T = np.maximum(model(w, s, sds[int(np.argmin(err))]), clip).astype(np.float32)
    E = (T**2).sum(1)[:, None] - 2 * T @ np.maximum(Z, clip).astype(np.float32).T
    return WIDTHS[E.reshape(len(WIDTHS), len(SHIFTS), -1).min(1).argmin(0)]


def measure(D):
    clip, Z = clip_level(D["surface"]), D["Z"]
    est, lo, hi = shape_bank(D["rows"], clip=clip).measure(Z)
    P, Wd = barprof(D["rows"][1::2])  # bars that were not used for training
    r = dict(tag=D["tag"], surface=D["surface"], line=D["meta"][:, 1], row=D["meta"][:, 0], printed=D["tr"], proposed=est, lo=lo, hi=hi)
    r["threshold"] = fill(calibrated(Z, fit_threshold(P, Wd)))
    r["calibrated60"] = fill(calibrated(Z, fit_fixed(P, Wd)))
    r["fixed60"] = fill(width_at(Z, 0.6))
    r["gaussian_blur"] = gaussian_blur(Z, P, Wd, clip)
    return pd.DataFrame(r).round(4)


def summary():
    G = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(work("gauge_rows"), "*.csv")))])
    e = pd.DataFrame({m: (G[m] - G.printed).abs() for m in METHODS})
    e["coverage"] = ((G.printed >= G.lo - 0.003) & (G.printed <= G.hi + 0.003)).astype(float)
    P = e.groupby([G.surface, G.tag]).mean()
    T = P.groupby("surface", sort=False).mean()
    T.loc["all photographs"] = P.mean()
    print(f"{G.tag.nunique()} photographs, {len(G)} rows: mean absolute error (mm) and coverage of the 90 % range")
    print(T.round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1:] != ["summary"]:
        part, parts = [int(v) for v in sys.argv[1:3]] or (0, 1)
        A = pd.read_csv(os.path.join(RESULTS, "photographs.csv")).query("use == 'test'").reset_index(drop=True)
        for i, s in A.iterrows():
            out = os.path.join(work("gauge_rows"), f"{s.tag}.csv")
            if i % parts != part or os.path.exists(out):
                continue
            t = time.time()
            d = measure(features(s.tag, s.surface))
            d.to_csv(out, index=False)
            print(
                s.tag,
                s.surface,
                " ".join(f"{m} {(d[m] - d.printed).abs().mean():.4f}" for m in METHODS),
                f"{time.time() - t:.0f} s",
                flush=True,
            )
    summary()
