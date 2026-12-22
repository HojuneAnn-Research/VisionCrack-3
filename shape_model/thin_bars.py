"""Widths below the thinnest bar (Section 3.6). The bars of 0.50 and 1.00 mm are left out, and the gauge lines of 0.50 to 1.00 mm
are measured in 15 photographs without and with the profiles joined from the edges of the thicker bars, and with all bars.
One template per thickness (zero shape code). The threshold is chosen and calibrated on the same profiles.

  python thin_bars.py [PART PARTS]        output: work/thin_bars/<tag>.csv
"""

import os
import sys
import time

import numpy as np
import pandas as pd

from features import features
from gauge import clip_level
from lib import *
from model import *
from paths import RESULTS, work

CASES = [("without", 1.5, False), ("joined", 1.5, True), ("all_bars", 0.0, False)]


def measure(D):
    thin = D["tr"] <= 1.0 + 1e-9
    Z, tr, rows, r = D["Z"][thin], D["tr"][thin], D["rows"], dict(tag=D["tag"], surface=D["surface"])
    for name, thinnest, joined in CASES:
        P, W = barprof(rows[::2], hold=thinnest)
        Pu, Wu = barprof(rows[1::2], hold=thinnest)
        n = len(P)
        if joined:
            (P, W), (Pu, Wu) = add_joined(P, W), add_joined(Pu, Wu)
        dec, codes = train(P, W, n)
        E = Bank(dec, codes[:1], WIDTHS_THIN, clip_level(D["surface"])).errors(Z)[0]
        est, thr = WIDTHS_THIN[E.argmin(0).numpy()], fill(calibrated(D["Z"], fit_threshold(Pu, Wu)))[thin]
        r.update(
            {
                f"templates_{name}": np.abs(est - tr).mean(),
                f"threshold_{name}": np.abs(thr - tr).mean(),
                f"threshold_{name}_bias": (thr - tr).mean(),
            }
        )
    return r


if __name__ == "__main__":
    part, parts = [int(v) for v in sys.argv[1:3]] or (0, 1)
    for i, s in pd.read_csv(os.path.join(RESULTS, "thin_bars.csv")).iterrows():
        out = os.path.join(work("thin_bars"), f"{s.tag}.csv")
        if i % parts != part or os.path.exists(out):
            continue
        t = time.time()
        r = measure(features(s.tag, s.surface))
        pd.DataFrame([r]).round(4).to_csv(out, index=False)
        print(
            {k: round(float(v), 4) if k.startswith("t") and k != "tag" else v for k, v in r.items()}, f"{time.time() - t:.0f} s", flush=True
        )
