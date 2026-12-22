"""Variants of the method (Table 3 and Section 3.5), mean absolute error of single rows per photograph.

python variants.py [PART PARTS]   1, 8, 64 and 256 templates per thickness; one template with the mean of 1, 3 and 5 pixel rows
                                  output: work/variants/<tag>.csv
python variants.py seeds          four random seeds of the training on the first test photograph of each surface, one template
"""

import os
import sys

import numpy as np
import pandas as pd

from features import features
from gauge import clip_level
from lib import *
from model import *
from paths import RESULTS, work


def score(est, tr):
    e = np.abs(est - tr)
    return e.mean(), (e <= 0.05).mean()  # as in the paper; an error of exactly 0.05 mm can fall on either side by rounding


def averaged(D, h):
    """Profiles of the gauge rows with the brightness averaged over h pixel rows before the profile is taken."""
    gf, Z = load(D["surface"], D["tag"])[1], []
    centre = gauge_lines(gf, D["R"])
    for y, k, x0, W in D["meta"]:
        c = seg_darkness(gf[y - h // 2 : y + h // 2 + 1, x0 : x0 + 2 * W].mean(0), D["p"])
        Z.append(target_profile(c, int(round(centre(y)[k] - x0)), D["p"]))
    return np.array(Z)


def measure(D):
    clip, tr, r = clip_level(D["surface"]), D["tr"], dict(tag=D["tag"], surface=D["surface"])
    dec, codes = train(*barprof(D["rows"][::2]), templates=256)
    held = barprof(D["rows"][1::2][::3])
    for k in (1, 8, 64, 256):
        r[f"templates_{k}"], r[f"templates_{k}_within"] = score(Bank(dec, codes[:k], clip=clip).calibrate(*held).measure(D["Z"])[0], tr)
    one = Bank(dec, codes[:1], clip=clip).calibrate(*held)
    for h in (1, 3, 5):
        r[f"rows_{h}"], r[f"rows_{h}_within"] = score(one.measure(averaged(D, h))[0], tr)
    return r


if __name__ == "__main__":
    A = pd.read_csv(os.path.join(RESULTS, "photographs.csv")).query("use == 'test'").reset_index(drop=True)
    if sys.argv[1:] == ["seeds"]:
        for _, s in A.groupby("surface", sort=False).head(1).iterrows():
            D, e = features(s.tag, s.surface), []
            for seed in range(4):
                dec, codes = train(*barprof(D["rows"][::2]), templates=1, seed=seed)
                bank = Bank(dec, codes, clip=clip_level(s.surface)).calibrate(*barprof(D["rows"][1::2][::3]))
                e.append(score(bank.measure(D["Z"])[0], D["tr"])[0])
            print(s.tag, s.surface, np.round(e, 4).tolist(), f"range {max(e) - min(e):.4f} mm", flush=True)
        sys.exit()
    part, parts = [int(v) for v in sys.argv[1:3]] or (0, 1)
    for i, s in A.iterrows():
        out = os.path.join(work("variants"), f"{s.tag}.csv")
        if i % parts == part and not os.path.exists(out):
            r = measure(features(s.tag, s.surface))
            pd.DataFrame([r]).round(4).to_csv(out, index=False)
            print({k: v if isinstance(v, str) else round(float(v), 4) for k, v in r.items()}, flush=True)
