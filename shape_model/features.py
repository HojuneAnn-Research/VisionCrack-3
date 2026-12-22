"""Single-row profiles of one photograph: rows of the barcode (D["rows"]) and, for a photograph of the printed gauge,
rows of the 14 lines (D["Z"]) with their printed width (D["tr"]), pixel row and line number (D["meta"])."""

import os
import pickle

import numpy as np

from lib import *
from paths import work

WINDOW = 2.2  # window beside a gauge line (mm)
MARGIN = 3  # pixel rows left out at the two ends of the bars


def features(tag, surface):
    """Profiles of images/<surface>/<tag>.JPG, kept in work/features."""
    f = os.path.join(work("features"), f"{tag}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    D = extract(*load(surface, tag))
    D.update(tag=tag, surface=surface)
    pickle.dump(D, open(f, "wb"))
    return D


def extract(img, gf, gauge=True):
    R = rois(img, gauge=gauge)
    _, by, _, bh = R["BC"]
    ys = list(range(int(by + 0.12 * bh), int(by + 0.88 * bh)))
    med = ys[len(ys) // 4 : 3 * len(ys) // 4]
    rows, (sm, _) = bar_rows(gf, R["frame"], ys, med)
    if not rows:
        raise RuntimeError(f"{len(sm)} bars were found in the barcode instead of 18")
    a, b = [float(np.median([w[k] for w in rows])) for k in ("a", "pxmm")]
    top, bottom = bar_extent(gf, R, a, b)
    ys = list(range(int(np.ceil(top + MARGIN)), int(np.floor(bottom - MARGIN)) + 1))
    rows, _ = bar_rows(gf, R["frame"], ys, med)
    p = float(np.median([w["pxmm"] for w in rows]))
    D = dict(p=p, rows=rows, R=R)
    if gauge:
        centre = gauge_lines(gf, R)
        Z, tr, meta = [], [], []
        for y in gauge_rows(R):
            cc = centre(y)
            for k in range(14):
                W = int((TRUTH[k] / 2 + WINDOW) * p)
                x0 = int(round(cc[k])) - W
                Z.append(target_profile(seg_darkness(gf[y, x0 : x0 + 2 * W], p), int(round(cc[k] - x0)), p))
                tr.append(TRUTH[k])
                meta.append((y, k, x0, W))
        D.update(Z=np.array(Z), tr=np.array(tr), meta=np.array(meta))
    return D
