"""Numbers of the paper from the saved results in results/ (no photograph is measured).

python report.py
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import t as student
from scipy.stats import wilcoxon

from concrete_crack import summary
from paths import RESULTS

SURFACES = ["A4_paper", "wall", "porous_concrete", "fabric", "grey_concrete"]
METHODS = ["visioncrack", "fixed60", "gaussian_blur", "calibrated60", "threshold", "proposed"]


def table(name):
    return pd.read_csv(os.path.join(RESULTS, name + ".csv"))


def heading(text):
    print("\n" + text + "\n" + "-" * len(text))


def by_surface(T, columns):
    q = T.groupby("surface")[columns].mean().loc[SURFACES]
    q.loc["all"] = T[columns].mean()
    return q.T


def interval(d, level=0.95):
    """Mean and confidence limits of the mean (Student's t)."""
    h = student.ppf((1 + level) / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


pd.set_option("display.width", 200)
M = table("table2_methods")
heading("Table 2: mean absolute error of single rows (mm)")
Q = by_surface(M, METHODS)
Q["within 0.05 mm (%)"] = [100 * M[m + "_within"].mean() for m in METHODS]
print(Q.round(3).assign(**{"within 0.05 mm (%)": Q["within 0.05 mm (%)"].round(1)}).to_string())
print(
    f"{M['rows'].sum()} rows; proposed lower than "
    + ", ".join(f"{m} by {100 * (1 - M.proposed.mean() / M[m].mean()):.0f} %" for m in ("visioncrack", "fixed60", "calibrated60"))
)
print("standard deviation of the error between photographs:", M.groupby("surface").proposed.std().loc[SURFACES].round(4).to_dict())
print("threshold chosen on the bars:", {s: [float(v) for v in (g.min(), g.max())] for s, g in M.groupby("surface").chosen_threshold})

heading("Proposed minus threshold chosen on the bars, paired by photograph (mm)")
for s in SURFACES:
    d = (M.proposed - M.threshold)[M.surface == s]
    m, lo, hi = interval(d)
    print(
        f"{s:16s} {m:+.3f}, 95 % interval {lo:+.3f} to {hi:+.3f}, Wilcoxon p = {wilcoxon(d, mode='exact')[1]:.3f}, proposed better in {(d < 0).sum()} of {len(d)}"
    )

heading("Figure 7b: mean absolute error (mm) with one threshold for all surfaces")
F = table("fixed_threshold")
print(by_surface(F, [c for c in F if c.startswith("threshold")]).round(3).to_string())

heading("Table 3: variants")
V = table("table3_variants")
for c in ["templates_1", "templates_8", "templates_64", "templates_256", "rows_1", "rows_3", "rows_5"]:
    print(f"{c:14s} {V[c].mean():.3f} mm, {100 * V[c + '_within'].mean():.1f} % within 0.05 mm")

heading("Section 3.4: coverage of the range")
C = table("range_coverage")
print(by_surface(C, ["coverage_50", "coverage_80", "coverage_90", "coverage_95", "width_90"]).round(3).to_string())
print("90 % range over the photographs: {:.1f} %, 95 % interval {:.1f} to {:.1f} %".format(*[100 * v for v in interval(C.coverage_90)]))

heading("Every row (repeated run): by printed width, and errors above 0.10 mm")
G = pd.concat([pd.read_csv(f).assign(surface=os.path.basename(f)[:-4]) for f in glob.glob(os.path.join(RESULTS, "gauge_rows", "*.csv"))])
G["error"] = G.proposed - G.printed
G["mae"] = G.error.abs()
G["inside"] = (G.printed >= G.lo - 0.003) & (G.printed <= G.hi + 0.003)
G["width"] = G.hi - G.lo
groups = [
    ("0.50", G.printed == 0.5),
    ("0.55-0.95", G.printed.between(0.51, 0.99)),
    ("1.00", G.printed == 1.0),
    ("1.50-2.50", G.printed > 1.01),
    ("all", G.printed > 0),
]
for name, k in groups:
    q = G[k].groupby("tag")[["mae", "inside", "width"]].mean().mean()
    print(f"{name:10s} error {q.mae:.3f} mm, coverage {100 * q.inside:.0f} %, width of the range {q.width:.3f} mm")
large = (
    pd.DataFrame({m: (G[m] - G.printed).abs() > 0.10 for m in ("proposed", "threshold")})
    .groupby([G.surface, G.tag])
    .mean()
    .groupby("surface")
    .mean()
)
print("share of rows with an error above 0.10 mm (%):", (100 * large.loc[SURFACES]).round(1).T.to_dict())
n = sum(
    int((d.mae.values[np.argsort(-d.width.values, kind="stable")[: int(round(0.1 * len(d)))]] > 0.10).sum()) for _, d in G.groupby("tag")
)
print(
    f"{(G.mae > 0.10).sum()} errors above 0.10 mm, {100 * n / (G.mae > 0.10).sum():.0f} % of them in the tenth of the rows with the widest ranges"
)

heading("Section 3.6: lines of 0.50-1.00 mm, bars of 0.50 and 1.00 mm left out (15 photographs)")
B = table("thin_bars")
for c in B.columns[2:]:
    print(f"{c:24s} {B[c].mean():+.3f} mm")
print("joined profiles better than without in", (B.templates_joined < B.templates_without).sum(), "of", len(B), "photographs")

heading("Section 3.7: crack in a wall, crack scale 0.40 mm, ten photographs per film")
W = table("wall_crack")
for film, d in W.groupby("film"):
    q = d[d.row == 0]
    for m in ("proposed", "threshold", "fixed60"):
        if q[m].notna().all():
            print(
                f"{film:24s} {m:10s} {q[m].mean():.3f} +- {q[m].std():.3f} mm, {((q[m] - 0.40).abs() <= 0.05 + 1e-9).sum()} of 10 within 0.05 mm"
            )
    print(" " * 24, "mean of the five rows:", d.groupby("row").proposed.mean().round(2).tolist())

heading("Section 3.7: crack in concrete, four points, ten photographs (mm)")
summary(table("concrete_crack"))

heading("Inclined lines, 15 photographs: mean absolute error (mm)")
print(table("inclination").groupby("theta")[["not_corrected", "corrected"]].mean().round(4).T.to_string())
