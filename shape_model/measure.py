"""Width of a crack, or of the printed gauge lines, in one photograph of the transparent label. The shape model is trained on the
barcode of the photograph itself, so nothing is carried over from another photograph. About one minute per photograph.

crack: --between gives two points (x1,y1,x2,y2 in pixels), one on either side of the crack. The width is read where the line between
them crosses the crack, perpendicular to the crack:

  python measure.py ../images/concrete_crack/1786287857.webp --between 966,2614,976,2746

printed gauge, for a test of the method (width of the 14 lines, error of the single rows, coverage of the range):

  python measure.py ../images/fabric/VisionCrack_1793252955426.JPG

The lower part of the profiles is left out of the comparison on a textured surface. For a crack this is decided from the brightness
beside it, as in the paper (standard deviation of the normalised brightness above 0.025); --smooth and --textured set it by hand.
A gauge photograph is taken as textured unless --smooth is given (A4 paper in the paper)."""

import argparse

import numpy as np

from concrete_crack import column, perpendicular
from features import extract
from lib import *
from model import *


def across(gf, x1, y1, x2, y2, p):
    """Five neighbouring profiles across the crack between two points, perpendicular to the crack, the inclination of the crack to
    the pixel grid (degrees), and the texture beside it."""
    if abs(x2 - x1) > abs(y2 - y1):  # the crack runs down the photograph: rows and columns are swapped
        return across(gf.T.copy(), y1, x1, y2, x2, p)
    if y1 > y2:
        x1, y1, x2, y2 = x2, y2, x1, y1
    x_at = lambda y: int(round(x1 + (x2 - x1) * (y - y1) / (y2 - y1)))
    ya, yb = int(y1), int(y2)
    x = x_at(column(gf, x_at((ya + yb) / 2), ya, yb, p)[1])
    Z, angle = perpendicular(gf, x, ya, yb, p)
    near = [column(gf, x + d, ya, yb, p)[1:] for d in range(-20, 21)]
    half, texture = np.median([h for _, h in near[18:23]]), []
    for d, (y, _) in zip(range(-20, 21), near):
        v = gf[int(y - (half + 2.0) * p) : int(y + (half + 2.0) * p) + 1, x + d]
        v = v[np.abs(np.arange(len(v)) - (half + 2.0) * p) > (half + 0.8) * p]
        texture.append(np.std(v / np.median(v)))
    return Z, angle, float(np.mean(texture))


def report_crack(D, gf, points, clip):
    Z, angle, texture = across(gf, *points, D["p"])
    if clip is None:
        clip = NO_CLIP if texture < 0.025 else KAPPA
    w, lo, hi = [[float(q) for q in v] for v in shape_bank(D["rows"], WIDTHS_THIN, clip, joined=True).measure(Z)]
    print(f"texture beside the crack {texture:.3f} ({'smooth' if clip == NO_CLIP else 'textured'} surface)")
    print(f"crack inclined by {abs(angle):.0f} degrees to the pixel grid")
    print(f"width {w[2]:.3f} mm, 90 % range {lo[2]:.3f} to {hi[2]:.3f} mm")
    print(f"five neighbouring profiles: {w}")


def report_gauge(D, clip):
    w, lo, hi = shape_bank(D["rows"], clip=clip or KAPPA).measure(D["Z"])
    e, inside = np.abs(w - D["tr"]), (D["tr"] >= lo - 0.003) & (D["tr"] <= hi + 0.003)
    print("printed (mm)   mean width (mm)   error of single rows (mm)")
    for t in TRUTH:
        k = D["tr"] == t
        print(f"{t:8.2f} {w[k].mean():16.3f} {e[k].mean():19.3f}")
    print(f"all lines: mean absolute error of single rows {e.mean():.4f} mm")
    print(f"the 90 % range holds the printed width in {100 * inside.mean():.0f} % of the rows")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("image")
    a.add_argument("--between", help="x1,y1,x2,y2: two points in pixels, one on either side of the crack")
    a.add_argument("--textured", action="store_true", help="clip the profiles at 0.7")
    a.add_argument("--smooth", action="store_true", help="compare the whole profiles")
    a = a.parse_args()
    img, gf = read(a.image)
    D = extract(img, gf, gauge=not a.between)
    print(f"{D['p']:.2f} px/mm, {len(D['rows'])} pixel rows of the barcode")
    clip = NO_CLIP if a.smooth else KAPPA if a.textured else None
    if a.between:
        report_crack(D, gf, [float(v) for v in a.between.split(",")], clip)
    else:
        report_gauge(D, clip)
