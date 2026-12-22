"""Pixel-row profiles of the transparent measurement sheet.

The barcode and the printed gauge are located from the red frame of the label. Every pixel row of the barcode gives
18 profiles of known thickness; a pixel row of a gauge line or of a crack gives one profile of unknown width.
A profile is the darkness across the line divided by the darkness of its plateau, sampled at 75 positions X.
The file also holds the methods without a learned shape: width at a threshold, calibrated on the bars or not.
"""

import os

import cv2
import numpy as np

from paths import IMAGES

# ------------------------------------------------------------------ printed layout (mm)
# 18 bars: left edge measured from the left side of the red frame, and width; the gap between two bars is 0.86 mm
LAY = [
    (3.69, 2.5), (7.05, 2.0), (9.91, 1.5), (12.27, 0.5), (13.63, 1.5), (15.99, 2.0), (18.85, 1.0), (20.71, 2.5), (24.07, 1.5),
    (26.43, 2.0), (29.29, 0.5), (30.65, 1.5), (33.01, 1.5), (35.37, 2.5), (38.73, 2.0), (41.59, 0.5), (42.95, 1.0), (44.81, 1.5),
]  # fmt: skip
NOM = np.array([w for _, w in LAY])  # thickness of the bars
CEN = np.array([x + w / 2 for x, w in LAY])  # centre of the bars
LEFT, RIGHT = CEN - NOM / 2, CEN + NOM / 2
FD = 0.43  # half of the gap: positions farther outside the edges of a line are set to zero
X = np.arange(-1.85, 1.8501, 0.05)  # sampled positions across a line
# 14 gauge lines: width, and centre measured from the left side of the red frame (pitch 5 mm)
TRUTH = np.array([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.5, 2.0, 2.5])
GCEN = -7.5 + 5.0 * np.arange(14)


def read(path):
    """Colour image and grey image (float) of a photograph."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    if path.lower().endswith(".webp"):  # grey values as OpenCV gives them for the original PNG files
        b, g, r = [img[:, :, i].astype(np.int64) for i in range(3)]
        return img, ((9797 * r + 19234 * g + 3737 * b) >> 15).astype(np.float32)
    return img, cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)


def load(folder, tag):
    """Colour image and grey image of images/<folder>/<tag>.*"""
    for ext in (".JPG", ".webp", ".png"):
        path = os.path.join(IMAGES, folder, tag + ext)
        if os.path.exists(path):
            return read(path)
    raise FileNotFoundError(os.path.join(IMAGES, folder, tag))


# ------------------------------------------------------------------ regions of the label
def frame(img):
    """Bounding box (x, y, w, h) of the red frame, which is 50 mm wide."""
    b, g, r = [img[:, :, i].astype(int) for i in range(3)]
    red = ((r - np.maximum(g, b) > 28) & (r > 90)).astype(np.uint8)
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(red, 8)
    cand = [i for i in range(1, n) if 1.4 < st[i, 2] / max(st[i, 3], 1) < 2.0 and st[i, 2] > 400]
    if not cand:
        raise RuntimeError("the red frame of the label was not found")
    i = max(cand, key=lambda i: st[i, 2] * st[i, 3])
    return st[i, :4]


def rois(img, gauge=True):
    """Region of the barcode (BC) and, with gauge=True, of the printed gauge above the label (CR); s = px/mm of the frame."""
    x, y, w, h = frame(img)
    s = w / 50.0
    bc = [int(x + 2.6 * s), int(y + (5.88 + 0.1 * 18.14) * s), int(44.8 * s), int(0.8 * 18.14 * s)]
    out = dict(BC=bc, s=s, frame=[int(x), int(y), int(w), int(h)])
    if gauge:
        out["CR"] = [int(x - 7.75 * s - 30), int(y + (-31 + 0.2 * 18) * s), int(66.5 * s + 60), int(0.6 * 18 * s)]
    return out


# ------------------------------------------------------------------ edges and level crossings
def bar_edges_median(gray, ys, x0, x1, minrun=3):
    """First and last pixel of the dark runs in the median profile over the rows ys, between x0 and x1."""
    prof = np.median(gray[np.asarray(ys), x0:x1], axis=0)
    thr = (np.percentile(prof, 3) + np.percentile(prof, 97)) / 2
    e = np.diff(np.concatenate([[0], (prof < thr).astype(int), [0]]))
    s, t = np.where(e == 1)[0], np.where(e == -1)[0] - 1
    k = (t - s + 1) >= minrun
    return (s[k] + x0).astype(float), (t[k] + x0).astype(float)


def cross(p, level, i, left, R=8):
    """Sub-pixel x where the brightness row p crosses `level` nearest to index i.
    left=True: from bright to dark going right (left edge of a bar)."""
    best, bd = np.nan, 1e9
    for k in range(max(1, i - R), min(len(p) - 2, i + R) + 1):
        if left and p[k - 1] >= level > p[k]:
            x = k - 1 + (p[k - 1] - level) / (p[k - 1] - p[k])
        elif not left and p[k] < level <= p[k + 1]:
            x = k + (level - p[k]) / (p[k + 1] - p[k])
        else:
            continue
        if abs(x - i) < bd:
            bd, best = abs(x - i), x
    return best


def cross_edge(p, level, i, left, R=8):
    """Crossing of `level` on the edge ramp nearest to i, used where the row does not reach the level (dim gap between two
    bars): the steepest step within R pixels is followed in both directions and the level is interpolated on that ramp."""
    n = len(p)
    lo, hi = max(1, i - R), min(n - 2, i + R)
    d = np.diff(p[lo - 1 : hi + 2].astype(float))
    j = lo - 1 + (int(np.argmin(d)) if left else int(np.argmax(d)))
    sg = -1.0 if left else 1.0
    a, b = j, j + 1
    while a > 0 and sg * (p[a] - p[a - 1]) > 0 and j - a < R:
        a -= 1
    while b < n - 1 and sg * (p[b + 1] - p[b]) > 0 and b - j - 1 < R:
        b += 1
    q = p[a : b + 1].astype(float)
    if left:
        q = q[::-1]
    if level <= q[0]:
        x = 0.0
    elif level >= q[-1]:
        x = float(len(q) - 1)
    else:
        k = int(np.searchsorted(q, level)) - 1
        x = k + (level - q[k]) / (q[k + 1] - q[k])
    return (b - x) if left else (a + x)


def cross_pair(c, i, level):
    """Left and right sub-pixel crossings of the darkness profile c at `level`, searching outward from index i."""
    n = len(c)
    i = int(np.clip(i, 1, n - 2))
    if c[i] < level:  # start from the darkest pixel next to i
        j = max(0, i - 2) + int(np.argmax(c[max(0, i - 2) : i + 3]))
        if c[j] < level:
            return float(i) - 0.5, float(i) + 0.5
        i = j
    left = right = i
    while left > 0 and c[left - 1] >= level:
        left -= 1
    while right < n - 1 and c[right + 1] >= level:
        right += 1
    xl = left - (c[left] - level) / max(c[left] - c[left - 1], 1e-9) if left > 0 else 0.0
    xr = right + (c[right] - level) / max(c[right] - c[right + 1], 1e-9) if right < n - 1 else float(n - 1)
    return xl, xr


# ------------------------------------------------------------------ pixel rows of the barcode
def bar_rows(gf, box, ys, ys_med=None):
    """Darkness of every pixel row in ys that shows the 18 bars, with the straight line x = a + b * (mm) fitted to their centres.
    Returns the list of rows (None if 18 bars are not found) and the edges of the dark runs in the median profile."""
    fx, _, fw, _ = box
    if ys_med is None:
        ys_med = ys[len(ys) // 4 : 3 * len(ys) // 4]
    sm, em = bar_edges_median(gf, ys_med, int(fx + 0.03 * fw), int(fx + 0.97 * fw), minrun=max(3, int(0.3 * fw / 50.0)))
    if len(sm) != 18:
        return None, (sm, em)
    rows = []
    for y in ys:
        p = gf[y]
        v = p[int(sm[0]) - 30 : int(em[-1]) + 30]
        half = (np.percentile(v, 3) + np.percentile(v, 97)) / 2
        for rule in (cross, cross_edge):
            x_l = np.array([rule(p, half, int(i), True) for i in sm])
            x_r = np.array([rule(p, half, int(i), False) for i in em])
            bad = not (np.all(np.isfinite(x_l)) and np.all(np.isfinite(x_r))) or np.any(x_l[1:] - x_r[:-1] < 3)
            if not bad:
                break
        if bad:
            continue
        b, a = np.polyfit(CEN, (x_l + x_r) / 2, 1)
        x0, x1 = int(a + b * (LEFT[0] - 2.4)), int(a + b * (RIGHT[-1] + 2.4))
        bl = np.median(p[int(a + b * (LEFT[0] - 2.3)) : int(a + b * (LEFT[0] - 1.7))])  # clear film left and right of the barcode
        br = np.median(p[int(a + b * (RIGHT[-1] + 1.7)) : int(a + b * (RIGHT[-1] + 2.3))])
        base = np.interp(np.arange(x0, x1), [a + b * (LEFT[0] - 2.0), a + b * (RIGHT[-1] + 2.0)], [bl, br])
        rows.append(dict(y=y, c=(1 - p[x0:x1] / base).astype(np.float32), pxmm=b, a_rel=a - x0, a=a))
    return rows, (sm, em)


def barprof(rows, hold=0.0):
    """Profiles of the bars in the given rows and their thicknesses; bars thinner than `hold` are left out."""
    P, Wd = [], []
    for r in rows:
        c, a, b = r["c"].astype(float), r["a_rel"], r["pxmm"]
        for k in range(18):
            if NOM[k] < hold:
                continue
            m = min(0.4, NOM[k] / 2 - 0.1)  # the plateau is taken over the flat interior of the bar
            plateau = np.median(c[int(a + b * (LEFT[k] + m)) : int(a + b * (RIGHT[k] - m)) + 1])
            z = np.interp(a + b * (CEN[k] + X), np.arange(len(c)), c) / plateau
            z[(X < -NOM[k] / 2 - FD) | (X > NOM[k] / 2 + FD)] = 0.0
            P.append(z)
            Wd.append(NOM[k])
    return np.array(P), np.array(Wd)


# ------------------------------------------------------------------ one pixel row of the target (gauge line or crack)
def seg_darkness(seg, p):
    """Darkness of a brightness segment against the straight line between its two ends (0.3 mm each)."""
    n, e = len(seg), max(3, int(0.3 * p))
    return (1 - seg / np.interp(np.arange(n), [e / 2, n - e / 2], [np.median(seg[:e]), np.median(seg[-e:])])).astype(float)


def target_profile(c, i, p):
    """Profile of the dark line at index i of the darkness segment c (p = px/mm)."""
    pk = np.percentile(c[max(0, i - 2) : i + 3], 70)
    a, b = cross_pair(c, i, pk / 2)
    inner = c[int(a) + 2 : int(b) - 1]
    plateau = np.median(inner) if len(inner) >= 3 else pk
    half, m = (b - a) / 2, (a + b) / 2
    xi = np.arange(len(c))
    beside = (np.abs(xi - m) > half + 0.7 * p) & (np.abs(xi - m) < half + 1.6 * p)
    bg = np.median(c[beside]) if beside.sum() > 4 else 0.0
    xl, xr = cross_pair(c, i, bg + 0.5 * (plateau - bg))
    z = (np.interp(m + X * p, xi, c) - bg) / (plateau - bg)
    z[(X < (xl - m) / p - FD) | (X > (xr - m) / p + FD)] = 0.0
    return np.nan_to_num(z)


# ------------------------------------------------------------------ widths without a learned shape
THRESHOLDS = np.round(np.arange(0.30, 0.901, 0.05), 2)


def width_at(Z, t):
    """Width (mm) of each profile at the threshold t, searching outward from the centre; NaN when the level is not crossed."""
    out, mid = np.full(len(Z), np.nan), len(X) // 2
    for i, z in enumerate(Z):
        if z[mid] < t:
            continue
        a = b = mid
        while a > 0 and z[a - 1] >= t:
            a -= 1
        while b < len(z) - 1 and z[b + 1] >= t:
            b += 1
        if a == 0 or b == len(z) - 1:
            continue
        xl = X[a] - (z[a] - t) / max(z[a] - z[a - 1], 1e-9) * 0.05
        xr = X[b] + (z[b] - t) / max(z[b] - z[b + 1], 1e-9) * 0.05
        out[i] = xr - xl
    return out


def fitlin(w, y):
    m = np.isfinite(w)
    return np.polyfit(w[m], y[m], 1)


def fill(e):
    """Rows without a width get the median of the other rows."""
    return np.where(np.isfinite(e), e, np.nanmedian(e))


def fit_fixed(Pb, Wd, t=0.6):
    """Straight line fitted to the widths of the bars at the threshold t: (t, offset, slope)."""
    v, u = fitlin(width_at(Pb, t), Wd)
    return t, u, v


def fit_threshold(Pb, Wd):
    """Threshold with the smallest error on the bars after the straight line: (threshold, offset, slope)."""
    best = None
    for t in THRESHOLDS:
        w = width_at(Pb, t)
        if np.isfinite(w).mean() < 0.9:
            continue
        v, u = fitlin(w, Wd)
        e = np.nanmean(np.abs(u + v * w - Wd))
        if best is None or e < best[0]:
            best = (e, t, u, v)
    return best[1:]


def calibrated(Z, fit):
    """Widths of the profiles Z with the threshold and the straight line of fit_fixed or fit_threshold."""
    t, u, v = fit
    return u + v * width_at(Z, t)


# ------------------------------------------------------------------ lines of the printed gauge
def gauge_lines(gf, R):
    """Function y -> centre x of the 14 gauge lines (a straight line per gauge line). Offset and scale of the 5 mm pitch are
    searched on the median profiles of the upper and the lower half of the region, then each centre is refined at 50 %."""
    fx, s = R["frame"][0], R["s"]
    _, cy, _, ch = R["CR"]

    def centres(y0, y1):
        g = cv2.GaussianBlur(np.median(gf[y0:y1], 0).reshape(1, -1), (5, 1), 0).ravel()
        n = len(g)
        at = np.arange(0, n, 8)
        bright = np.array([np.percentile(g[max(0, i - int(2.5 * s)) : i + int(2.5 * s)], 80) for i in at])
        dark = cv2.blur((1 - g / np.interp(np.arange(n), at, bright)).reshape(1, -1), (7, 1)).ravel()
        best = (-1e9, 0, 1)
        for sc in np.arange(0.94, 1.0401, 0.002):
            for off in range(-60, 61):
                xs = np.round(fx + off + sc * s * GCEN).astype(int)
                if xs[0] < 0 or xs[-1] >= n:
                    continue
                v = dark[xs].sum()
                if v > best[0]:
                    best = (v, off, sc)
        _, off, sc = best
        out = []
        for k in range(14):
            c = fx + off + sc * s * GCEN[k]
            a = int(c - 2.0 * s)
            seg = g[a : int(c + 2.0 * s)]
            h, j0 = int(0.5 * s), int(c) - a
            j = j0 - h + int(np.argmin(seg[j0 - h : j0 + h + 1]))
            lv = 0.5 * (seg[j] + np.percentile(seg, 80))
            l = r = j
            while l > 0 and seg[l - 1] < lv:
                l -= 1
            while r < len(seg) - 1 and seg[r + 1] < lv:
                r += 1
            xl = l - (lv - seg[l]) / max(seg[l - 1] - seg[l], 1e-9) if l > 0 else 0
            xr = r + (lv - seg[r]) / max(seg[r + 1] - seg[r], 1e-9) if r < len(seg) - 1 else len(seg) - 1
            out.append(a + (xl + xr) / 2)
        return np.array(out)

    h2 = ch // 2
    c1, c2 = centres(cy, cy + h2), centres(cy + h2, cy + ch)
    y1, y2 = cy + h2 / 2, cy + h2 + (ch - h2) / 2
    return lambda y: c1 + (c2 - c1) * (y - y1) / (y2 - y1)


def gauge_rows(R):
    """Pixel rows of the gauge that are measured."""
    _, cy, _, ch = R["CR"]
    return [cy + t + 2 for t in range(5 * (ch // 5) - 4)]


def bar_extent(gf, R, a, b):
    """Top and bottom (sub-pixel y) of the bars, from the brightness inside the bars of 2.0 and 2.5 mm."""
    _, by, _, bh = R["BC"]
    inside = [np.arange(int(a + b * (LEFT[k] + 0.5)), int(a + b * (RIGHT[k] - 0.5))) for k in range(18) if NOM[k] >= 2.0]
    v = np.median(gf[:, np.concatenate(inside)], 1)
    yc = by + bh // 2
    dark = np.median(v[yc - 50 : yc + 50])
    clear = np.median(v[int(yc - 0.5 * 18.14 * b - 40) : int(yc - 0.5 * 18.14 * b - 15)])
    lv = (dark + clear) / 2
    t = bo = yc
    while v[t - 1] < lv:
        t -= 1
    while bo + 1 < len(v) - 1 and v[bo + 1] < lv:
        bo += 1
    return t - (lv - v[t]) / (v[t - 1] - v[t]), bo + (lv - v[bo]) / (v[bo + 1] - v[bo])
