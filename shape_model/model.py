"""Shape model of one photograph, its templates, and the width with its 90 % range (settings of Table 1 of the paper).

train()  conditional variational autoencoder, trained on the bar profiles of one photograph
Bank     templates of that photograph: shape codes x thicknesses x 25 lateral shifts, compared with single-row profiles
"""

import os

import numpy as np
import torch

from lib import FD, X, barprof

torch.set_num_threads(int(os.environ.get("VC3_THREADS", 1)))

CODES = 4  # length of the shape code
STEPS = 4000  # training steps of 128 profiles
TEMPLATES = 64  # templates per thickness
KAPPA = 0.7  # clipping level on a textured surface
NO_CLIP = -9.0  # smooth surface: the whole profile is compared
WIDTHS = np.round(np.arange(0.35, 2.7501, 0.005), 4)  # 481 thicknesses of the templates (mm)
WIDTHS_THIN = np.round(np.arange(0.20, 2.7501, 0.005), 4)  # with the joined profiles, for cracks thinner than the bars
SHIFTS = np.arange(-0.15, 0.1501, 0.0125)  # lateral shifts (mm)
TAUS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]  # candidates of tau for the width
TAUS_RANGE = [float(v) for v in np.round(10 ** np.arange(-3, 0.51, 0.125), 5)]  # and for the 90 % range

_X = torch.tensor(X, dtype=torch.float32)
_XF = torch.tensor(np.round(np.arange(-2.0, 2.0001, 0.0125), 4), dtype=torch.float32)
_IDX = torch.tensor(np.round((X[None, :] - SHIFTS[:, None] + 2.0) / 0.0125).astype(int))


def mlp(*n):
    layers = []
    for a, b in zip(n[:-2], n[1:-1]):
        layers += [torch.nn.Linear(a, b), torch.nn.GELU()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(n[-2], n[-1]))


class Decoder(torch.nn.Module):
    """Darkness at position x of a line of thickness w with the shape code l; zero outside the edges + FD."""

    def __init__(self):
        super().__init__()
        self.f = mlp(2 + CODES, 64, 64, 64, 1)

    def at(self, w, x, l):
        """w: (B,), x: (n,), l: (B, CODES) -> (B, n)"""
        B, n = len(w), len(x)
        q = torch.cat([w[:, None, None].expand(B, n, 1), x[None, :, None].expand(B, n, 1), l[:, None, :].expand(B, n, CODES)], -1)
        return self.f(q)[..., 0] * ((x[None] >= -w[:, None] / 2 - FD) & (x[None] <= w[:, None] / 2 + FD)).float()

    def forward(self, w, l):
        return self.at(w, _X, l)


def join(z, T, w):
    """Profile of a line of width w, made from the two edges of a bar profile z of thickness T."""
    d = (T - w) / 2
    left, right = np.where(X <= 0, z, 1.0), np.where(X >= 0, z, 1.0)
    s = np.interp(X - d, X, left, left=0.0, right=1.0) + np.interp(X + d, X, right, left=1.0, right=0.0) - 1.0
    s[(X < -w / 2 - FD) | (X > w / 2 + FD)] = 0.0
    return s


def add_joined(P, Wd, rng=None):
    """Bar profiles followed by one joined profile of each, at a random width between 0.20 mm and the bar thickness."""
    rng = rng or np.random.default_rng(0)
    w = [float(rng.uniform(0.20, max(0.21, t - 0.05))) for t in Wd]
    return np.vstack([P, [join(z, t, v) for z, t, v in zip(P, Wd, w)]]), np.r_[Wd, w]


def train(P, Wd, n_bars=None, templates=TEMPLATES, seed=0):
    """Train on the profiles P of thickness Wd. The shape codes of the templates are the zero code and the codes of
    bar rows drawn from the first n_bars profiles. Returns the decoder and the codes."""
    n_bars = n_bars or len(P)
    P = torch.tensor(np.array(P), dtype=torch.float32)
    W = torch.tensor(np.array(Wd), dtype=torch.float32)
    torch.manual_seed(seed)
    enc, dec = mlp(len(X) + 1, 96, 64, 2 * CODES), Decoder()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        i = torch.randint(0, len(P), (128,))
        h = enc(torch.cat([P[i], W[i][:, None]], 1))
        mu, lv = h[:, :CODES], h[:, CODES:].clamp(-8, 4)
        l = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        rec = torch.nn.functional.smooth_l1_loss(dec(W[i], l), P[i], beta=0.1)
        kl = (-0.5 * (1 + lv - mu**2 - lv.exp())).sum(1).mean()
        opt.zero_grad()
        (rec + 1e-3 * kl).backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        mu = enc(torch.cat([P[:n_bars], W[:n_bars, None]], 1))[:, :CODES]
    drawn = torch.randperm(len(mu), generator=torch.Generator().manual_seed(3))[: templates - 1]
    return dec, torch.cat([torch.zeros(1, CODES), mu[drawn]])


class Bank:
    """Templates of one photograph on the thicknesses `widths`, clipped at `clip`."""

    def __init__(self, dec, codes, widths=WIDTHS, clip=KAPPA):
        self.dec, self.codes, self.w, self.clip = dec, codes, np.asarray(widths), clip
        w = torch.tensor(self.w, dtype=torch.float32)
        with torch.no_grad():
            T = [dec.at(w, _XF, c[None].expand(len(w), CODES))[:, _IDX].reshape(-1, len(X)).clamp(min=clip) for c in codes]
        self.T, self.n2 = T, [(t**2).sum(1)[:, None] for t in T]

    def errors(self, Z):
        """Smallest squared error over the shifts, for every shape code, thickness and profile (codes x widths x profiles)."""
        Z = torch.tensor(np.maximum(np.nan_to_num(np.asarray(Z, np.float32)), self.clip)).T.contiguous()
        z2 = (Z**2).sum(0)[None]
        with torch.no_grad():
            return torch.stack([(n - 2 * (t @ Z) + z2).view(len(self.w), len(SHIFTS), -1).amin(1) for t, n in zip(self.T, self.n2)])

    @staticmethod
    def score(E, tau):
        """Logarithm of the added scores of the templates of each thickness."""
        return torch.logsumexp(-E.double() / (2 * tau), 0)

    def width(self, L):
        """Thickness with the largest score."""
        return self.w[torch.argmax(L, 0).numpy()]

    def range(self, L, q=0.90):
        """Limits of the central share q of the scores."""
        c = torch.cumsum(torch.softmax(L, 0), 0).numpy()
        a = (1 - q) / 2
        return self.w[(c >= a).argmax(0)], self.w[(c >= 1 - a).argmax(0)]

    def calibrate(self, P, Wd):
        """tau of the width (smallest error) and of the range (smallest value that covers 90 %) on bar rows not used in training."""
        E, Wd = self.errors(P), np.asarray(Wd)
        self.tau = min(TAUS, key=lambda t: np.abs(self.width(self.score(E, t)) - Wd).mean())
        for t in TAUS_RANGE:
            lo, hi = self.range(self.score(E, t))
            self.bar_coverage = ((Wd >= lo - 0.003) & (Wd <= hi + 0.003)).mean()
            self.tau_range = t
            if self.bar_coverage >= 0.90:
                break
        return self

    def measure(self, Z, block=600):
        """Width and 90 % range (lower, upper) of every profile in Z."""
        out = []
        for i in range(0, len(Z), block):
            E = self.errors(Z[i : i + block])
            out.append((self.width(self.score(E, self.tau)), *self.range(self.score(E, self.tau_range))))
        return [np.concatenate(v) for v in zip(*out)]


def shape_bank(rows, widths=WIDTHS, clip=KAPPA, joined=False, rng=None):
    """The method of the paper for one photograph: train on the bars of every second barcode row, build the templates,
    and set the two values of tau on the other rows."""
    P, Wd = barprof(rows[::2])
    n = len(P)
    if joined:
        P, Wd = add_joined(P, Wd, rng)
    dec, codes = train(P, Wd, n)
    return Bank(dec, codes, widths, clip).calibrate(*barprof(rows[1::2][::3]))
