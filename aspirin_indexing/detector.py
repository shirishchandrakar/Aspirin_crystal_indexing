"""Everything about the detector and lenses that is common to all frames.

Distortion is dangerous here: a 0.3 % ellipticity, or a few pixels missing between the chips of a
quad detector, displaces spots as much as exchanging a and c does. All terms are therefore fitted to
the whole data set, with a = c, so the fit cannot prefer either setting."""
import numpy as np
from scipy import ndimage as ndi
from .indexing import refine

NAMES = ("gap_x", "gap_y", "ellipse_1", "ellipse_2", "barrel", "spiral")


class Detector:
    """Maps raw pixels to ideal pixels (x to the right, y down) and back."""

    def __init__(self, shape, p=None, mask=None, stretch=None):
        self.shape = tuple(shape)
        self.c = (np.array(self.shape[::-1]) - 0.0) / 2
        self.R = min(self.shape) / 2
        self.p = np.zeros(6) if p is None else np.asarray(p, float)
        self.mask = mask
        self.stretch = stretch  # 3 x 6: xx, yy, xy as a quadratic in the beam position

    def matrix(self, beam):
        """Stretch of the pattern when the direct beam lands at this place on the detector."""
        if self.stretch is None:
            return np.eye(2)
        a, b, c = self.stretch @ beam_terms(np.clip(beam, self.c - 75, self.c + 75), self.c)
        return np.array([[1 + a, c], [c, 1 + b]])

    def basis(self, v):
        """Displacement in px per unit parameter; v is relative to the detector centre, gap closed."""
        x, y = v.T
        u, w = x / self.R, y / self.R
        r2, z = u**2 + w**2, np.zeros(len(x))
        ax = np.column_stack([np.sign(x) / 2, z, x, y, r2 * x, -r2 * y])
        ay = np.column_stack([z, np.sign(y) / 2, -y, x, r2 * y, r2 * x])
        return ax, ay

    def ideal(self, xy, beam=None):
        X = self._ideal(xy)
        return X if beam is None else (X - beam) @ np.linalg.inv(self.matrix(beam)).T + beam

    def raw(self, xy, beam=None):
        X = np.atleast_2d(xy)
        return self._raw(X if beam is None else (X - beam) @ self.matrix(beam).T + beam)

    def _ideal(self, xy):
        v = np.atleast_2d(xy) - self.c
        v = v + np.sign(v) * self.p[:2] / 2
        ax, ay = self.basis(v)
        return v + np.column_stack([ax[:, 2:] @ self.p[2:], ay[:, 2:] @ self.p[2:]]) + self.c

    def _raw(self, xy):
        t = np.atleast_2d(xy) - self.c
        v = t.copy()
        for _ in range(6):
            ax, ay = self.basis(v)
            v = t - np.column_stack([ax[:, 2:] @ self.p[2:], ay[:, 2:] @ self.p[2:]])
        g = self.p[:2] / 2
        return np.where(np.abs(v) > g, v - np.sign(v) * g, 0) + self.c

    def spread(self):
        if self.stretch is None:
            return 0.0
        g = [self.matrix(self.c + np.array([x, y])) for x in (-50, 0, 50) for y in (-50, 0, 50)]
        return 100 * float(np.ptp([np.trace(a) / 2 for a in g]))

    def describe(self):
        d = dict(zip(NAMES, map(float, self.p)))
        return dict(gap_x_px=d["gap_x"], gap_y_px=d["gap_y"], ellipticity_percent=200 * float(np.hypot(*self.p[2:4])),
                    stretch_spread_percent=self.spread(), barrel_percent_at_edge=100 * d["barrel"], spiral_percent_at_edge=100 * d["spiral"])


def beam_terms(beam, middle):
    x, y = (np.asarray(beam, float) - middle).T / 50
    return np.array([np.ones_like(x), x, y, x * x, x * y, y * y])


def fit_stretch(sols, B, geo, det, ridge=0.5):
    """How the pattern stretches as the beam wanders over the detector. Every crystal gives one measured
    stretch; a smooth quadratic through all of them is kept. Uses the a = c cell."""
    rows = []
    for s in sols:
        if len(s["h"]) < 15:
            continue
        X = det._ideal(s["raw"])
        t = (s["h"] @ (s["R"] @ B).T)[:, :2] / geo.scale
        A = np.column_stack([np.ones(len(t)), t])
        w = s["w"].copy()
        for _ in range(10):
            b = np.linalg.lstsq(A * w[:, None], X * w[:, None], rcond=None)[0]
            d = X - A @ b
            w = s["w"] / np.sqrt(1 + (d**2).sum(1))
        try:
            cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None])) * (d**2).mean()
        except np.linalg.LinAlgError:
            continue
        U, sv, _ = np.linalg.svd(b[1:].T)
        S = U @ np.diag(sv) @ U.T - np.eye(2)
        rows.append([*s["beam"], S[0, 0], S[1, 1], S[0, 1], np.sqrt(cov[1, 1] + cov[2, 2])])
    if len(rows) < 12:
        return det, 0.0
    r = np.array(rows)
    A = beam_terms(r[:, :2], det.c).T
    out = []
    for j in (2, 3, 4):
        w0 = 1 / np.hypot(r[:, 5], 0.004) * 0.004
        w = w0
        P = np.diag([0] + [ridge] * 5)
        for _ in range(15):
            b = np.linalg.lstsq(np.vstack([A * w[:, None], P]), np.append(r[:, j] * w, np.zeros(6)), rcond=None)[0]
            e = r[:, j] - A @ b
            w = w0 / np.sqrt(1 + (e / (3 * np.median(np.abs(e)) + 1e-6))**2)
        out.append(b)
    new = Detector(det.shape, det.p, det.mask, np.array(out))
    moved = max(np.abs(new.matrix(x) - det.matrix(x)).max() for x in r[:, :2])
    return new, float(moved)


def find_bad_pixels(images):
    """Persistent hot or dead pixels and an over-counting cross between chips, from the median frame."""
    S = np.stack(images)
    m = np.mean(np.sort(S, 0)[len(S) // 4:-max(1, len(S) // 4)], 0)  # middle half of the frames, averaged
    loc = ndi.median_filter(m, 7)
    sd = 1.4826 * ndi.median_filter(np.abs(m - loc), 15) + 0.05 * loc + 0.3
    n, k = m.shape
    far = np.hypot(*(np.mgrid[:n, :k] - np.array([n, k])[:, None, None] / 2)) > 0.08 * min(n, k)
    mask = far & (m > loc + 12 * sd) & (m > 1.5 * loc)
    mask |= (S.max(0) <= 0) & (ndi.median_filter(S.mean(0), 7) > 0.5)
    cross = 0
    avg = np.mean(np.stack([np.minimum(i, np.percentile(i, 99.5)) for i in images]), 0)
    for axis in (0, 1):  # whole rows or columns at the chip border that count more than their neighbours
        a = avg if axis == 0 else avg.T
        mid = a.shape[0] // 2
        ref = np.median(np.concatenate([a[mid - 8:mid - 4], a[mid + 4:mid + 8]]), 0)
        for i in range(mid - 3, mid + 3):
            ratio = np.median((a[i] + 0.1) / (ref + 0.1))
            if ratio > 1.25 or ratio < 0.7:
                (mask if axis == 0 else mask.T)[i] = True
                cross += 1
    return mask, cross


def fit(sols, B, geo, det, rounds=6, gap=True):
    """Least squares for the shared terms with rotation, centre and scale of every frame projected out."""
    for s in sols:
        s["raw"] = det.raw(s["xy"], s["beam"])
    p = det.p.copy()
    use = np.ones(6, bool)
    use[:2] = gap
    for _ in range(rounds):
        det = Detector(det.shape, p, det.mask, det.stretch)
        N, y = np.diag([1e-2, 1e-2, 1, 1, 1, 1.0]) * 1e-3, np.zeros(6)
        for s in sols:
            s["xy"] = det.ideal(s["raw"], s["beam"])
            s["R"], s["c"], s["k"] = refine(s["R"], s["c"], s["k"], s["xy"], s["w"], B, geo, h=s["h"], cycles=2, hold_tilt=True)
            px = geo.scale * s["k"]
            d = (s["h"] @ (s["R"] @ B).T - geo.to_q(s["xy"], s["c"], s["k"]))[:, :2] / px
            v = s["raw"] - det.c
            ax, ay = det.basis(v + np.sign(v) * p[:2] / 2)
            r = s["xy"] - s["c"]
            o, e = np.zeros(len(r)), np.ones(len(r))
            F = np.concatenate([np.column_stack([-r[:, 1], r[:, 0], e, o]), np.column_stack([r[:, 0], r[:, 1], o, e])])
            w = s["w"] / (1 + (np.hypot(*d.T) / 1.0)**2)
            w = np.sqrt(np.concatenate([w, w]))[:, None]
            Q, _ = np.linalg.qr(F * w)
            A = np.concatenate([ax, ay]) * w
            t = np.concatenate([d[:, 0], d[:, 1]]) * w[:, 0]
            A, t = A - Q @ (Q.T @ A), t - Q @ (Q.T @ t)
            N += A.T @ A; y += A.T @ t
        step = np.zeros(6)
        step[use] = np.linalg.solve(N[np.ix_(use, use)], y[use])
        p = p + step
        if np.abs(step * [1, 1, 200, 200, 200, 200]).max() < 0.01:
            break
    det = Detector(det.shape, p, det.mask, det.stretch)
    for s in sols:
        s["xy"] = det.ideal(s["raw"], s["beam"])
        s["R"], s["c"], s["k"] = refine(s["R"], s["c"], s["k"], s["xy"], s["w"], B, geo, h=s["h"], cycles=4, hold_tilt=True)
    return det
