"""Step 1 and 2: detector cross, beam centre, alignment, beam template, background, and the spot finders.

Three finders look at a frame in different ways, and the first one that leads to an accepted orientation wins:
  template   normalised cross-correlation with the shape of a real spot (the direct beam to start with), as in version 1
  counts     matched filter with the noise of sparse electron counts
  cnn        a small network trained on random crystals (never on the crystal being solved)"""
import os
import numpy as np
from scipy import ndimage as ndi
from . import frames
from .detector import find_bad_pixels

HALF = 5  # template of 11 x 11 px


def cross_mask(shape, width=4):
    """The gap between the four chips of a quad detector."""
    m = np.zeros(shape, bool)
    y, x = shape[0] // 2, shape[1] // 2
    m[y - width // 2:y + width - width // 2] = True
    m[:, x - width // 2:x + width - width // 2] = True
    return m


def align(im, centre, reference):
    """Shift the frame so that its beam lands on the reference position."""
    dx, dy = np.asarray(reference) - np.asarray(centre)
    return ndi.shift(im, (dy, dx), order=1, mode="constant", cval=0.0)


def subtract_background(im, reference=None, mask=None):
    bg, _ = frames.background(im)
    out = im - bg
    if mask is not None:
        out = np.where(mask, 0, out)
    return out


def ncc(im, t):
    """Normalised cross-correlation of every place in the image with the template, -1 to 1."""
    n = t.size
    t = (t - t.mean()) / (t.std() * n + 1e-12)
    im = im - im.mean()
    U, S, V = np.linalg.svd(t)
    num = 0
    for i in range(3):  # the template is close to round, so a few separable terms carry it
        if S[i] > .03 * S[0]:
            num = num + ndi.correlate1d(ndi.correlate1d(im, U[:, i] * S[i], axis=0, mode="nearest"), V[i], axis=1, mode="nearest")
    m = ndi.uniform_filter(im, t.shape[0], mode="nearest")
    v = ndi.uniform_filter(im * im, t.shape[0], mode="nearest") - m * m
    return num / np.sqrt(np.maximum(v, 1e-6))


class Frame:
    """One frame, prepared once; every finder and the sorting use the same arrays."""

    def __init__(self, im, mask=None, centre=None):
        self.im = frames.patch(im, mask)
        self.centre = frames.find_center(self.im) if centre is None else np.asarray(centre, float)
        self.mask = mask
        self.bg, self.sd = frames.background(self.im)
        self._f = None

    def filtered(self, sigma=1.2):
        """Matched filter in units of its own local scatter, whatever the gain and however sparse the counts."""
        if self._f is None:
            z = np.clip((self.im - self.bg) / self.sd, -5, None).astype(np.float32)
            cand = z > 12
            if cand.any():
                y, x = np.nonzero(cand)
                P = np.pad(z, 1)[y[:, None] + [0, 0, 0, 1, 1, 2, 2, 2], x[:, None] + [0, 1, 2, 0, 2, 0, 1, 2]].max(1)
                hot = P < 0.15 * z[y, x]
                z[y[hot], x[hot]] = 0
                self.hot = (y[hot], x[hot])
            f = ndi.gaussian_filter(z, sigma, truncate=3.5) * np.float32(2 * np.sqrt(np.pi) * sigma)
            n, m = (d // 2 * 2 for d in f.shape)
            s = f[:n:2, :m:2]  # the local mean and scatter are smooth: every second pixel is enough
            c, v = np.zeros_like(s), np.ones_like(s)
            for _ in range(3):
                w = ((s - c)**2 < 9 * v).astype(np.float32)
                ws = w * s
                t = ndi.uniform_filter(w, 23) + 1e-3
                a = ndi.uniform_filter(ws, 23) / t
                v = np.maximum((ndi.uniform_filter(ws * s, 23) / t - 2 * a * ndi.uniform_filter(ws, 23) / t + a * a) * 1.03, 0.25)
                c = a
            up = lambda a: np.pad(np.repeat(np.repeat(a, 2, 0), 2, 1), ((0, f.shape[0] - n), (0, f.shape[1] - m)), mode="edge")
            self._f = (f - up(c)) / np.sqrt(up(np.maximum(v, 1.0)))
        return self._f

    def spots(self, score, level, snr, rmin=10, most=250):
        """Local maxima of `score` above `level`, with sub-pixel positions. Returns x, y, matched-filter SNR."""
        pk = (score > level)
        pk[:6] = pk[-6:] = False
        pk[:, :6] = pk[:, -6:] = False
        y, x = np.nonzero(pk)
        if not len(y):
            return np.zeros((0, 3))
        near = score[y[:, None] + _N[0], x[:, None] + _N[1]]
        top = score[y, x] >= near.max(1)
        y, x = y[top], x[top]
        f = self.filtered()[y, x]
        ok = (np.hypot(x - self.centre[0], y - self.centre[1]) > rmin) & (f > snr)
        if self.mask is not None:
            ok &= ~self.mask[y, x]
        y, x, f = y[ok], x[ok], f[ok]
        o = np.argsort(-f)[:most]
        y, x, f = y[o], x[o], f[o]
        cx, cy = centroid(self.im - self.bg, x, y)
        ok = np.hypot(cx - x, cy - y) < 2.5
        return np.column_stack([cx, cy, f])[ok]

    def counts(self, snr=5.5):
        return self.spots(self.filtered(), snr, snr)

    def template(self, t, level=.75, snr=3.5):
        return self.spots(ncc(self.im, t), level, snr)

    def cnn(self, net, level=.5, snr=2.5):
        return self.spots(net(self), level, snr)


_dy, _dx = np.mgrid[-3:4, -3:4]
_N = (_dy.ravel(), _dx.ravel())


def centroid(d, x, y, sigma=1.2):
    """Gaussian-weighted centroid (the factor 1.6 undoes the window's shrinkage)."""
    cx, cy = x.astype(float), y.astype(float)
    if not len(x):
        return cx, cy
    for _ in range(4):
        ix, iy = np.clip(np.rint(cx).astype(int), 3, d.shape[1] - 4), np.clip(np.rint(cy).astype(int), 3, d.shape[0] - 4)
        P = np.clip(d[iy[:, None, None] + _dy, ix[:, None, None] + _dx], 0, None)
        ox, oy = _dx + (ix - cx)[:, None, None], _dy + (iy - cy)[:, None, None]
        W = P * np.exp(-(ox**2 + oy**2) / (2 * (1.3 * sigma)**2))
        t = W.sum((1, 2)) + 1e-9
        cx = cx + np.clip(1.6 * (W * ox).sum((1, 2)) / t, -1, 1)
        cy = cy + np.clip(1.6 * (W * oy).sum((1, 2)) / t, -1, 1)
    return cx, cy


def cut(im, xy, half=HALF):
    """Sub-pixel centred patches around the given places."""
    g = np.arange(-half, half + 1)
    X = xy[:, 0, None, None] + g[None, None, :]
    Y = xy[:, 1, None, None] + g[None, :, None]
    X, Y = np.broadcast_arrays(X, Y)
    return ndi.map_coordinates(im, [Y.ravel(), X.ravel()], order=1, mode="nearest").reshape(len(xy), 2 * half + 1, 2 * half + 1)


class Preprocessor:
    """Learns from the data set: bad pixels, detector cross, summed pattern and the template."""

    def __init__(self, threshold_abs=.75, snr=5.5, sample=160):
        self.threshold, self.snr, self.sample = threshold_abs, snr, sample

    def fit(self, frames_, log=print):
        ims = frames_.sample(self.sample) if hasattr(frames_, "sample") else [im for _, im in frames_]
        shape = max({i.shape for i in ims}, key=lambda s: sum(i.shape == s for i in ims))
        ims = [i for i in ims if i.shape == shape]
        self.shape = shape
        self.mask, self.cross = find_bad_pixels(ims[::max(1, len(ims) // 60)][:60])
        if len(ims) < 12 and self.mask.mean() > .02:  # too few frames to tell a bad pixel from a pattern
            self.mask = cross_mask(shape) if self.cross else np.zeros(shape, bool)
        self.reference = np.array(shape[::-1]) / 2.0
        c, total, spots = [], np.zeros(shape), []
        for im in ims:
            f = Frame(im, self.mask)
            c.append(f.centre)
            total += align(f.im, f.centre, self.reference)
            p = f.counts(8.0)
            if len(p) >= 8:
                q = cut(f.im - f.bg, p[:25, :2])
                spots.append(q / np.maximum(q.sum((1, 2), keepdims=True), 1e-6))
        self.centers, self.summed = np.array(c), total
        bg, _ = frames.background(total)
        self.beam = cut(total, self.reference[None])[0]
        self.beam = self.beam - min(self.beam.min(), float(bg.min()))
        self.template = self.beam / self.beam.max()
        self.from_spots = False
        if sum(map(len, spots)) >= 100:  # reflections themselves show the shape better than a saturated beam does
            t = np.median(np.concatenate(spots), 0)
            t = np.clip((t + t[::-1, ::-1]) / 2, 0, None)
            self.template, self.from_spots = t / t.max(), True
        sp = np.std(self.centers, 0)
        log(f"{len(c)} frames sampled; beam position spread [{sp[0]:.1f} {sp[1]:.1f}] px, {int(self.mask.sum())} px masked"
            f"{', ' + str(self.cross) + ' lines of the detector cross' if self.cross else ''}; template 11 x 11 from the {'spots' if self.from_spots else 'summed beam'}")
        return self

    def __call__(self, im):
        """As in version 1: cleaned image, beam centre and the spots (x, y, snr)."""
        f = Frame(im, self.mask)
        p = f.template(self.template, self.threshold)
        if len(p) < 8:
            q = f.counts(self.snr)
            p = q if len(q) > len(p) else p
        return f.im, f.centre, p
