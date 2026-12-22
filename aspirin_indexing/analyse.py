"""Everything that is taken from the pixels of a frame, done once. Later steps work on the spots alone."""
import numpy as np
from . import io
from .cnn import Net
from .preprocess import Frame, _N
from .sorting import _AP, _RING, _X, _Y, electron_size, significance

FINDERS = ("cnn", "template", "counts")
_NET = None
_ay, _ax = np.nonzero(_AP)
_ay, _ax, _aw = _ay - 3, _ax - 3, _AP[_AP > 0]


def net():
    global _NET
    if _NET is None:
        _NET = Net()
    return _NET


def _sums(im, y, x):
    n, m = im.shape
    return (im[np.clip(y[..., None] + _ay, 0, n - 1), np.clip(x[..., None] + _ax, 0, m - 1)] * _aw).sum(-1)


def clear_spots(F, p, gain, min_sigma=5.0):
    """Spots near the beam that have significantly more electrons than the background and than the ring around them.
    Stray electrons in empty corners and streaks of the beam fail one of the two."""
    if not len(p):
        return 0
    r = np.hypot(*(p[:, :2] - F.centre).T)
    p = p[(r > 14) & (r < 150 * min(F.im.shape) / 512)]
    if not len(p):
        return 0
    x, y = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
    s, b = _sums(F.im, y, x), F.bg[y, x] * _aw.sum()
    ring = np.percentile(_sums(F.im, y[:, None] + _Y[_RING], x[:, None] + _X[_RING]), 90, axis=1)
    return int(((significance(s, b, gain) >= min_sigma) & (significance(s, np.maximum(b, ring), gain) >= 4)).sum())


def grade(F, p, gain):
    """0: a chance clump of electrons, 1: faint but credible, 2: clear. For every candidate, whichever finder made it.

    Two tests on the raw electrons: the spot against the local background, and against the upper tenth of equal apertures in
    the ring around it (a clump among clumps is no spot). Faint spots are believed only as far out as the frame has clear ones.
    The indexer still gets every candidate: faint reflections hide among the noise and help to find the orientation."""
    if not len(p):
        return np.zeros(0)
    x, y = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
    s, b = _sums(F.im, y, x), F.bg[y, x] * _aw.sum()
    ring = np.percentile(_sums(F.im, y[:, None] + _Y[_RING], x[:, None] + _X[_RING]), 90, axis=1)
    a, c = significance(s, b, gain), significance(s, np.maximum(b, ring), gain)
    r = np.hypot(*(p[:, :2] - F.centre).T)
    clear = (a > 4.5) & (c > 3)
    reach = 1.15 * np.percentile(r[clear], 90) if clear.sum() >= 5 else 0.0
    return np.where(clear, 2.0, np.where((a > 3) & (c > 1.5) & (r < reach), 1.0, 0.0))


def diffuse(F):
    """Diffuse scattering per pixel: median over 8 sectors of an annulus, so that a shadow does not count."""
    im, c = F.im[::2, ::2], F.centre / 2
    yy, xx = np.indices(im.shape)
    r = np.hypot(xx - c[0], yy - c[1])
    f = min(im.shape) / 512
    w = (r > 60 * f) & (r < 160 * f)
    k = ((np.arctan2(yy[w] - c[1], xx[w] - c[0]) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    v = np.minimum(im[w], np.percentile(im[w], 99.5))
    return float(np.median(np.bincount(k, v, 8) / np.maximum(np.bincount(k, minlength=8), 1)))


def analyse(im, mask, template, level=.6, snr=5.5, gain=None, centre=None, finders=FINDERS):
    F = Frame(im, mask, centre)
    spots = dict(counts=F.counts(snr))
    if "cnn" in finders:
        spots["cnn"] = F.cnn(net())
    if "template" in finders:
        spots["template"] = F.template(template, level)
    g = electron_size(F.im) if gain is None else gain
    g = g if g and np.isfinite(g) and g > 0 else 1.0
    n_clear = clear_spots(F, spots["counts"], g)
    spots = {k: np.column_stack([p, grade(F, p, g)]) for k, p in spots.items()}  # x, y, SNR, grade
    return F, dict(centre=F.centre, spots=spots, gain=g, clear=n_clear, diffuse=diffuse(F) / g)


def work(a):
    """One frame of a data set, for a worker process."""
    (name, path, page), mask, template, level, snr, gain = a
    try:
        im = io.read(path, page)
        if mask is not None and im.shape != mask.shape:
            raise ValueError(f"size {im.shape[1]} x {im.shape[0]} differs from the rest")
        return dict(analyse(im, mask, template, level, snr, gain)[1], name=name, path=path, page=page, error=None)
    except Exception as e:
        return dict(name=name, path=path, page=page, error=f"{type(e).__name__}: {e}", centre=np.zeros(2), spots={k: np.zeros((0, 4)) for k in FINDERS}, gain=np.nan, clear=0, diffuse=0.0)
