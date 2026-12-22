"""Backup spot finder: a small network that looks at 15 x 15 px around every candidate and says spot or noise.

Trained on simulated frames of random lattices, spot shapes, gains and backgrounds (train_cnn.py), never on the crystal
being solved. It runs with numpy alone, in a few milliseconds per frame."""
import os
import numpy as np

SIZE = 7  # half width
_dy, _dx = np.mgrid[-SIZE:SIZE + 1, -SIZE:SIZE + 1]


def patches(z, y, x):
    P = np.pad(z, SIZE)
    return P[y[:, None, None] + SIZE + _dy, x[:, None, None] + SIZE + _dx]


def features(p):
    """Compressed counts, and the same relative to the centre, so that faint and strong spots look alike."""
    a = np.arcsinh(p)
    m = np.maximum(p[:, SIZE - 1:SIZE + 2, SIZE - 1:SIZE + 2].mean((1, 2)), 0.5)[:, None, None]
    return np.stack([a, np.clip(p / m, -2, 4)], -1).astype(np.float32)


def _conv(x, w, b, step):
    n, h, k = w.shape[0], x.shape[1], (x.shape[1] - w.shape[0]) // step + 1
    i = np.arange(k) * step
    v = np.lib.stride_tricks.sliding_window_view(x, (n, n), axis=(1, 2))[:, i][:, :, i]  # N, k, k, C, n, n
    return np.maximum(np.moveaxis(v, 3, -1).reshape(len(x), k, k, -1) @ w.reshape(-1, w.shape[-1]) + b, 0)


class Net:
    def __init__(self, path=None):
        with np.load(path or os.path.join(os.path.dirname(__file__), "profiles", "spot_cnn.npz")) as z:
            self.p = {k: z[k] for k in z}

    def prob(self, x):
        p = self.p
        x = _conv(_conv(_conv(x, p["w1"], p["b1"], 1), p["w2"], p["b2"], 2), p["w3"], p["b3"], 1)
        h = np.maximum(x.reshape(len(x), -1) @ p["w4"] + p["b4"], 0)
        return 1 / (1 + np.exp(-(h @ p["w5"] + p["b5"])[:, 0]))

    def __call__(self, frame, low=2.8, most=900):
        """Score map for Frame.spots: the probability at each candidate, zero elsewhere."""
        from scipy import ndimage as ndi
        f = frame.filtered()
        pk = (f > low) & (f >= ndi.maximum_filter(f, 5))
        y, x = np.nonzero(pk)
        if len(y) > most:
            o = np.argpartition(-f[y, x], most)[:most]
            y, x = y[o], x[o]
        out = np.zeros_like(f)
        if len(y):
            z = np.clip((frame.im - frame.bg) / frame.sd, -5, 200)
            out[y, x] = self.prob(features(patches(z, y, x))) + 1e-6 * f[y, x]
        return out
