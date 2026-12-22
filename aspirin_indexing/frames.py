"""Reading frames and finding peaks."""
import numpy as np
from scipy import ndimage as ndi


def read_frame(path):
    import tifffile
    return clean(np.asarray(tifffile.imread(path)))


def clean(im):
    """Float image without flagged, negative or undefined pixels."""
    if im.dtype.kind == "u" and im.dtype.itemsize >= 4:  # dead pixels and gaps are often flagged with huge values
        im = np.where(im > 2**31 - 2, 0, im)
    im = im.astype(np.float32)
    if im.ndim == 3:
        im = im.mean(axis=int(np.argmin(im.shape)))
    im[~np.isfinite(im) | (im < 0)] = 0
    return im


def patch(im, mask):
    """Replace masked pixels by the median of their unmasked surroundings."""
    if mask is None or not mask.any():
        return im
    im = im.copy()
    mask = mask.copy()
    for A, m in ((im, mask), (im.T, mask.T)):  # whole lines: interpolate across them, which keeps the direct beam's shape
        k = np.nonzero(m.mean(1) > 0.9)[0]
        for g in np.split(k, np.nonzero(np.diff(k) > 1)[0] + 1) if len(k) else []:
            a, b = g[0] - 1, g[-1] + 1
            if a >= 0 and b < len(A):
                t = ((g - a) / (b - a))[:, None]
                A[g] = (1 - t) * A[a] + t * A[b]
                m[g] = False
    y, x = np.nonzero(mask)
    if not len(y):
        return im
    f = np.pad(np.where(mask, np.nan, im), 5, constant_values=np.nan)
    dy, dx = np.mgrid[-5:6, -5:6]
    v = np.nanmedian(f[y[:, None, None] + 5 + dy, x[:, None, None] + 5 + dx].reshape(len(y), -1), 1)
    im[y, x] = np.nan_to_num(v)
    return im


def find_center(im, search=0.15):
    """Direct beam: brightest blurred blob near the middle, then its centroid."""
    n, m = im.shape
    s = ndi.gaussian_filter(im, 3)
    w = int(search * min(n, m))
    sub = s[n // 2 - w:n // 2 + w, m // 2 - w:m // 2 + w]
    y, x = np.unravel_index(np.argmax(sub), sub.shape)
    y, x = y + n // 2 - w, x + m // 2 - w
    r = 8
    for _ in range(3):
        yy, xx = np.mgrid[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1]
        p = im[yy, xx] - np.median(s[yy, xx])
        p = np.clip(p, 0, None)
        if p.sum() <= 0:
            break
        y, x = (p * yy).sum() / p.sum(), (p * xx).sum() / p.sum()
    return np.array([x, y])


def friedel_midpoints(xy, snr, guess, radius):
    p = xy[np.argsort(-snr)[:80]]
    i, j = np.triu_indices(len(p), 1)
    m = (p[i] + p[j]) / 2
    return m[(np.hypot(*(m - guess).T) < radius) & (np.hypot(*(p[i] - p[j]).T) > 24)]


def friedel_center(xy, snr, guess, radius=5.5):
    """Centre from pairs of spots at +g and -g. The radius stays below half of the shortest lattice
    vector, because midpoints of other pairs sit on a lattice of half vectors."""
    m = friedel_midpoints(xy, snr, guess, radius)
    if len(m) < 5:
        return None
    n = (np.hypot(m[:, None, 0] - m[None, :, 0], m[:, None, 1] - m[None, :, 1]) < 0.9).sum(1)
    b = np.argmax(n)
    expected = len(m) * (0.9 / radius)**2
    if n[b] < max(5, expected + 4 * np.sqrt(expected + 1)):
        return None
    return m[np.hypot(*(m - m[b]).T) < 0.9].mean(0)


def pooled_center(peaks, middle, radius=45, width=2.5):
    """Common centre from the pair midpoints of many frames. False midpoints depend on the orientation
    of the crystal and wash out; the true one does not. Returns the centre and its contrast."""
    g = np.arange(-radius, radius + 1)
    X = np.stack(np.meshgrid(g, g), -1) + middle
    Z = np.zeros(X.shape[:2])
    for xy, snr in peaks:
        m = friedel_midpoints(xy, snr, middle, radius)
        if len(m) < 5:
            continue
        h, _, _ = np.histogram2d(m[:, 1] - middle[1], m[:, 0] - middle[0], bins=np.arange(-radius - .5, radius + 1))
        h = ndi.gaussian_filter(h, 0.8)
        Z += np.clip(h / h.max(), 0, 1)**2  # one frame, one vote
    Z = ndi.gaussian_filter(Z, width)
    y, x = np.unravel_index(np.argmax(Z), Z.shape)
    return X[y, x].astype(float), float((Z[y, x] - np.median(Z)) / (Z.std() + 1e-9))


def background(im, box=21):
    """Local background and pixel noise. Built from block means: with a counting detector most pixels
    can be zero, and then medians of single pixels give a background and a noise of nearly nothing."""
    n, m = (d // 4 * 4 for d in im.shape)
    B = im[:n, :m].reshape(n // 4, 4, m // 4, 4)
    k = box // 4 | 1
    med = ndi.median_filter(B.mean((1, 3)), k)
    up = lambda a: np.pad(ndi.zoom(a, 4, order=1, grid_mode=True, mode="nearest"),
                          ((0, im.shape[0] - n), (0, im.shape[1] - m)), mode="edge")
    var = ndi.median_filter(B.var((1, 3)), k)
    var = ndi.uniform_filter(var, 5)
    floor = 0.25 * np.median(var[var > 0]) if (var > 0).any() else 1.0
    return up(med), np.sqrt(up(np.maximum(var, max(floor, 1e-3))))


def find_peaks(im, center, snr=5.0, rmin=10, sigma=1.2, max_peaks=250):
    """Matched-filter peaks. Returns x, y, integrated intensity, filter SNR.
    The filtered image is divided by its own local scatter, so the threshold means the same thing
    whatever the gain of the detector and however sparse the counts are."""
    bg, sd = background(im)
    z = np.clip((im - bg) / sd, -5, None)
    ring = ndi.maximum_filter(z, footprint=np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]))
    hot = (z > 12) & (ring < 0.15 * z)
    im = np.where(hot, bg, im)
    z = np.where(hot, 0, z)
    f = ndi.gaussian_filter(z, sigma) * (2 * np.sqrt(np.pi) * sigma)
    c, v = np.zeros_like(f), np.ones_like(f)
    for _ in range(3):  # clipped local mean and scatter of the filtered image
        w = (np.abs(f - c) < 3 * np.sqrt(v)).astype(np.float32)
        t = ndi.uniform_filter(w, 45) + 1e-3
        c = ndi.uniform_filter(w * f, 45) / t
        v = np.maximum(ndi.uniform_filter(w * (f - c)**2, 45) / t * 1.03, 0.25)
    f = (f - c) / np.sqrt(np.maximum(v, 1.0))
    pk = (f == ndi.maximum_filter(f, 7)) & (f > snr)
    pk[:6] = pk[-6:] = False
    pk[:, :6] = pk[:, -6:] = False
    y, x = np.nonzero(pk)
    keep = np.hypot(x - center[0], y - center[1]) > rmin
    y, x = y[keep], x[keep]
    s = f[y, x]
    o = np.argsort(-s)[:max_peaks]
    y, x, s = y[o], x[o], s[o]
    dy, dx = np.mgrid[-3:4, -3:4]
    d = im - bg
    cx, cy = x.astype(float), y.astype(float)
    if not len(x):
        return dict(x=cx, y=cy, I=cx, snr=s)
    for _ in range(4):  # Gaussian-weighted centroid (the factor 1.6 undoes the window's shrinkage)
        ix, iy = np.rint(cx).astype(int), np.rint(cy).astype(int)
        ix, iy = np.clip(ix, 3, im.shape[1] - 4), np.clip(iy, 3, im.shape[0] - 4)
        P = np.clip(d[iy[:, None, None] + dy, ix[:, None, None] + dx], 0, None)
        ox, oy = dx + (ix - cx)[:, None, None], dy + (iy - cy)[:, None, None]
        W = P * np.exp(-(ox**2 + oy**2) / (2 * (1.3 * sigma)**2))
        t = W.sum((1, 2)) + 1e-9
        cx = cx + np.clip(1.6 * (W * ox).sum((1, 2)) / t, -1, 1)
        cy = cy + np.clip(1.6 * (W * oy).sum((1, 2)) / t, -1, 1)
    I = d[iy[:, None, None] + dy, ix[:, None, None] + dx].sum((1, 2))
    ok = np.hypot(cx - x, cy - y) < 2.5
    return dict(x=cx[ok], y=cy[ok], I=I[ok], snr=s[ok])


def integrate(im, x, y, r=3.5, r1=5.0, r2=8.0, mask=None):
    """Aperture sums on an annulus background. Returns I, sigma, valid."""
    R = int(np.ceil(r2))
    dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    ok = (ix >= R) & (iy >= R) & (ix < im.shape[1] - R) & (iy < im.shape[0] - R)
    I, s = np.zeros(len(x)), np.full(len(x), np.inf)
    if ok.any():
        P = im[iy[ok, None, None] + dy, ix[ok, None, None] + dx]
        d = np.hypot(dx + (ix - x)[ok, None, None], dy + (iy - y)[ok, None, None])
        ring = np.where((d > r1) & (d <= r2), P, np.nan)
        bg, sd = np.nanmean(ring, (1, 2)), np.nanstd(ring, (1, 2))
        for _ in range(2):  # clipped mean: a median is biased low when counts are sparse
            ring = np.where(np.abs(ring - bg[:, None, None]) < 3 * sd[:, None, None] + 1e-6, ring, np.nan)
            bg, sd = np.nanmean(ring, (1, 2)), np.nanstd(ring, (1, 2)) * 1.015 + 1e-3
        ap = d <= r
        I[ok] = np.where(ap, P - bg[:, None, None], 0).sum((1, 2))
        m = ap.sum((1, 2))
        nr = np.maximum(np.isfinite(ring).sum((1, 2)), 1)
        gain = np.maximum(sd**2 / np.maximum(bg, 1e-3), 1)  # counts per electron, from the background itself
        s[ok] = np.sqrt(m * sd**2 * (1 + m / nr) + np.minimum(gain, 50) * np.clip(I[ok], 0, None))
        dead = (P <= 0).all((1, 2))
        if mask is not None:
            dead = dead | (mask[iy[ok, None, None] + dy, ix[ok, None, None] + dx] & (d <= r)).any((1, 2))
        s[np.nonzero(ok)[0][dead]] = np.inf
    return I, s, np.isfinite(s)
