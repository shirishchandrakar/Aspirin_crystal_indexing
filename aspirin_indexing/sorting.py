"""Sort raw frames into good diffraction, amorphous and background before anything is indexed.

good_diffraction  at least `min_spots` sharp spots within 150 px of the beam, each with significantly more electrons
                  than the background and than the ring around it (stray electrons and beam streaks fail one of these)
amorphous         no diffraction spots, but diffuse scattering from the support film
background        neither: empty hole, grid bar or lost beam
"""
import csv, os, shutil
import numpy as np
from scipy import ndimage as ndi
from . import frames

CLASSES = ("good_diffraction", "amorphous", "background")
_D = np.hypot(*np.mgrid[-3:4, -3:4])
_AP = (_D <= 3.0).astype(np.float32)
_Y, _X = np.mgrid[-8:9, -8:9]
_RING = (np.hypot(_Y, _X) >= 6) & (np.hypot(_Y, _X) <= 7.5)


def electron_size(im):
    """Counts per detected electron, as it acts on sums over a spot: variance over mean of aperture sums
    in the darker half of the frame, where nothing but stray electrons arrives."""
    S = ndi.convolve(im, _AP, mode="nearest")
    n, m = (d // 32 * 32 for d in S.shape)
    B = S[:n, :m].reshape(n // 32, 32, m // 32, 32)
    mean, var = B.mean((1, 3)).ravel(), B.var((1, 3)).ravel()
    ok = mean > 0
    if ok.sum() < 8:
        return np.nan
    dark = ok & (mean <= np.median(mean[ok]))
    return float(np.median(var[dark] / mean[dark]))


def significance(n, b, gain):
    """Excess of n over b in standard deviations, for electron counts that may be very low."""
    n, b = np.maximum(n, 0) / gain, np.maximum(b, 0) / gain
    return 2 * (np.sqrt(n + .375) - np.sqrt(b + .375))


def _split(v):
    """Threshold between two groups of values (Otsu) and the distance of the groups in units of their scatter."""
    v = np.sort(v)
    n = len(v)
    i = np.arange(1, n)
    a = np.cumsum(v)[:-1] / i
    b = (v.sum() - np.cumsum(v)[:-1]) / (n - i)
    j = int(np.argmax(i * (n - i) * (a - b)**2))
    lo, hi = v[:j + 1], v[j + 1:]
    s = np.sqrt((lo.var() * len(lo) + hi.var() * len(hi)) / n) + 0.02
    return (lo[-1] + hi[0]) / 2, (hi.mean() - lo.mean()) / s


def classify_records(recs, min_spots=5, film=None, log=print):
    """One row per frame: class, clear spots, diffuse scattering in electrons per pixel."""
    n, d = np.array([r["clear"] for r in recs]), np.array([r["diffuse"] for r in recs])
    good = n >= min_spots
    L, rest = np.log10(np.maximum(d, 1e-4)), ~good & np.array([r["error"] is None for r in recs])
    if film is None:
        film = 0.0
        if rest.sum() >= 2:
            cut, apart = _split(L[rest])
            if apart > 3 and rest.sum() >= 10:
                film = float(10**cut)
            elif good.sum() >= 10:  # one group only: crystals lie on the film, so they show how strongly it scatters
                film = float(0.3 * np.percentile(d[good], 10))
    good = n >= np.where(d >= film, min_spots, 3 * min_spots)  # stricter where there is no film: stray electrons cluster
    name = np.where(good, CLASSES[0], np.where(d >= film, CLASSES[1], CLASSES[2]))
    bad = sum(r["error"] is not None for r in recs)
    if bad:
        log(f"{bad} frames could not be used, the first: {next(r['error'] for r in recs if r['error'])}")
    return [dict(file=r["name"], frame_class=str(c), spots=int(k), diffuse=float(x), error=r["error"] or "") for r, c, k, x in zip(recs, name, n, d)], \
        dict(min_spots=min_spots, film_threshold=film)


def fill_folders(recs, rows, out, log=print):
    """Copy every single-frame file into the folder of its class. The raw files are only read."""
    raw = {os.path.realpath(os.path.dirname(r["path"])) for r in recs}
    for c in CLASSES:
        if os.path.realpath(os.path.join(out, c)) in raw:
            raise ValueError("the raw folder is one of the class folders: choose another output folder")
        os.makedirs(os.path.join(out, c), exist_ok=True)
    one = [(r, w) for r, w in zip(recs, rows) if "#" not in r["name"] and not r["error"]]
    if len(one) < len(recs):
        log("frames inside stacks are only listed, not copied")
    if sum(os.path.getsize(r["path"]) for r, _ in one) * 1.05 > shutil.disk_usage(out).free:
        return log("not enough disk space to copy the frames into folders; frame_classes.csv lists them")
    for r, w in one:
        f = r["name"].replace("/", "_")
        for c in CLASSES:
            p = os.path.join(out, c, f)
            if c != w["frame_class"] and os.path.exists(p):
                os.remove(p)
        p = os.path.join(out, w["frame_class"], f)
        if not (os.path.exists(p) and os.path.getsize(p) == os.path.getsize(r["path"])):
            shutil.copy2(r["path"], p)


def write_table(rows, out):
    with open(os.path.join(out, "frame_classes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, "file frame_class spots diffuse error".split())
        w.writeheader()
        w.writerows(dict(r, diffuse=f"{r['diffuse']:.4g}") for r in rows)
