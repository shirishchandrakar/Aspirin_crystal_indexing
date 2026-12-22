"""Index one new frame with the calibration of an earlier run, and say how far the answer can be trusted.

Evidence is kept apart, because each kind can fail by itself:
  lattice     do the spots fit the cell far better than chance, and better than invented cells?
  intensities do the spots have the strengths that the reference list gives for those indices?
  a/c         which of the two settings do positions and intensities prefer, and by how much?"""
import numpy as np
from . import analyse, frames
from .ambiguity import _normalise
from .detector import Detector
from .geometry import SWAP, ambiguous, asu, average_cell, bmatrix, electron_wavelength, hkl_list
from .indexing import Geometry, acceptable, better, geometric_llr, index_frame, strong

class Reference:
    """Merged intensities, ready for comparison with one frame."""

    def __init__(self, ref, cell, seed=0):
        h = asu(ref["h"])
        q = np.linalg.norm(h @ bmatrix(cell).T, axis=1)
        e = _normalise(np.asarray(ref["I"], float), None, q)
        self.at = {tuple(k): i for i, k in enumerate(h.tolist())}
        self.e = e
        # the same values dealt to other reflections of similar resolution: what agreement looks like by accident
        rng, o = np.random.default_rng(seed), np.argsort(q)
        self.fake = np.empty((60, len(e)))
        for f in self.fake:
            for b in np.array_split(o, max(1, len(o) // 60)):
                f[b] = e[rng.permutation(b)]

    def compare(self, o, h):
        """Correlation, number of reflections, log-likelihood gain, and z for this and for the shuffled lists."""
        j = np.array([self.at.get(k, -1) for k in map(tuple, asu(h).tolist())])
        m = j >= 0
        n = int(m.sum())
        if n < 12:
            return 0.0, n, 0.0, 0.0, np.zeros(len(self.fake))
        x = _normalise(o["I"], o["sig"], o["q"])[m]
        Y = np.vstack([self.e[j[m]][None], self.fake[:, j[m]]])
        x = x - x.mean()
        Y = Y - Y.mean(1, keepdims=True)
        c = Y @ x / np.sqrt((x @ x) * (Y**2).sum(1) + 1e-12)
        z = np.arctanh(np.clip(c, -.99, .99)) * np.sqrt(max(n - 3, 1))
        return float(c[0]), n, float(-.5 * n * np.log(1 - np.clip(c[0], 0, .99)**2)), float(z[0]), z[1:]


def invented_cells(cell, n=4, seed=5):
    """Cells of the same volume and kind that do not describe the crystal."""
    rng, out = np.random.default_rng(seed), []
    c0 = np.array(cell, float)
    while len(out) < n:
        f = np.exp(rng.uniform(.10, .32, 2) * rng.choice([-1, 1], 2))
        a, b = c0[0] * f[0], c0[1] * f[1]
        be = c0[4] if abs(c0[4] - 90) < .01 else 90 + rng.uniform(2, 18)
        c = c0[0] * c0[1] * c0[2] * np.sin(np.radians(c0[4])) / (a * b * np.sin(np.radians(be)))
        if .6 < c / c0[2] < 1.6 and min(a, b, c) > 3:
            out.append((a, b, c, c0[3], be, c0[5]))
    return out


def prepare(cal, shape):
    """Detector to use for images of this shape, and a warning if the calibration was made for another one."""
    if cal.det is not None and tuple(cal.det.shape) == tuple(shape):
        return cal.det, None
    return Detector(shape), f"The calibration is for {cal.det.shape[1]} x {cal.det.shape[0]} px images; this one is {shape[1]} x {shape[0]} px. " \
                            "Detector corrections were not applied, and the pixel size may be wrong."


def observe(im, det, B0, B, geo, dmin, sets):
    """Integrate what each (R, c, k, beam) predicts."""
    H0, q0 = hkl_list(B, 1 / dmin)
    out = []
    for R, c, k, beam in sets:
        g = H0 @ (R @ B).T
        s, _ = geo.excitation(g)
        rho = np.hypot(g[:, 0], g[:, 1])
        ok = np.abs(s) < 0.85 * geo.phi * rho + 0.0012
        H, q, g, s, rho = H0[ok], q0[ok], g[ok], s[ok], rho[ok]
        P = geo.partiality(s, rho)
        ideal = geo.to_px(g, c, k)
        xy = det.raw(ideal, beam)
        I, sig, v = frames.integrate(im, xy[:, 0], xy[:, 1], mask=det.mask)
        v &= (np.hypot(*(ideal - c).T) > 12) & (P > 0.02)
        out.append(dict(h=H[v], q=q[v], I=(I / P)[v], sig=(sig / P)[v], xy=xy[v], raw=I[v], rawsig=sig[v], s=s[v]))
    return out


def _exchanged(a, b):
    """Do these two options give the same spots a/c-exchanged indices?"""
    d = np.hypot(*(a["alt"]["xy"][:, None] - b["alt"]["xy"][None]).transpose(2, 0, 1))
    i, j = np.nonzero(d < .01)
    if not len(i):
        return False
    ha, hb = asu(a["fit"][3])[i], asu(b["fit"][3])[j]
    hx = asu(a["fit"][3] @ SWAP.T)[i]
    return (hx == hb).all(1).mean() > max((ha == hb).all(1).mean(), .3)


def judge(sol, im, det, cal, geo, ref, beam):
    """Best alternative tilt and setting of one solution, by positions and intensities together."""
    Bt, Ba, amb = bmatrix(cal.cell), bmatrix(average_cell(cal.cell)), ambiguous(cal.cell)
    opts, null = [], []
    for a in sol["alts"]:
        two = geometric_llr(a, Bt, Ba, geo)[:2 if amb else 1]
        rss = [(w[:, None]**2 * np.minimum(d**2, 2.25)).sum() for *_, d, w in two]
        var = max(min(rss) / max(2 * len(a["h"]) - 6, 1), 0.06)
        geo_l = [-r / (2 * var) for r in rss]
        for t, (two_t, o) in enumerate(zip(two, observe(im, det, None, Bt, geo, cal.dmin, [(*x[:3], beam) for x in two]))):
            cc, n, gain, z, zf = ref.compare(o, o["h"]) if ref else (0, 0, 0, 0, np.zeros(60))
            opts.append(dict(fit=two_t, obs=o, setting=t, cc=cc, n=n, gain=gain, z=z, geo=geo_l[t] - max(geo_l), dscore=a["dscore"], alt=a))
            null.append(zf)
    total = np.array([o["gain"] + np.clip(o["geo"], -5, 0) + o["dscore"] for o in opts])
    b = int(np.argmax(total))
    best = dict(opts[b])
    # With a = c the alternatives include the exchanged twin of the same solution, so "the other setting" is recognised
    # by its indices and not by its place in the list.
    other = [i for i, o in enumerate(opts) if _exchanged(best, o)]
    best["llr"] = float(total[b] - max(total[other])) if other else 99.0
    best["llr_geometry"] = float(next((best["geo"] - o["geo"] for o in opts if o["alt"] is best["alt"] and o["setting"] != best["setting"]), 0.0))
    # the shuffled lists get the same freedom to pick the best of all alternatives
    best["z_null"] = float(np.percentile(np.max(null, 0), 98)) if ref else None
    return best


def weak(s):
    """Worth a look by intensities although the positions alone do not settle it."""
    return isinstance(s, dict) and s["n"] >= 8 and s["logp"] < -4 and s["frac"] > 0.2


def index_image(im, cal, ref=None, decoys=0, center=None, deep=True, want_weak=True):
    """Everything about one frame. Returns a dict with the peaks, the crystals and a status."""
    det, warn = prepare(cal, im.shape)
    geo = Geometry(cal.scale * cal.k, electron_wavelength(cal.kv), cal.precession)
    Ba = bmatrix(average_cell(cal.cell))
    F, rec = analyse.analyse(im, det.mask, cal.template, cal.ncc, cal.snr, cal.gain, center)
    im, c0, film = F.im, F.centre, cal.film or 0
    lists, n = rec["spots"], max(len(v) for v in rec["spots"].values())
    first = lists[cal.order[0]] if len(lists[cal.order[0]]) else max(lists.values(), key=len)
    res = dict(center=c0, peaks=first[:, :2], snr=first[:, 2], grade=first[:, 3], clear=rec["clear"], diffuse=rec["diffuse"], warning=warn, crystals=[], status="", decoy=None, finder=None)
    if rec["clear"] < 3 and len(lists["template"]) < 8:
        res["status"] = "amorphous" if film and rec["diffuse"] >= film else "no_spots"
        return res
    if n < 8:
        res["status"] = "too_few"
        return res
    beam = det.ideal(c0)[0]

    def solve(B, deep, only=None):
        best = None
        for f in only or cal.order:
            p = lists[f]
            if len(p) < 8:
                continue
            x, w, c = det.ideal(p[:, :2], beam), p[:, 2], beam
            s = index_frame(x, w, c, B, geo)
            fc = frames.friedel_center(x, w, beam)
            if fc is not None and np.hypot(*(fc - c)) > 1.2 and not (acceptable(s) and s["frac"] > 0.7):
                s = better(s, index_frame(x, w, fc, B, geo))
            if deep and len(x) >= 15 and not (acceptable(s) and s["frac"] > 0.6):
                s = better(s, index_frame(x, w, s["c"] if s else c, B, geo, deep=True))
            if s:
                s.update(finder=f, list=(x, w))
            best = better(best, s)
            if strong(best):
                break
        return best

    s = solve(Ba, deep)
    if decoys:
        rival = [t["logp"] if t else 0.0 for t in (solve(bmatrix(dc), False, [s["finder"]] if s else cal.order[:1]) for dc in invented_cells(cal.cell, decoys))]
        res["decoy"] = dict(true=float(s["logp"]) if s else 0.0, best=float(min(rival)), n=decoys)
    if s:
        res["finder"], (xy, snr) = s["finder"], s["list"]
        res["peaks"], res["snr"] = lists[s["finder"]][:, :2], lists[s["finder"]][:, 2]
        res["grade"] = lists[s["finder"]][:, 3]
    # sure: better than 95 % of invented cells on this kind of data. Anything less needs the intensities to agree
    sure = acceptable(s) and s["logp"] < (cal.bar if cal.bar is not None else -20)
    found = [(s, sure)] if acceptable(s) or (want_weak and ref and weak(s)) else []
    if found and acceptable(s):
        far = np.hypot(xy[:, None, 0] - s["xy"][None, :, 0], xy[:, None, 1] - s["xy"][None, :, 1]).min(1) > 1.5
        if far.sum() >= 15:
            t = index_frame(xy[far], snr[far], s["c"], Ba, geo)
            if acceptable(t, second=True):
                found.append((t, True))
    for j, (s, sure) in enumerate(found):
        b = judge(s, im, det, cal, geo, ref, beam)
        agrees = None if b["z_null"] is None or b["n"] < 12 else bool(b["z"] > max(b["z_null"], 2.3 if sure else 3.5) and b["cc"] > .15)
        if not sure and not agrees:
            if j or not acceptable(s):
                continue  # neither the positions nor the intensities support it
            state = "unconfirmed"
        elif agrees is False:
            state = "unconfirmed"  # the positions fit, but the intensities are too weak or too different to back them
        elif ambiguous(cal.cell) and b["llr"] < 3:
            state = "undecided"
        else:
            state = "ok" if warn is None else "unconfirmed"
        R, cc_, k, h, d, w = b["fit"]
        rest = np.hypot(xy[:, None, 0] - b["alt"]["xy"][None, :, 0], xy[:, None, 1] - b["alt"]["xy"][None, :, 1]).min(1) > 1.5
        g = res["grade"]
        res["crystals"].append(dict(
            state=state, rescued=not sure, R=R, c=cc_, k=k, h=h, xy=det.raw(b["alt"]["xy"], beam), calc=det.raw(geo.to_px(h @ (R @ bmatrix(cal.cell)).T, cc_, k), beam),
            n=len(h), npeaks=len(h) + int((rest & (g > 0)).sum()), clear=(int((~rest & (g > 1)).sum()), int((g > 1).sum())), rms=float(np.sqrt(np.minimum(d**2, 9).sum(1).mean())), logp=float(s["logp"]), frac=s["frac"], llr=b["llr"], llr_geometry=b["llr_geometry"],
            setting=b["setting"], cc=b["cc"], ncc=b["n"], z=b["z"], z_null=b["z_null"], obs=b["obs"], sol=s, fit=b["fit"], beam=beam))
    if not res["crystals"]:
        res["status"] = "no_fit"
    else:
        res["status"] = res["crystals"][0]["state"]
    return res


def zone(R, cell, most=6):
    """Beam direction in the crystal as [uvw], the nearest small-integer zone and its angle."""
    A = np.linalg.inv(bmatrix(cell)).T
    d = R.T @ np.array([0, 0, 1.0])
    g = np.stack(np.meshgrid(*[np.arange(-most, most + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[np.abs(g).sum(1) > 0]
    v = g @ A.T
    ang = np.degrees(np.arccos(np.clip(v @ d / np.linalg.norm(v, axis=1), -1, 1)))
    i = np.lexsort((np.abs(g).sum(1), np.round(ang / 1.0)))[0]
    u = g[i] // max(np.gcd.reduce(g[i]), 1)
    return u.tolist(), float(ang[i])
