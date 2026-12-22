"""Orientation search and refinement. Every step here uses only the unit-cell metric."""
import numpy as np
from scipy.special import bdtrc
from .geometry import hkl_list, rotvec, SWAP


class Geometry:
    def __init__(self, scale, wavelength, precession_deg, s0=0.004, E=None):
        self.scale, self.lam = scale, wavelength
        self.phi, self.s0 = np.radians(precession_deg), s0
        self.E = np.zeros((2, 2)) if E is None else E  # elliptical distortion (traceless)

    def to_q(self, xy, center, k=1.0):
        p = (xy - center) @ (np.eye(2) + self.E).T * self.scale * k
        return np.column_stack([p, -0.5 * self.lam * (p**2).sum(1)])

    def to_px(self, g, center, k=1.0):
        return g[:, :2] @ np.linalg.inv(np.eye(2) + self.E).T / (self.scale * k) + center

    def partiality(self, s, rho, width=0.0025):
        """Recorded fraction: a Gaussian rocking curve averaged over the precession circuit.
        Tends to the usual precession Lorentz factor when the range is wide."""
        t = np.cos((np.arange(64) + 0.5) * np.pi / 64)
        return np.exp(-0.5 * ((s[:, None] + self.phi * rho[:, None] * t) / width)**2).mean(1)

    def excitation(self, g):
        """Distance to the Ewald sphere along the beam, and its half range under precession."""
        s = g[:, 2] + 0.5 * self.lam * (g[:, :2]**2).sum(1)
        return s, self.phi * np.hypot(g[:, 0], g[:, 1]) + self.s0


def _candidates(q, B, H, Hq, rng, n_seed=14, tol=0.011, atol=np.radians(2.2), cap=16000):
    """Orientations that bring pairs of lattice vectors onto pairs of observed spots."""
    r = np.linalg.norm(q, axis=1)
    seed = np.nonzero((r > 0.10) & (r < 0.62))[0][:n_seed]
    G = H @ B.T
    near = {i: np.nonzero(np.abs(Hq - r[i]) < tol + 0.006 * r[i])[0] for i in seed}
    out, total = [], 0
    pairs = [(i, j) for n, j in enumerate(seed) for i in seed[:n]]
    for i, j in pairs:
        u, v = q[i] / r[i], q[j] / r[j]
        c = u @ v
        if abs(c) > 0.94:
            continue
        a, b = near[i], near[j]
        if not len(a) or not len(b):
            continue
        ga, gb = G[a] / Hq[a, None], G[b] / Hq[b, None]
        I, J = np.nonzero(np.abs(np.arccos(np.clip(ga @ gb.T, -1, 1)) - np.arccos(c)) < atol)
        if not len(I):
            continue

        def triad(p, t):
            e1 = p + t
            e1 = e1 / np.sqrt((e1 * e1).sum(-1, keepdims=True))
            e2 = np.stack([p[..., 1] * t[..., 2] - p[..., 2] * t[..., 1], p[..., 2] * t[..., 0] - p[..., 0] * t[..., 2], p[..., 0] * t[..., 1] - p[..., 1] * t[..., 0]], -1)
            e2 = e2 / np.sqrt((e2 * e2).sum(-1, keepdims=True))
            e3 = np.stack([e1[..., 1] * e2[..., 2] - e1[..., 2] * e2[..., 1], e1[..., 2] * e2[..., 0] - e1[..., 0] * e2[..., 2], e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]], -1)
            return np.stack([e1, e2, e3], -1)
        out.append(triad(u, v) @ np.swapaxes(triad(ga[I], gb[J]), 1, 2))
        total += len(I)
        if total > cap:
            break
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _match(R, q, B, geo, txy, zfac):
    """Matched flags and integer indices; R is (3,3) or (M,3,3)."""
    one = R.ndim == 2
    R = np.asarray(R, np.float32)[None] if one else np.asarray(R, np.float32)
    q = np.asarray(q, np.float32)
    h = np.rint(q @ np.swapaxes(np.linalg.inv(B).astype(np.float32) @ np.swapaxes(R, 1, 2), 1, 2))
    d = h @ np.swapaxes(R @ B.astype(np.float32), 1, 2) - q
    r = np.sqrt((q * q).sum(1))
    ok = (d[..., 0]**2 + d[..., 1]**2 < txy * txy) & (np.abs(d[..., 2]) < zfac * (geo.phi * r + geo.s0)) & (h != 0).any(-1)
    return (ok[0], h[0].astype(int), d[0]) if one else (ok, h, d)


def rotvecs(w):
    """Rotation matrices for many rotation vectors."""
    t = np.sqrt((w**2).sum(1)) + 1e-30
    k = w / t[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - np.swapaxes(K, 1, 2)
    return np.eye(3) + np.sin(t)[:, None, None] * K + (1 - np.cos(t))[:, None, None] * (K @ K)


def refine_many(R, c, k, xy, w, B, geo, px=2.0, cycles=8, h=None, use=None, free_scale=True, hold_tilt=False):
    """Gauss-Newton on rotation, centre and scale of many trial solutions at once. Positions constrain the in-plane
    part, the Ewald condition the tilts. With h (M, N, 3) and use (M, N) the assignment is held fixed.
    Returns R, c, k and a flag for each."""
    R = np.array(R, float)
    M, N = len(R), len(xy)
    c = np.array(np.broadcast_to(c, (M, 2)), float)
    k = np.array(np.broadcast_to(k, (M,)), float)
    good, iB = np.ones(M, bool), np.linalg.inv(B)
    t = 1 / np.radians(0.1) if hold_tilt else 0
    prior = np.diag(np.array([t, t, 0, 0.3, 0.3, 100 if free_scale else 1e6], float)**2) + 1e-9 * np.eye(6)
    for cyc in range(cycles):
        p = (xy[None] - c[:, None]) * (geo.scale * k)[:, None, None]
        q = np.concatenate([p, -0.5 * geo.lam * (p**2).sum(-1, keepdims=True)], -1)
        if h is None:
            hh = np.rint(q @ np.swapaxes(iB @ np.swapaxes(R, 1, 2), 1, 2))
        else:
            hh = h
        g = hh @ np.swapaxes(R @ B, 1, 2)
        d = q - g
        e2 = d[..., 0]**2 + d[..., 1]**2
        if h is None:
            r = np.sqrt((q**2).sum(-1))
            ok = (e2 < (px * geo.scale * (1.6 if cyc < 2 else 1))**2) & (np.abs(d[..., 2]) < (1.6 if cyc < 3 else 1.15) * (geo.phi * r + geo.s0)) & (hh != 0).any(-1)
        else:
            ok = use
        good &= ok.sum(1) >= 5
        sg = geo.phi * np.sqrt((g**2).sum(-1)) + geo.s0
        wp = ok * w / (0.35 * geo.scale)
        wp = wp / np.sqrt(1 + e2 / (geo.scale * 0.8)**2)
        ws = 0 * sg if hold_tilt else ok / (0.6 * sg)
        J = np.zeros((M, 3, N, 6))  # d(R g)/dw = w x g
        J[:, 0, :, 1], J[:, 0, :, 2] = g[..., 2], -g[..., 1]
        J[:, 1, :, 0], J[:, 1, :, 2] = -g[..., 2], g[..., 0]
        J[:, 2, :, 0], J[:, 2, :, 1] = g[..., 1], -g[..., 0]
        J[:, 0, :, 3] = J[:, 1, :, 4] = (geo.scale * k)[:, None]
        J[:, 0, :, 5], J[:, 1, :, 5] = -q[..., 0], -q[..., 1]
        W = np.stack([wp, wp, ws], 1)
        J = (J * W[..., None]).reshape(M, 3 * N, 6)
        y = (np.moveaxis(d, -1, 1) * W).reshape(M, 3 * N, 1)
        Jt = np.swapaxes(J, 1, 2)
        s = np.linalg.solve(Jt @ J + prior, Jt @ y)[..., 0]
        s[~good] = 0
        R = rotvecs(s[:, :3]) @ R
        c = c + s[:, 3:5]
        k = k * (1 + s[:, 5])
    return R, c, k, good


def refine(R, c, k, xy, w, B, geo, px=2.0, cycles=8, h=None, free_scale=True, hold_tilt=False):
    """The same for one solution. None if it falls apart."""
    u = None if h is None else np.ones((1, len(xy)), bool)
    R, c, k, good = refine_many(np.asarray(R)[None], c, k, xy, w, B, geo, px, cycles, None if h is None else np.asarray(h, float)[None], u, free_scale, hold_tilt)
    return (R[0], c[0], float(k[0])) if good[0] else None


def _tilt_grid(half, step):
    t = np.radians(np.arange(-half, half + 1e-6, step))
    return np.array([rotvec([x, y, 0]) for x in t for y in t if np.hypot(x, y) <= np.radians(half) + 1e-9])


_COARSE, _FINE, _WIDE = _tilt_grid(4.0, 0.5), _tilt_grid(0.5, 0.125), _tilt_grid(10.2, 0.8)


def tilt_from_presence(R, q, B, geo, Hw, g_in, pin=0.0):
    """Tilt by likelihood of which lattice points light up. Under precession any point inside the
    swept range is equally acceptable, so the excitation error of a spot that is present says
    little; spots that are absent although in range say the rest."""
    G = (B @ Hw.T).astype(np.float32)
    # only lattice points that some tilt of this search can bring into range
    g0 = R.astype(np.float32) @ G
    q0 = np.sqrt((g0**2).sum(0))
    G = G[:, np.abs(g0[2] + 0.5 * geo.lam * q0**2) < (geo.phi + 0.0855) * q0 + 0.003]
    best = None
    for grid in (_COARSE, _FINE):
        RT = grid @ R
        g = RT.astype(np.float32) @ G
        rho2 = g[:, 0]**2 + g[:, 1]**2
        npred = (np.abs(g[:, 2] + np.float32(0.5 * geo.lam) * rho2) < np.float32(geo.phi) * np.sqrt(rho2) + np.float32(0.001)).sum(1)
        ok = _match(RT, q, B, geo, 2.2 * geo.scale, 1.0)[0]
        nin, n = (ok & g_in).sum(1), ok.sum(1)
        if best is None:  # share of in-range points that show, for this frame
            p = np.clip(np.max(nin / np.maximum(npred, 12)), 0.1, 0.8)
            lam = -np.log(1 - p) / np.log(p / 0.01)
        v = n - lam * np.maximum(npred - nin, 0)
        top = v >= v.max() - 0.5
        # centre of the plateau, not its edge
        w = np.array([[r[2, 1], r[0, 2]] for r in grid])
        m = np.argmin(((w - w[top].mean(0))**2).sum(1) + 1e3 * ~top)
        R, best = RT[m], float(v.max())
    return R, best


def _apart(Rs, order, known=(), angle=0.012, most=60, look=2000):
    """Walk through `order` and keep orientations that differ from each other and from the known ones."""
    lim, keep = 1 + 2 * np.cos(angle), []
    F = np.empty((len(known) + most, 9))
    n = 0
    for R in known:
        F[n] = R.ravel(); n += 1
    for m in order[:look]:
        r = Rs[m].ravel()
        if n and (F[:n] @ r > lim).any():
            continue
        F[n] = r; n += 1
        keep.append(m)
        if len(keep) >= most:
            break
    return np.array(keep, int)


_HKL = {}


def _hkl(B, q):
    key = (B.tobytes(), q)
    if key not in _HKL:
        if len(_HKL) > 60:
            _HKL.clear()
        _HKL[key] = hkl_list(B, q)
    return _HKL[key]


def index_frame(xy, snr, center, B, geo, qmax=1.15, seed=0, deep=False, wide=False):
    """Best orientation for one pattern, or None. B is the a = c averaged cell."""
    q = geo.to_q(xy, center)
    r = np.linalg.norm(q, axis=1)
    keep = r < qmax
    xy, snr, q, r = xy[keep], snr[keep], q[keep], r[keep]
    if len(xy) < 8:
        return None
    o = np.argsort(-snr)
    xy, snr, q, r = xy[o], snr[o], q[o], r[o]
    H, Hq = _hkl(B, 0.65)
    low = np.nonzero(r < 0.85)[0][:70]
    Rs = _candidates(q, B, H, Hq, None, **(dict(n_seed=26, cap=60000) if deep else {}))
    if not len(Rs):
        return None
    tried = len(Rs)
    sw = (np.minimum(snr[low], 30)**0.25).astype(np.float32)
    # the strongest spots throw out most trial orientations, the rest are scored with all spots
    if len(low) > 30 and len(Rs) > 3000:
        s0 = np.concatenate([_match(Rs[i:i+1500], q[low[:22]], B, geo, 2.6 * geo.scale, 2.2)[0] @ sw[:22] for i in range(0, len(Rs), 1500)])
        Rs = Rs[np.argpartition(-s0, 2500)[:2500]]
    sc = np.concatenate([_match(Rs[i:i+1000], q[low], B, geo, 2.6 * geo.scale, 2.2)[0] @ sw for i in range(0, len(Rs), 1000)])
    w = np.clip(snr / 12, 0.35, 1.5)
    Hw, _ = _hkl(B, 0.9)
    G = (Hw @ B.T)
    g_in = r < 0.9

    def evaluate(R0, c0, k0, cycles=6):
        R, c, k, good = refine_many(R0, c0, k0, xy, w, B, geo, cycles=cycles)
        good &= np.hypot(*(c - center).T) <= 6
        out = []
        sl = np.einsum("nj,mij->mni", G, R, optimize=True)
        rho = np.sqrt(sl[..., 0]**2 + sl[..., 1]**2)
        near = (np.abs(sl[..., 2] + 0.5 * geo.lam * rho**2) < 0.8 * (geo.phi * rho + geo.s0)).sum(1)
        for m in np.nonzero(good)[0]:
            ok, h, d = _match(R[m], geo.to_q(xy, c[m], k[m]), B, geo, 1.8 * geo.scale, 1.05)
            n = int(ok.sum())
            if n < 5:
                continue
            unseen = max(near[m] - (ok & g_in).sum(), 0)
            rms = np.sqrt((d[ok, :2]**2).sum(1).mean()) / geo.scale
            out.append((n - 0.10 * unseen - 0.15 * n * (rms / 1.8)**2 - 0.1 * (d[ok, 2]**2 / (geo.phi * r[ok] + geo.s0)**2).sum(), R[m], c[m], k[m]))
        return out

    pick = _apart(Rs, np.argsort(-sc), most=60 if deep else 24)
    sols = sorted(evaluate(Rs[pick], center, 1.0), key=lambda s: -s[0])
    if not sols:
        return None
    sols = [sols[i] for i in _apart([s[1] for s in sols], range(len(sols)), most=40 if deep else 12)]
    # A thin slab of reciprocal space constrains the tilt poorly: near a zone axis the pattern
    # looks almost the same for tilts of opposite sign. Search tilts around the leaders.
    R0, c0, k0 = [], [], []
    for s0 in sols[:8 if deep else 3]:
        RT = _WIDE @ s0[1]
        v = _match(RT, geo.to_q(xy, s0[2], s0[3]), B, geo, 2.4 * geo.scale, 1.15)[0].sum(-1)
        for m in _apart(RT, np.argsort(-v), known=[s[1] for s in sols], angle=.02, most=8):
            R0.append(RT[m]); c0.append(s0[2]); k0.append(s0[3])
    if R0:
        sols = sorted(sols + evaluate(np.array(R0), np.array(c0), np.array(k0), cycles=5), key=lambda s: -s[0])
    sols = [sols[i] for i in _apart([s[1] for s in sols], range(len(sols)), most=14 if deep else 6)]
    final = []
    T = [tilt_from_presence(s[1], geo.to_q(xy, s[2], s[3]), B, geo, Hw, g_in) for s in sols]
    R, c, k, good = refine_many(np.array([t[0] for t in T]), np.array([s[2] for s in sols]), np.array([s[3] for s in sols]), xy, w, B, geo, hold_tilt=True, cycles=4)
    for m in _apart(R, [i for i in range(len(R)) if good[i]], most=20):
        ok, h, d = _match(R[m], geo.to_q(xy, c[m], k[m]), B, geo, 1.8 * geo.scale, 1.15)
        if ok.sum() >= 5:
            rms = np.sqrt((d[ok, :2]**2).sum(1).mean()) / geo.scale
            final.append((T[m][1] - 0.15 * ok.sum() * (rms / 1.8)**2, R[m], c[m], float(k[m]), int(ok.sum()), h, ok, float(rms)))
    if not final:
        return None
    sols = sorted(final, key=lambda s: -s[0])
    best = sols[0]
    rival = next((s for s in sols[1:] if np.degrees(np.arccos(np.clip((np.trace(best[1].T @ s[1]) - 1) / 2, -1, 1))) > 1.2), None)
    margin = best[0] - (rival[0] if rival else 0)
    # tilts that the spot positions cannot tell apart are kept for the intensities to decide
    alts = [dict(R=s[1], c=s[2], k=s[3], h=s[5][s[6]], xy=xy[s[6]], w=w[s[6]], dscore=s[0] - best[0])
            for s in sols[:14 if wide else 7] if s[0] > best[0] - max(3, (0.5 if wide else 0.06) * best[4])]
    _, R, c, k, n, h, ok, rms = best
    # probability that a random lattice orientation matches this many spots
    strong = np.clip(snr, 0, 20)
    frac = float((strong * ok).sum() / strong.sum())  # strong spots count more
    vol = np.pi * (1.8 * geo.scale)**2 * 2.1 * (geo.phi * r + geo.s0) / abs(np.linalg.det(B))
    logp = np.log10(max(bdtrc(n - 1, len(r), min(vol.mean(), 0.9)), 1e-300)) + np.log10(tried + 1)
    return dict(R=R, c=c, k=k, n=n, npeaks=len(xy), frac=frac, rms=rms, logp=float(logp), margin=margin, alts=alts,
                xy=xy[ok], h=h[ok], w=w[ok], score=best[0])


def acceptable(s, second=False):
    """Far from chance. A second crystal has had the pick of the leftovers, so ask more of it."""
    if not isinstance(s, dict):
        return False
    if s["n"] >= 25 and s["logp"] < -25 and s["frac"] > (0.45 if second else 0.25):
        return True
    if not second and s["n"] >= 10 and s["logp"] < -12 and s["frac"] > 0.45:
        return True
    return s["logp"] < (-12 if second else -10) and s["frac"] > (0.5 if second else 0.35) and s["n"] >= (15 if second else 12)


def strong(s):
    """No need to look further."""
    return acceptable(s) and s["logp"] < -20 and s["frac"] > 0.5


def better(a, b):
    """The more convincing of two solutions, also when they come from different spot lists."""
    if not a or not b:
        return a or b
    return a if (acceptable(a), -a["logp"]) >= (acceptable(b), -b["logp"]) else b


def swap_orientation(R, B):
    """Orientation that puts SWAP-reindexed reflections where the originals were (a = c cell)."""
    return R @ B @ np.linalg.inv(SWAP) @ np.linalg.inv(B)


def geometric_llr(s, Btrue, Bavg, geo):
    """RSS (in px^2) of the spot positions for the two settings with the true cell."""
    out = []
    for h, R in ((s["h"], s["R"]), (s["h"] @ SWAP.T, swap_orientation(s["R"], Bavg))):
        R, c, k = refine(R, s["c"], s["k"], s["xy"], s["w"], Btrue, geo, h=h, cycles=6, hold_tilt=True)
        d = (geo.to_q(s["xy"], c, k) - h @ (R @ Btrue).T)[:, :2] / geo.scale
        w = np.clip(s["w"], 0.35, 1.2)
        out.append((R, c, k, h, d, w))
    return out
