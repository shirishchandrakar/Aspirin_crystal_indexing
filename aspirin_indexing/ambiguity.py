"""Choosing a consistent a/c setting for every frame.

Two sources of evidence, neither of which uses atoms or a space group:
  geometry    - tiny position differences between the settings (weak in one frame)
  intensities - frames in the same setting must agree on common reflections
                (Brehm & Diederichs 2014, Acta Cryst. D70, 101-109)
Intensities tie the frames together; the summed geometry names which axis is a.
"""
import numpy as np
from .geometry import asu, SWAP


def _normalise(I, sig, q):
    """Resolution-flattened amplitudes with zero mean within the frame."""
    a = np.sqrt(np.clip(I, 0, None))
    o = np.argsort(q)
    e = np.empty_like(a)
    for b in np.array_split(o, max(3, len(o) // 30)):
        e[b] = a[b] / max(a[b].mean(), 1e-9)
    return np.clip(e, 0, 4) - np.clip(e, 0, 4).mean()


def build_tables(obs):
    """obs: list of dict(h, I, sig, q). Returns value and mask arrays for both settings."""
    keys, rows = {}, []
    for o in obs:
        e = _normalise(o["I"], o["sig"], o["q"])
        row = []
        for h in (asu(o["h"]), asu(o["h"] @ SWAP.T)):
            d = {}
            for t, v in zip(map(tuple, h), e):
                d.setdefault(keys.setdefault(t, len(keys)), []).append(v)
            row.append(d)
        rows.append(row)
    X = np.zeros((2, len(obs), len(keys)), np.float32)
    M = np.zeros_like(X)
    for i, row in enumerate(rows):
        for s, d in enumerate(row):
            j = list(d)
            X[s, i, j] = [np.mean(v) for v in d.values()]
            M[s, i, j] = 1
    return X, M


def _pair_cc(X1, M1, X2, M2):
    n = M1 @ M2.T
    sx, sy = X1 @ M2.T, M1 @ X2.T
    sxx, syy = (X1**2) @ M2.T, M1 @ (X2**2).T
    nn = np.maximum(n, 1)
    v = (sxx - sx**2 / nn) * (syy - sy**2 / nn)
    return np.where(v > 1e-9, (X1 @ X2.T - sx * sy / nn) / np.sqrt(np.maximum(v, 1e-9)), 0), n


def solve(obs, llr_geo, use_intensity=True, rounds=40):
    """llr_geo[i] > 0 favours the setting the frame was indexed in. Returns flip flags,
    the combined log-likelihood ratio for the chosen setting, and diagnostics."""
    L = np.asarray(llr_geo, float)
    n = len(L)
    if not use_intensity:
        return L < 0, np.abs(L), dict(mode="geometry")
    X, M = build_tables(obs)
    ccs, ns = _pair_cc(X[0], M[0], X[0], M[0])
    ccx, nx = _pair_cc(X[0], M[0], X[1], M[1])
    z = lambda c, m: np.arctanh(np.clip(c, -0.95, 0.95)) * np.sqrt(np.clip(m - 3, 0, None))
    W = z(ccs, ns) - z(ccx, nx)
    np.fill_diagonal(W, 0)
    ev, V = np.linalg.eigh((W + W.T) / 2)
    starts = [np.sign(V[:, -1]), np.sign(V[:, -2]), np.where(L >= 0, 1.0, -1.0)]

    Lc = np.clip(L, -5, 5)

    def support(s):
        """For each frame and each setting: log-likelihood gain of its intensities given the
        mean of all other frames, and how many other frames back that mean."""
        A, Am = np.where(s[:, None] > 0, X[0], X[1]), np.where(s[:, None] > 0, M[0], M[1])
        S, N = A.sum(0), Am.sum(0)
        fit, back = np.zeros((2, n)), np.zeros((2, n))
        for t in (0, 1):
            m = (N - Am) * M[t] > 0
            ref = (S - A) / np.maximum(N - Am, 1)
            wt = m * (N - Am) / (N - Am + 2)  # references seen more often count more
            sw = wt.sum(1) + 1e-9
            mx, my = (wt * X[t]).sum(1) / sw, (wt * ref).sum(1) / sw
            dx, dy = X[t] - mx[:, None], ref - my[:, None]
            cc = (wt * dx * dy).sum(1) / np.sqrt((wt * dx**2).sum(1) * (wt * dy**2).sum(1) + 1e-9)
            fit[t] = -0.5 * m.sum(1) * np.log(1 - np.clip(cc, 0, 0.99)**2)
            back[t] = ((N - Am) * M[t]).sum(1) / np.maximum(M[t].sum(1), 1)
        return fit, back

    def quality(s, fit):
        return float(np.where(s > 0, fit[0], fit[1]).sum() + abs((s * Lc).sum()))

    def settle(s):
        s = np.where(s == 0, 1, s)
        for _ in range(rounds):
            fit, back = support(s)
            # the geometry takes part under whichever global label it prefers
            g = Lc if (s * Lc).sum() >= 0 else -Lc
            new = np.where(fit[0] - fit[1] + g >= 0, 1, -1)
            if (new == s).all():
                break
            s = new
        return s, *support(s)

    def polish(s):
        s, fit, back = settle(s)
        # A minority of frames can agree among themselves in the wrong setting, in a region the
        # other frames hardly cover. No single flip helps, so flip such a group together and
        # keep the move only if the likelihood of the whole set rises.
        for _ in range(6):
            own, alt = np.where(s > 0, 0, 1), np.where(s > 0, 1, 0)
            i = np.arange(n)
            moved = False
            for ratio in (1.2, 2.0, 4.0):
                c = (fit[alt, i] > 4) & (back[alt, i] > ratio * back[own, i])
                if not c.any() or c.all():
                    continue
                trial = settle(np.where(c, -s, s))
                if quality(trial[0], trial[1]) > quality(s, fit) + 1:
                    (s, fit, back), moved = trial, True
                    break
            if not moved:
                break
        return s, fit[0] - fit[1], quality(s, fit)

    s, lo, _ = max((polish(s) for s in starts), key=lambda r: r[2])
    # one global sign, from the metric alone
    G = float((s * np.clip(L, -8, 8)).sum())
    zg = G / np.sqrt((np.clip(L, -8, 8)**2).sum() + 1e-9)
    if G < 0:
        s, lo = -s, -lo
    tot = lo + np.clip(L, -8, 8)
    s = np.where(tot >= 0, 1, -1)
    return s < 0, np.abs(tot), dict(mode="intensity+geometry", global_label_z=abs(zg), global_llr=abs(G),
                                    llr_intensity=lo, eig_ratio=float(ev[-1] / max(ev[-2], 1e-9)))


def choose_tilts(alts, flip, anchor, rounds=4):
    """alts[i]: list of dict(obs, llr, dscore), all geometrically acceptable for frame i.
    Picks, for every frame, the tilt and setting that agree best with the other frames."""
    keys = {}
    tab = []
    for fr in alts:
        row = []
        for a in fr:
            o = a["obs"]
            e = _normalise(o["I"], o["sig"], o["q"])
            two = []
            for h in (asu(o["h"]), asu(o["h"] @ SWAP.T)):
                j = np.array([keys.setdefault(t, len(keys)) for t in map(tuple, h)], int)
                u, inv = np.unique(j, return_inverse=True)
                two.append((u, np.bincount(inv, e) / np.bincount(inv)))
            row.append(two)
        tab.append(row)
    pick = [(0, int(f)) for f in flip]
    S, N = np.zeros(len(keys)), np.zeros(len(keys))
    member = np.array(anchor, bool)
    if member.sum() < 0.25 * len(alts):
        member[:] = True
    for i in np.nonzero(member)[0]:
        j, e = tab[i][0][pick[i][1]]
        S[j] += e; N[j] += 1
    for _ in range(rounds):
        changed = 0
        g = sum((1 - 2 * p[1]) * np.clip(a[p[0]]["llr"], -5, 5) for a, p in zip(alts, pick))
        g = 1 if g >= 0 else -1
        for i, fr in enumerate(alts):
            if member[i]:
                j, e = tab[i][pick[i][0]][pick[i][1]]
                S[j] -= e; N[j] -= 1
            best = (-np.inf, pick[i])
            for a, two in enumerate(tab[i]):
                for t, (j, e) in enumerate(two):
                    n = N[j]
                    m = n > 0
                    fit = 0.0
                    if m.sum() > 5:
                        wt = n[m] / (n[m] + 2)
                        x, y = e[m], S[j][m] / n[m]
                        x, y = x - np.average(x, weights=wt), y - np.average(y, weights=wt)
                        cc = (wt * x * y).sum() / np.sqrt((wt * x * x).sum() * (wt * y * y).sum() + 1e-9)
                        fit = -0.5 * m.sum() * np.log(1 - np.clip(cc, 0, 0.99)**2)
                    v = fit + g * (1 - 2 * t) * np.clip(fr[a]["llr"], -5, 5) + fr[a]["dscore"]
                    if v > best[0]:
                        best = (v, (a, t))
            changed += best[1] != pick[i]
            pick[i] = best[1]
            member[i] = True
            j, e = tab[i][pick[i][0]][pick[i][1]]
            S[j] += e; N[j] += 1
        if not changed:
            break
    return [p[0] for p in pick]
