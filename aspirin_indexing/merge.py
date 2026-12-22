"""Scaling, merging in 2/m (the lattice symmetry) and SHELX output."""
import numpy as np
from .geometry import asu


def merge(obs, rounds=6, zcut=4.0):
    """obs: list of dict(h, I, sig, q) in final indexing."""
    h = np.concatenate([asu(o["h"]) for o in obs])
    f = np.concatenate([np.full(len(o["I"]), i) for i, o in enumerate(obs)])
    I, sig, q = (np.concatenate([o[k] for o in obs]) for k in ("I", "sig", "q"))
    u, inv = np.unique(h, axis=0, return_inverse=True)
    inv = inv.ravel()
    nf = len(obs)
    k = np.array([1 / max(np.mean(np.clip(o["I"], 0, None)), 1e-9) for o in obs])
    b = np.zeros(nf)
    keep = np.ones(len(I), bool)
    for r in range(rounds):
        sc = k[f] * np.exp(b[f] * q**2)
        Y, S = I * sc, sig * sc
        # errors from the current mean, not from the observation: weighting by the observation
        # itself favours low outliers and biases strong reflections down
        mod = m[inv] if r else np.full(len(Y), Y.mean())
        w = keep / (S**2 + (0.3 * np.maximum(mod, 0))**2 + (0.03 * np.mean(np.clip(Y, 0, None)))**2)
        sw = np.bincount(inv, w, len(u)) + 1e-30
        m = np.bincount(inv, w * Y, len(u)) / sw
        # robust spread for outlier rejection
        res = np.abs(Y - m[inv])
        med = np.median(res / np.sqrt(S**2 + (0.3 * np.abs(m[inv]))**2 + 1e-12))
        keep = res < zcut * 1.4826 * med * np.sqrt(S**2 + (0.3 * np.abs(m[inv]))**2 + 1e-12)
        if r == rounds - 1:
            break
        for i in range(nf):  # k and B per frame: regress I on the mean within resolution bins
            j = np.nonzero((f == i) & keep & (m[inv] > 0))[0]
            if len(j) < 12:
                continue
            j = j[np.argsort(q[j])]
            x, y, ww = [], [], []
            for t in np.array_split(j, min(6, len(j) // 12 + 1)):
                mm = np.maximum(m[inv[t]], 0)
                w0 = 1 / (sig[t]**2 * k[i]**2 * np.exp(2 * b[i] * q[t]**2) + (0.3 * mm)**2 + 1e-12)
                g = (w0 * mm * I[t]).sum() / (w0 * mm**2).sum()
                e = 1 / np.sqrt((w0 * mm**2).sum()) / k[i]
                if g > 2 * e:
                    x.append(np.mean(q[t]**2)); y.append(-np.log(g)); ww.append(min(g / e, 10))
            if len(x) == 0:
                continue
            x, y, ww = map(np.array, (x, y, ww))
            # weak prior keeps B near the average where the frame cannot tell
            A = np.vstack([np.column_stack([np.ones(len(x)), x]) * ww[:, None], [0, 1.5]])
            p = np.linalg.lstsq(A, np.append(y * ww, 0), rcond=None)[0]
            k[i], b[i] = np.exp(p[0]), np.clip(p[1], -5, 5)
        k /= np.exp(np.mean(np.log(k)))
        b -= np.median(b)
    n = np.bincount(inv, keep, len(u))
    var = np.bincount(inv, w * (Y - m[inv])**2, len(u)) / sw
    se = np.sqrt(np.maximum(var / np.maximum(n - 1, 1), 1 / sw))
    # CC1/2 from two random halves of the frames
    half = np.random.default_rng(1).permutation(nf) % 2
    H = []
    for t in (0, 1):
        ww = w * (half[f] == t)
        s2 = np.bincount(inv, ww, len(u))
        H.append(np.where(s2 > 0, np.bincount(inv, ww * Y, len(u)) / np.maximum(s2, 1e-30), np.nan))
    ok = np.isfinite(H[0]) & np.isfinite(H[1])
    cc = float(np.corrcoef(H[0][ok], H[1][ok])[0, 1]) if ok.sum() > 5 else float("nan")
    rm = n > 1
    rmerge = float(np.sum((keep * np.abs(Y - m[inv]))[rm[inv]]) / np.sum((keep * np.abs(Y))[rm[inv]]))
    g = n > 0
    # a reflection seen once or twice and far too strong for its resolution is an artefact
    qq = np.bincount(inv, q, len(u)) / np.bincount(inv, minlength=len(u))
    o = np.nonzero(g)[0][np.argsort(qq[g])]
    for t in np.array_split(o, max(1, len(o) // 120)):
        typical = np.median(m[t]) / 0.6  # a robust stand-in for the mean of a Wilson distribution
        g[t[((n[t] <= 2) & (m[t] > 10 * typical)) | ((n[t] <= 4) & (m[t] > 25 * typical))]] = False
    return dict(h=u[g], I=m[g], sig=se[g], n=n[g].astype(int), cc_half=cc, rmerge=rmerge, scale=k, b=b)


def agreement(obs, use):
    """Correlation of each crystal's amplitudes with the mean of the other crystals in use."""
    from .ambiguity import _normalise
    h = np.concatenate([asu(o["h"]) for o in obs])
    _, inv = np.unique(h, axis=0, return_inverse=True)
    inv = inv.ravel()
    cut = np.cumsum([0] + [len(o["I"]) for o in obs])
    e = np.concatenate([_normalise(o["I"], o["sig"], o["q"]) for o in obs])
    S, N = np.zeros(inv.max() + 1), np.zeros(inv.max() + 1)
    for i in np.nonzero(use)[0]:
        t = slice(cut[i], cut[i + 1]); np.add.at(S, inv[t], e[t]); np.add.at(N, inv[t], 1)
    cc, n = np.zeros(len(obs)), np.zeros(len(obs), int)
    for i in range(len(obs)):
        j = inv[cut[i]:cut[i + 1]]; x = e[cut[i]:cut[i + 1]]
        s, m = S[j] - x * use[i], N[j] - use[i]
        k = m > 0.5
        n[i] = k.sum()
        if n[i] > 5:
            a, b = x[k], s[k] / m[k]
            cc[i] = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0
    return np.nan_to_num(cc), n


def disagreeing(cc, n, use):
    ok = use & (n >= 25)
    if ok.sum() < 20:
        return np.zeros(len(cc), bool)
    med = np.median(cc[ok])
    mad = 1.4826 * np.median(np.abs(cc[ok] - med))
    return ok & (cc < min(med - 3 * mad, 0.6 * med))


def absences(M, dcut=1.0):
    """Mean intensity of h0l classes relative to all reflections. For the user's check only."""
    h, I = M["h"], M["I"]
    e = I / np.maximum(1e-9, np.mean(np.clip(I, 0, None)))
    z = h[:, 1] == 0
    f = lambda k: float(np.mean(e[k])) if k.sum() >= 5 else None
    odd = lambda x: x % 2 == 1
    return dict(h0l_l_odd=f(z & odd(h[:, 2])), h0l_h_odd_l_even=f(z & odd(h[:, 0]) & ~odd(h[:, 2])),
                h0l_both_even=f(z & ~odd(h[:, 0]) & ~odd(h[:, 2])))


def write_shelx(path, h, I, sig):
    f = 9999.0 / max(np.max(np.abs(I)), 1e-9)
    with open(path, "w") as fh:
        for (a, b, c), i, s in zip(h, I * f, np.maximum(sig * f, 0.01)):
            fh.write(f"{a:4d}{b:4d}{c:4d}{i:8.2f}{min(s, 9999):8.2f}{1:4d}\n")
        fh.write("   0   0   0    0.00    0.00   0\n")
