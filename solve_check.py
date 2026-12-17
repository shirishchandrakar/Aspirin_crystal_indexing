"""Charge flipping in P1 from a merged list, compared with the simulated structure (tests only)."""
import json, sys
import numpy as np
from aspirin_indexing.geometry import SWAP, asu, bmatrix
from simulate import intensities


def expand(h, I):
    ops = [np.diag(d) for d in ([1, 1, 1], [-1, 1, -1], [-1, -1, -1], [1, -1, 1])]
    H = np.concatenate([h @ o for o in ops]); V = np.tile(I, 4)
    u, i = np.unique(H, axis=0, return_index=True)
    return u, V[i]


def flip(h, F, shape, iters=400, seed=0, delta=1.1):
    rng = np.random.default_rng(seed)
    ix = tuple((h % shape).T)
    A = np.zeros(shape); A[ix] = F
    ph = np.angle(np.fft.fftn(rng.random(shape)))
    G = A * np.exp(1j * ph)
    known = np.zeros(shape, bool); known[ix] = True
    weak = known & (A < np.quantile(F, 0.2))
    for n in range(iters):
        rho = np.fft.ifftn(G).real
        sd = rho.std()
        rho = np.where(rho < delta * sd, -rho, rho)
        T = np.fft.fftn(rho)
        G = np.where(known, A * np.exp(1j * np.angle(T)), 0)
        G = np.where(weak, np.abs(T) * np.exp(1j * (np.angle(T) + np.pi / 2)), G)
        G[0, 0, 0] = T[0, 0, 0].real
    for n in range(10):
        rho = np.clip(np.fft.ifftn(G).real, 0, None)
        G = np.where(known, A * np.exp(1j * np.angle(np.fft.fftn(rho))), 0)
    return np.fft.ifftn(G).real


def map_cc(truth, h, I, runs=12):
    """Best correlation with the true map over origin and hand; also for the a/c-exchanged crystal."""
    T = json.load(open(truth)) if isinstance(truth, str) else truth
    cell, el, f = T["cell"], T["elements"], np.array(T["frac"])
    shape = np.array([32, 20, 32])
    q = np.linalg.norm(h @ bmatrix(cell).T, axis=1)
    k = (q < 1.2) & (I > 0)
    H, V = expand(asu(h[k]), I[k])
    q = np.linalg.norm(H @ bmatrix(cell).T, axis=1)
    e = np.sqrt(V)  # flatten the fall-off, which sharpens atoms
    edges = np.quantile(q, np.linspace(0, 1, 9)); b = np.clip(np.digitize(q, edges) - 1, 0, 7)
    e = e / np.interp(q, [q[b == i].mean() for i in range(8)], [np.sqrt((e[b == i]**2).mean()) for i in range(8)])
    out = []
    _, Ft = intensities(cell, el, f, H)
    full = []
    for P in (np.eye(3, dtype=int), SWAP):
        _, F = intensities(cell, el, f, H @ P.T)
        g = np.zeros(shape, complex); g[tuple((H % shape).T)] = F
        full.append(g)
    for s in range(runs):
        R = np.fft.fftn(flip(H, e, shape, seed=s)); R[0, 0, 0] = 0
        c = 0
        for g in full:
            for X in (R, np.conj(R)):
                cc = np.fft.ifftn(g * np.conj(X)).real * X.size / np.sqrt((np.abs(g)**2).sum() * (np.abs(X)**2).sum()) 
                c = max(c, cc.max())
        out.append(float(c))
    return out


if __name__ == "__main__":
    M = np.genfromtxt(sys.argv[2], delimiter=",", names=True)
    print(np.round(map_cc(sys.argv[1], np.column_stack([M["h"], M["k"], M["l"]]).astype(int), M["I"]), 3))
