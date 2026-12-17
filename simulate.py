"""Synthetic serial precession-ED frames with known answers, for testing only.

An aspirin molecule (RDKit geometry) is packed in P21/c with the challenge cell. The packing
is NOT that of real aspirin. The indexer never sees this file's structure."""
import argparse, json, os
import numpy as np, tifffile
from aspirin_indexing.geometry import bmatrix, electron_wavelength, hkl_list

# Doyle-Turner-like 4-Gaussian electron scattering factors (a, b) for C, H, O; s = q/2
FE = {"C": ([0.731, 1.195, 0.456, 0.125], [36.995, 11.297, 2.814, 0.346]),
      "H": ([0.202, 0.244, 0.082, 0.0], [30.868, 8.544, 1.273, 1.0]),
      "O": ([0.455, 0.917, 0.472, 0.138], [23.780, 7.622, 2.144, 0.296])}


def structure(cell, seed=3, trials=4000):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    AllChem.EmbedMolecule(m, randomSeed=7); AllChem.MMFFOptimizeMolecule(m)
    X = m.GetConformer().GetPositions(); X -= X.mean(0)
    el = [a.GetSymbol() for a in m.GetAtoms()]
    heavy = np.array([e != "H" for e in el])
    A = np.linalg.inv(bmatrix(cell)).T
    rng = np.random.default_rng(seed)
    best = (-1, None)
    T = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)
    for _ in range(trials):
        Q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))
        f = (X @ Q.T) @ np.linalg.inv(A).T + rng.random(3)
        S = [f, np.column_stack([-f[:, 0], f[:, 1] + .5, .5 - f[:, 2]]), -f, np.column_stack([f[:, 0], .5 - f[:, 1], f[:, 2] + .5])]
        d = 9
        for n, g in enumerate(S):
            D = (g[heavy][None, :, None] - f[heavy][:, None, None] + T[None, None])
            if n:
                D = D - np.round((g.mean(0) - f.mean(0)))
            r = np.linalg.norm(D @ A.T, axis=-1)
            if n == 0:
                r = r[:, :, (T != 0).any(1)]
            d = min(d, r.min())
        if d > best[0]:
            best = (d, f)
    return el, best[1], best[0]


def intensities(cell, el, f, h, U=0.045):
    q = np.linalg.norm(h @ bmatrix(cell).T, axis=1)
    F = np.zeros(len(h), complex)
    S = [f, np.column_stack([-f[:, 0], f[:, 1] + .5, .5 - f[:, 2]]), -f, np.column_stack([f[:, 0], .5 - f[:, 1], f[:, 2] + .5])]
    for e in "CHO":
        a, b = FE[e]
        fe = sum(x * np.exp(-y * q**2 / 4) for x, y in zip(a, b)) * np.exp(-2 * np.pi**2 * U * q**2)
        j = [i for i, t in enumerate(el) if t == e]
        for g in S:
            F += fe * np.exp(2j * np.pi * h @ g[j].T).sum(1)
    return np.abs(F)**2, F


def frames(out, n=664, seed=11, N=512, cell=(11.429, 6.597, 11.395, 90, 95.75, 90), scale=0.00583, kv=200, prec=1.0,
           ellip=0.006, cal=1.006, dyn=0.35, good=0.5, flux=1.0, jitter=0.0, cubic=0.0, texture=None, gap=0.0, gain=1.0, drift=2.5, halo=9.0, floor=1.2, stretch=0.0, empties=False):
    os.makedirs(os.path.join(out, "raw"), exist_ok=True)
    rng = np.random.default_rng(seed)
    el, f, dmin = structure(cell)
    tc = (cell[0] * 1.0004, cell[1] * .9997, cell[2] * 1.0002, 90, cell[4] + .03, 90)  # real crystals are not the CIF
    B = bmatrix(tc)
    H, q = hkl_list(B, 1.42)
    I0, F = intensities(cell, el, f, H)
    I0 = I0 / I0.mean()
    lam, phi = electron_wavelength(kv), np.radians(prec)
    az = rng.random() * np.pi
    E = ellip / 2 * np.array([[np.cos(2*az), np.sin(2*az)], [np.sin(2*az), -np.cos(2*az)]])
    Ei = np.linalg.inv(np.eye(2) + E)
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    yy, xx = np.mgrid[:N, :N]
    hot = rng.integers(0, N, (25, 2))
    truth = []
    for i in range(n):
        u = rng.random()
        kind = "good" if u < good else ("double" if u < good + .08 else ("weak" if u < good + .25 else "blank"))
        c = np.array([N / 2, N / 2]) + rng.normal(0, drift, 2)
        k = cal * (1 + rng.normal(0, .0015))
        im = np.zeros((N, N))
        r = np.hypot(xx - c[0], yy - c[1])
        im += halo * np.exp(-r / 45) + floor + 6e4 * np.exp(-r**2 / (2 * 2.0**2))
        if kind == "blank" and empties:  # half support film with its rings, half hole or grid with streaks and a disc
            kind = "amorphous" if rng.random() < .6 else "background"
            im = 6e4 * np.exp(-r**2 / (2 * 2.0**2)) + floor * .4
            th = np.arctan2(yy - c[1], xx - c[0])
            if kind == "amorphous":
                A = rng.lognormal(0, .35)
                im += A * (halo * np.exp(-r / 22) + halo * .12 * np.exp(-((r - 88) / 22)**2) + halo * .06 * np.exp(-((r - 150) / 14)**2) + halo * .06 * np.exp(-r / 80))
                if rng.random() < .3:  # grid shadow on one side
                    im *= np.where(np.cos(th - rng.uniform(0, 6)) > .5, .6, 1)
            else:
                a0 = rng.uniform(0, 6)
                im += halo * np.exp(-r / 22) * (.15 + np.exp(-((np.sin(2 * (th - a0))) / .25)**2)) + halo * .01 * np.exp(-r / 60)
                if rng.random() < .7:
                    u2 = c + rng.uniform(70, 170) * np.array([np.cos(a0), np.sin(a0)])
                    im += halo * .05 * (np.hypot(xx - u2[0], yy - u2[1]) < 45)
        Rs = []
        for m in range({"good": 1, "double": 2, "weak": 1}.get(kind, 0)):
            Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            R = Q * np.sign(np.linalg.det(Q))
            if texture is not None:  # plates lying on (100): a* within ~texture degrees of the beam
                as_ = B[:, 0] / np.linalg.norm(B[:, 0])
                tl = np.radians(abs(rng.normal(0, texture)))
                z0 = np.array([np.sin(tl), 0, np.cos(tl)])
                x1 = np.cross([0, 1., 0], as_); x1 /= np.linalg.norm(x1)
                F1 = np.column_stack([x1, np.cross(as_, x1), as_])
                y2 = np.array([0, 1., 0]); F2 = np.column_stack([np.cross(y2, z0), y2, z0])
                rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                R = rz(rng.random() * 2 * np.pi) @ F2 @ rz(rng.random() * 2 * np.pi) @ F1.T
            Rs.append(R)
            g = H @ (R @ B).T
            rho = np.hypot(g[:, 0], g[:, 1])
            s = g[:, 2] + lam * (g**2).sum(1) / 2
            j = np.nonzero(np.abs(s) < phi * rho + .02)[0]
            s0 = rng.uniform(.0012, .003)  # shape function plus mosaic spread
            ang = np.arctan2(g[j, 1], g[j, 0])
            sv = s[j, None] + phi * rho[j, None] * np.cos(t - ang[:, None])
            p = np.exp(-.5 * (sv / s0)**2).mean(1)
            I = I0[j] * p * np.exp(dyn * rng.normal(size=len(j)))
            I = I / (1 + .25 * I / np.percentile(I, 99))  # crude saturation of strong beams
            A = flux * rng.lognormal(np.log(5200 if kind != "weak" else 260), .5)
            I = I * A * np.exp(-rng.uniform(0, 1.0) * q[j]**2)
            xy = g[j, :2] @ Ei.T / (scale * k)
            rr = (xy**2).sum(1, keepdims=True) / (N / 2)**2
            xy = xy * (1 + cubic * rr) + .5 * cubic * rr * xy[:, ::-1] * [1, -1] + c  # barrel and spiral
            xy = xy + rng.normal(0, jitter, xy.shape)
            if stretch:  # the pattern stretches as the beam wanders, as in the real frames
                u, v = (c - N / 2) / 50
                S = stretch * np.array([[-.008*u + .006*v + .033*u*u + .012*u*v + .013*v*v, .004*u + .005*u*u + .014*u*v], [0, -.002*u + .013*v + .022*u*u + .014*u*v + .025*v*v]])
                S[1, 0] = S[0, 1]
                xy = (xy - c) @ (np.eye(2) + S).T + c
            if gap:  # quad of four chips read out as 512 x 512: the cross between them is squeezed out
                xy = np.where(np.abs(xy - N / 2) > gap / 2, xy - np.sign(xy - N / 2) * gap / 2, N / 2)
            sp = rng.uniform(1.0, 1.4)
            for (x, y), v in zip(xy[I > .3], I[I > .3]):
                a, b = int(round(x)), int(round(y))
                if 8 <= a < N - 8 and 8 <= b < N - 8:
                    w = slice(b - 7, b + 8), slice(a - 7, a + 8)
                    im[w] += v / (2 * np.pi * sp**2) * np.exp(-((xx[w] - x)**2 + (yy[w] - y)**2) / (2 * sp**2))
        if gap:  # the border pixels are larger and count more
            m = slice(N // 2 - 1, N // 2 + 1)
            im[m] *= 1 + gap / 2
            im[:, m] *= 1 + gap / 2
        im = gain * rng.poisson(np.clip(im, 0, 6e4) / gain).astype(np.float32) + (rng.normal(0, .6, (N, N)).astype(np.float32) if gain == 1 else 0)
        im[hot[:, 0], hot[:, 1]] = 900
        name = f"{i:05d}_sim.tiff"
        tifffile.imwrite(os.path.join(out, "raw", name), np.clip(np.rint(im + (5 if gain == 1 else 0)), 0, None).astype(np.uint32))
        truth.append(dict(file=name, kind=kind, R=[x.ravel().tolist() for x in Rs], c=c.tolist()))
    asuI = {tuple(map(int, a)): float(b) for a, b in zip(H, I0)}
    json.dump(dict(frames=truth, cell=cell, min_contact=dmin, ellip=ellip, cal=cal, gap=gap, elements=el, frac=f.tolist(),
                   I=[[*a, b] for a, b in asuI.items()]), open(os.path.join(out, "truth.json"), "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out"); p.add_argument("-n", type=int, default=664); p.add_argument("--seed", type=int, default=11)
    p.add_argument("--dyn", type=float, default=.35); p.add_argument("--flux", type=float, default=1.0)
    p.add_argument("--jitter", type=float, default=0., help="extra random spot displacement, px")
    p.add_argument("--cubic", type=float, default=0., help="barrel/spiral distortion at the detector edge (fraction)")
    p.add_argument("--gap", type=float, default=0., help="width in px of the cross missing between detector chips")
    p.add_argument("--gain", type=float, default=1., help="counts per detected electron; above 1 the noise is sparse and spiky")
    p.add_argument("--drift", type=float, default=2.5, help="scatter of the beam centre between frames, px")
    p.add_argument("--halo", type=float, default=9.)
    p.add_argument("--floor", type=float, default=1.2)
    p.add_argument("--stretch", type=float, default=0., help="1: stretch with beam position as found in the real frames")
    p.add_argument("--texture", type=float, help="plates: spread of a* about the beam, degrees")
    p.add_argument("--empties", action="store_true", help="empty frames look like support film or holes, as in the real data")
    a = p.parse_args()
    frames(a.out, a.n, a.seed, dyn=a.dyn, flux=a.flux, jitter=a.jitter, cubic=a.cubic, texture=a.texture, gap=a.gap, gain=a.gain, drift=a.drift, halo=a.halo, floor=a.floor, stretch=a.stretch, empties=a.empties)
