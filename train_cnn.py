"""Train the backup spot finder on random crystals. Needs jax; the result runs with numpy alone."""
import sys, time
import numpy as np
from scipy import ndimage as ndi
from aspirin_indexing.preprocess import Frame, cross_mask
from aspirin_indexing.cnn import features, patches


def frame(rng, N=384):
    """Counts of a random lattice on a random background, and the true spot positions."""
    yy, xx = np.mgrid[:N, :N].astype(np.float32)
    c = N / 2 + rng.uniform(-40, 40, 2)
    r = np.hypot(xx - c[0], yy - c[1])
    im = rng.lognormal(0, 1) * np.exp(-r / rng.uniform(20, 90)) * rng.uniform(.5, 12) + rng.lognormal(-2, 1.2)
    if rng.random() < .5:  # rings of the support film
        for q in rng.uniform(50, 180, 2):
            im += im.mean() * rng.uniform(.2, 2) * np.exp(-((r - q) / rng.uniform(8, 25))**2)
    if rng.random() < .3:  # streaks of the beam
        t = np.arctan2(yy - c[1], xx - c[0]) - rng.uniform(0, 3)
        im += rng.uniform(1, 15) * np.exp(-r / 25) * np.exp(-(np.sin(2 * t) / .2)**2)
    im += rng.uniform(200, 5000) * np.exp(-r**2 / (2 * rng.uniform(1.5, 4)**2))
    P = np.zeros((0, 2))
    if rng.random() < .85:
        a, b, g = rng.uniform(9, 40), rng.uniform(9, 40), np.radians(rng.uniform(60, 120))
        t = rng.uniform(0, 2 * np.pi)
        A = np.array([[a * np.cos(t), a * np.sin(t)], [b * np.cos(t + g), b * np.sin(t + g)]])
        h = np.stack(np.meshgrid(np.arange(-40, 41), np.arange(-40, 41)), -1).reshape(-1, 2)
        P = h @ A + rng.normal(0, .3, (len(h), 2))
        d = np.hypot(*P.T)
        band = np.abs(np.sin(d / rng.uniform(15, 60) + rng.uniform(0, 6))) > rng.uniform(0, .7)
        k = (d > 12) & band
        P, d = P[k], d[k]
        I = rng.exponential(1, len(P)) * rng.lognormal(3.2, .9) * np.exp(-(d / rng.uniform(80, 260))**2)
        P = P + c
        k = ((P > 10) & (P < N - 10)).all(1) & (I > 1)
        P, I = P[k], I[k]
        s1, s2, o = rng.uniform(.8, 2.0), rng.uniform(.8, 2.0), rng.uniform(0, np.pi)
        for (x, y), v in zip(P, I):
            i, j = int(x), int(y)
            w = slice(j - 8, j + 9), slice(i - 8, i + 9)
            u, q = xx[w] - x, yy[w] - y
            im[w] += v / (2 * np.pi * s1 * s2) * np.exp(-.5 * (((u * np.cos(o) + q * np.sin(o)) / s1)**2 + ((q * np.cos(o) - u * np.sin(o)) / s2)**2))
        seen = I > 4 + 2.5 * np.sqrt(29 * ndi.map_coordinates(ndi.gaussian_filter(im, 8), P.T[::-1], order=1))
        P = np.column_stack([P, seen])
    gain = rng.choice([1, 1, 3, 8, 12])
    im = gain * rng.poisson(im).astype(np.float32)
    if rng.random() < .5:
        im = ndi.gaussian_filter(im, rng.uniform(.3, .6))
    im[tuple(rng.integers(0, N, (2, 20)))] *= 5
    return im, P


def batch(seed, n=60):
    rng, X, Y = np.random.default_rng(seed), [], []
    for _ in range(n):
        im, P = frame(rng)
        F = Frame(im)
        f = F.filtered()
        y, x = np.nonzero((f > 2.8) & (f >= ndi.maximum_filter(f, 5)))
        k = np.hypot(x - F.centre[0], y - F.centre[1]) > 10
        y, x = y[k], x[k]
        if not len(y):
            continue
        d = np.hypot(x[:, None] - P[:, 0], y[:, None] - P[:, 1]) if len(P) else np.full((len(x), 1), 99.)
        j, m = d.argmin(1), d.min(1)
        lab = np.where(m < 2.0, 1, 0)
        sure = (lab == 0) & (m > 4) | (lab == 1) & (P[j, 2] > 0 if len(P) else False)
        i = np.nonzero(sure)[0]
        pos, neg = i[lab[i] == 1], i[lab[i] == 0]
        neg = rng.permutation(neg)[:max(60, len(pos))]
        i = np.concatenate([pos, neg])
        z = np.clip((F.im - F.bg) / F.sd, -5, 200)
        X.append(features(patches(z, y[i], x[i]))); Y.append(lab[i])
    return np.concatenate(X), np.concatenate(Y).astype(np.float32)


if __name__ == "__main__":
    import jax, jax.numpy as jnp
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(2) as p:
        D = p.map(batch, range(int(sys.argv[1]) if len(sys.argv) > 1 else 30))
    X, Y = np.concatenate([d[0] for d in D[1:]]), np.concatenate([d[1] for d in D[1:]])
    Xv, Yv = D[0]
    print(X.shape, Y.mean(), f"{time.time() - t0:.0f} s")
    rng = np.random.default_rng(0)
    g = lambda *s: jnp.array(rng.normal(size=s) * np.sqrt(2 / np.prod(s[:-1])), jnp.float32)
    q = dict(w1=g(3, 3, 2, 12), b1=jnp.zeros(12), w2=g(3, 3, 12, 20), b2=jnp.zeros(20), w3=g(3, 3, 20, 24), b3=jnp.zeros(24), w4=g(4 * 4 * 24, 32), b4=jnp.zeros(32), w5=g(32, 1), b5=jnp.zeros(1))

    def net(q, x):
        for i, s in ((1, 1), (2, 2), (3, 1)):
            x = jax.nn.relu(jax.lax.conv_general_dilated(x, q[f"w{i}"], (s, s), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")) + q[f"b{i}"])
        return (jax.nn.relu(x.reshape(len(x), -1) @ q["w4"] + q["b4"]) @ q["w5"] + q["b5"])[:, 0]

    loss = lambda q, x, y: jnp.mean(jnp.logaddexp(0, net(q, x)) - y * net(q, x)) + 1e-5 * sum((v**2).sum() for v in q.values())

    @jax.jit
    def step(q, m, v, x, y, t, lr):
        G = jax.grad(loss)(q, x, y)
        m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, G)
        v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, G)
        return jax.tree.map(lambda a, b, c: a - lr * (b / (1 - .9**t)) / (jnp.sqrt(c / (1 - .999**t)) + 1e-8), q, m, v), m, v

    m = jax.tree.map(jnp.zeros_like, q); v = m; t = 0
    E = 14
    for e in range(E):
        o = rng.permutation(len(X))
        for i in range(0, len(o) - 256, 256):
            j = o[i:i + 256]; t += 1
            x = X[j]
            if rng.random() < .5: x = x[:, ::-1]
            if rng.random() < .5: x = np.swapaxes(x, 1, 2)
            q, m, v = step(q, m, v, x, Y[j], t, 2e-3 * (1 - e / E) + 1e-5)
        p = np.asarray(net(q, Xv)) > 0
        print(e, f"unseen frames: {100 * (p == Yv).mean():.1f} % right, spots found {100 * p[Yv == 1].mean():.1f} %, noise taken for spots {100 * p[Yv == 0].mean():.1f} %  {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed("aspirin_indexing/profiles/spot_cnn.npz", **{k: np.asarray(a, np.float32) for k, a in q.items()})
    from aspirin_indexing.cnn import Net
    print("numpy and jax agree to", np.abs(Net().prob(Xv[:500]) - np.asarray(jax.nn.sigmoid(net(q, Xv[:500])))).max())
