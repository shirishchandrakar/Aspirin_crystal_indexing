"""Cell algebra. Reciprocal vectors are in 1/Angstrom, z is along the beam."""
import numpy as np

# Reindexing that exchanges a and c (proper: det = +1).
SWAP = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])


def bmatrix(cell):
    """Columns are a*, b*, c* in a Cartesian frame (a along x, b in the xy plane)."""
    a, b, c, al, be, ga = cell
    al, be, ga = np.radians([al, be, ga])
    cx, cy = np.cos(be), (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    A = np.array([[a, b * np.cos(ga), c * cx],
                  [0, b * np.sin(ga), c * cy],
                  [0, 0, c * np.sqrt(1 - cx**2 - cy**2)]])
    return np.linalg.inv(A).T


def ambiguous(cell):
    """True when a and c are so alike that exchanging them is a real question."""
    return abs(cell[0] / cell[2] - 1) < 0.02


def average_cell(cell):
    """Cell with a and c replaced by their geometric mean: blind to the ambiguity."""
    if not ambiguous(cell):
        return tuple(cell)
    a, b, c, al, be, ga = cell
    m = np.sqrt(a * c)
    return (m, b, m, al, be, ga)


def electron_wavelength(kv):
    v = kv * 1e3
    return 12.2643 / np.sqrt(v * (1 + 0.978476e-6 * v))


def rotvec(w):
    w = np.asarray(w, float)
    t = np.linalg.norm(w)
    if t < 1e-12:
        return np.eye(3)
    k = w / t
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def hkl_list(B, qmax):
    Binv = np.linalg.inv(B)
    lim = np.ceil(qmax * np.linalg.norm(Binv, axis=1)).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-n, n + 1) for n in lim], indexing="ij"), -1).reshape(-1, 3)
    q = np.linalg.norm(g @ B.T, axis=1)
    k = (q > 1e-6) & (q <= qmax)
    return g[k], q[k]


def asu(h):
    """Map to the asymmetric unit of 2/m (b unique), the holohedry of a monoclinic lattice."""
    h = np.array(h, int)
    h[:, 1] = np.abs(h[:, 1])
    flip = (h[:, 2] < 0) | ((h[:, 2] == 0) & (h[:, 0] < 0))
    h[flip, 0] *= -1
    h[flip, 2] *= -1
    return h
