"""Check against a known structure. Used only after the reflection list is written; nothing in the indexing imports this."""
import os, re, shlex
import numpy as np
from .geometry import SWAP, asu, bmatrix

# electron scattering factors, 4 Gaussians (a, b in Angstrom units, s = 1 / 2d)
FE = {"H": ([0.202, 0.244, 0.082, 0.0], [30.868, 8.544, 1.273, 1.0]), "C": ([0.731, 1.195, 0.456, 0.125], [36.995, 11.297, 2.814, 0.346]),
      "N": ([0.572, 1.043, 0.465, 0.131], [28.847, 9.054, 2.421, 0.317]), "O": ([0.455, 0.917, 0.472, 0.138], [23.780, 7.622, 2.144, 0.296])}


def factor(el, s2):
    if el not in FE:
        try:
            import gemmi
            c = gemmi.Element(el).c4322
            FE[el] = (list(c.a), list(c.b))
        except Exception:
            raise ValueError(f"no scattering factor for {el}: pip install gemmi")
    return sum(a * np.exp(-b * s2) for a, b in zip(*FE[el]))


def _num(t):
    try:
        return float(re.sub(r"\(.*?\)", "", t))
    except ValueError:
        return np.nan


def read(path):
    """Cell, symmetry operations (W, w) and atoms (element, xyz, B, occupancy) of the first structure in a CIF."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = re.sub(r"(?ms)^;.*?^;", "'?'", f.read())
    tags, loops, cur, vals = {}, [], None, None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower() == "loop_":
            cur, vals = [], []
            loops.append((cur, vals))
        elif s.startswith("_"):
            p = s.split(None, 1)
            if cur is not None and not vals and len(p) == 1:
                cur.append(p[0].lower())
            else:
                cur = None
                if len(p) == 2:
                    tags[p[0].lower()] = p[1].strip().strip("'\"")
        elif s.lower().startswith("data_") or s.lower().startswith("save_"):
            cur = None
            if "_cell_length_a" in tags and any("_atom_site_fract_x" in c for c, _ in loops):
                break
        elif cur is not None:
            try:
                vals += shlex.split(s, posix=True)
            except ValueError:
                vals += s.split()
    table = lambda key: next(({k: v[i::len(c)] for i, k in enumerate(c)} for c, v in loops if key in c), {})
    cell = [_num(tags.get("_cell_" + k, "nan")) for k in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")]
    t = table("_atom_site_fract_x")
    if not t or not np.isfinite(cell).all():
        raise ValueError("the CIF has no cell or no atoms")
    sym = next((table(k)[k] for k in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz") if table(k)), ["x,y,z"])
    ops = []
    for o in sym:
        W, w = np.zeros((3, 3)), np.zeros(3)
        for i, e in enumerate(o.lower().replace(" ", "").split(",")):
            for sg, num, den, ax in re.findall(r"([+-]?)(?:(\d+\.?\d*)(?:/(\d+))?)?\*?([xyz]?)", e):
                if not num and not ax:
                    continue
                v = (float(num) / float(den or 1) if num else 1.0) * (-1 if sg == "-" else 1)
                if ax:
                    W[i, "xyz".index(ax)] += v
                else:
                    w[i] += v
        ops.append((W, w))
    atoms = []
    lab = t.get("_atom_site_type_symbol") or t["_atom_site_label"]
    for i, l in enumerate(lab):
        x = np.array([_num(t[f"_atom_site_fract_{k}"][i]) for k in "xyz"])
        if not np.isfinite(x).all():
            continue
        u = _num(t["_atom_site_u_iso_or_equiv"][i]) if "_atom_site_u_iso_or_equiv" in t else np.nan
        b = _num(t["_atom_site_b_iso_or_equiv"][i]) if "_atom_site_b_iso_or_equiv" in t else np.nan
        B = 8 * np.pi**2 * u if np.isfinite(u) else b if np.isfinite(b) else 3.0
        q = _num(t["_atom_site_occupancy"][i]) if "_atom_site_occupancy" in t else 1.0
        e = re.match(r"[A-Za-z]{1,2}", l).group().capitalize()
        if "_atom_site_type_symbol" not in t and len(e) == 2 and e not in ("Cl", "Br", "Na", "Mg", "Al", "Si", "Fe", "Cu", "Zn", "Ca"):
            e = e[0]
        atoms.append((e, x, B, q if np.isfinite(q) else 1.0))
    return cell, ops, atoms


def amplitudes(path, h):
    cell, ops, atoms = read(path)
    h = np.asarray(h, float)
    s2 = (np.linalg.norm(h @ bmatrix(cell).T, axis=1) / 2)**2
    F = np.zeros(len(h), complex)
    for e, x, B, q in atoms:
        f, seen = q * factor(e, s2) * np.exp(-B * s2), []
        for W, w in ops:
            y = W @ x + w
            if any(np.abs((y - z) - np.rint(y - z)).max() < 1e-3 for z in seen):
                continue  # atom on a special position
            seen.append(y)
            F += f * np.exp(2j * np.pi * (h @ y))
    return np.abs(F), cell


def compare(out, cif):
    """Correlation of amplitudes with the CIF, as they are and with a and c exchanged. "flattened" takes out the common
    fall-off with angle, which by itself gives a fair correlation even to the wrong naming."""
    p = os.path.join(out, "merged.npz") if os.path.isdir(out) else out
    if p.endswith(".npz"):
        with np.load(p) as z:
            h, I = z["hkl"].astype(int), z["I"]
    else:
        L = [(int(l[:4]), int(l[4:8]), int(l[8:12]), float(l[12:20])) for l in open(p) if len(l) >= 28]
        L = [x for x in L if any(x[:3])]
        h, I = np.array([x[:3] for x in L]), np.array([x[3] for x in L])
    A = np.sqrt(np.clip(I, 0, None))
    out = {}
    for n, k in (("as submitted", h), ("exchanged", asu(h @ SWAP.T))):
        F, cell = amplitudes(cif, k)
        q = np.linalg.norm(k @ bmatrix(cell).T, axis=1)
        a, f = A.copy(), F.copy()
        for b in np.array_split(np.argsort(q), max(1, len(q) // 80)):
            a[b], f[b] = a[b] / max(a[b].mean(), 1e-9), f[b] / max(f[b].mean(), 1e-9)
        out[n] = float(np.corrcoef(A, F)[0, 1])
        out[n + ", flattened"] = float(np.corrcoef(a, f)[0, 1])
    return out
