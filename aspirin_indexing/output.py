"""The files of a finished run."""
import csv, os
import numpy as np
from . import merge as mg
from .geometry import SWAP, ambiguous, asu, average_cell, bmatrix, electron_wavelength
from .single import zone

FRAME_CLASS = dict(background="blank", amorphous="amorphous")


def on_rings(p, centre):
    """Many small crystals or ice: the spots share a few radii but point everywhere."""
    if len(p) < 20:
        return False
    r = np.hypot(*(p[:, :2] - centre).T)
    r = r[r > 25]
    if len(r) < 20:
        return False
    near = (np.abs(r[:, None] - r[None]) < 1.5)
    left, share = np.ones(len(r), bool), 0
    for _ in range(4):
        k = np.argmax((near & left).sum(1))
        share += (near[k] & left).sum()
        left &= ~near[k]
    return share > .6 * len(r)


def records(recs, rows, res, keep, sols, both, flip, conf, llr, cc, use, rescued, reasons, det, cfg, geo, Bt, min_llr):
    by = {}
    for j, (f, *_) in enumerate(keep):
        by.setdefault(f, []).append(j)
    npk = {i: n for i, n, _ in res}
    out = []
    for i, (r, w) in enumerate(zip(recs, rows)):
        longest = max(r["spots"].values(), key=len)
        d = dict(name=r["name"], path=r["path"], page=r["page"], n_peaks=int(max((p[:, 3] > 0).sum() for p in r["spots"].values())), matched=0, frame_class=w["frame_class"], reason="", crystals=by.get(i, []))
        if r["error"]:
            d.update(status="error", reason=r["error"])
        elif i in by:
            j = by[i][0]
            good = [k for k in by[i] if use[k]]
            d.update(n_peaks=int(sols[j]["npeaks"]), matched=int(sols[j]["n"]), llr_geometry=float(llr[j]), llr=float(conf[j]), swapped=bool(flip[j]), finder=sols[j].get("finder"))
            if not good:
                d.update(status="undecided", reason="a/c undecided" if conf[j] < min_llr else "intensities disagree with the other frames")
            else:
                d["status"] = "rescued" if rescued[good[0]] else "indexed_second" if len(by[i]) > 1 else "indexed"
        elif w["frame_class"] != "good_diffraction":
            d["status"] = "few" if w["spots"] >= 3 and w["frame_class"] == "amorphous" else FRAME_CLASS[w["frame_class"]]
            d["n_peaks"] = w["spots"]
        elif d["n_peaks"] < 10:
            d["status"] = "few"
        elif on_rings(longest, r["centre"]):
            d["status"] = "rings"
        else:
            d["status"] = "no_solution"
        out.append(d)
    return out


def _write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head.split())
        w.writerows(rows)


def tables(out, rec, keep, sols, both, flip, final, use, det, geo, Bt, M, recs, cell, decoy):
    p = lambda n: os.path.join(out, n)
    used = {j: None for j in range(len(keep))}
    rows = []
    for d in rec:
        base = [d["name"], d["status"], d["reason"]]
        if not d["crystals"]:
            rows.append([d["name"], 0, d["n_peaks"], d["status"], *[""] * 23, "", d["reason"], d["path"], d["page"]])
        for j in d["crystals"]:
            s = sols[j]
            R, c, k = both[j][int(flip[j])][:3]
            uvw, ang = zone(R, cell)
            c = det.raw(c)[0]
            rows.append([d["name"], keep[j][1] + 1, s["npeaks"], "rescued" if d["status"] == "rescued" else "indexed", s["n"], f"{s['n'] / max(s['npeaks'], 1):.3f}", f"{s['rms']:.3f}", f"{s['logp']:.1f}",
                         f"{s['margin']:.1f}", int(flip[j]), f"{s['conf']:.2f}", f"{s['llr_geo']:.2f}", f"{s['cc']:.2f}", int(use[j]), f"{c[0]:.2f}", f"{c[1]:.2f}", f"{k:.5f}", *(f"{v:.6f}" for v in R.ravel()),
                         " ".join(map(str, uvw)), s.get("finder", ""), d["reason"], d["path"], d["page"]])
    _write(p("frames.csv"), "file crystal peaks status matched frac rms_px log10p margin swapped llr_total llr_geometry cc_others used cx cy scale r11 r12 r13 r21 r22 r23 r31 r32 r33 zone finder reason path page", rows)
    _write(p("reflections.csv"), "file crystal h k l I sigma x y d_A excitation_error",
           ([recs[f]["name"], j + 1, *h, f"{I:.4g}", f"{s:.4g}", f"{xy[0]:.2f}", f"{xy[1]:.2f}", f"{1 / q:.3f}", f"{e:.5f}"]
            for (f, j, _), o, u in zip(keep, final, use) if u for h, I, s, xy, q, e in zip(o["h"], o["I"], o["sig"], o["xy"], o["q"], o["s"])))
    sp = []
    for (f, j, s), x, b in zip(keep, flip, both):
        h = s["h"] @ SWAP.T if x else s["h"]
        R, c, k = b[int(x)][:3]
        calc = geo.to_px(h @ (R @ Bt).T, c, k)
        sp += [[recs[f]["name"], j + 1, *h1, *(f"{v:.2f}" for v in (*a, *i, *q))] for h1, a, i, q in zip(h, det.raw(s["xy"], s["beam"]), s["xy"], calc)]
    _write(p("observed_spots.csv"), "file crystal h k l x y x_ideal y_ideal x_calc y_calc", sp)
    _write(p("merged.csv"), "h k l I sigma n", ([*h, f"{i:.5g}", f"{s:.3g}", n] for h, i, s, n in zip(M["h"], M["I"], M["sig"], M["n"])))
    np.savez_compressed(p("merged.npz"), hkl=M["h"], I=M["I"], sig=M["sig"], n=M["n"])
    mg.write_shelx(p("merged.hkl"), M["h"], M["I"], M["sig"])
    ins(p("merged.ins"), cell, geo.lam)
    if ambiguous(cell):
        hx = asu(M["h"] @ SWAP.T)
        o = np.lexsort((hx[:, 2], hx[:, 1], hx[:, 0]))
        mg.write_shelx(p("merged_ac_exchanged.hkl"), hx[o], M["I"][o], M["sig"][o])
        ins(p("merged_ac_exchanged.ins"), cell, geo.lam)
    obs = [(i, o) for i, (o, u) in enumerate(zip(final, use)) if u]
    if obs:
        f = 9999.0 / max(max(np.abs(o["I"]).max() for _, o in obs), 1e-9)
        with open(p("unmerged.hkl"), "w") as fh:
            for b, (_, o) in enumerate(obs, 1):
                for (h, k, l), I, s in zip(o["h"], o["I"] * f, o["sig"] * f):
                    fh.write(f"{h:4d}{k:4d}{l:4d}{I:8.2f}{min(max(s, .01), 9999):8.2f}{b:4d}\n")
            fh.write("   0   0   0    0.00    0.00   0\n")
    if decoy:
        _write(p("invented_cells.csv"), "cell spots minus_log10_probability", [["true", *v] for v in decoy["true"]] + [["invented", *v] for v in decoy["invented"]])


def ins(path, cell, lam):
    """Start file for SHELX. The symmetry is only that of the lattice, 2/m; the composition is a guess from the volume."""
    v = abs(1 / np.linalg.det(bmatrix(cell)))
    n = max(int(round(v / 18 / 4)) * 4, 4)
    with open(path, "w") as f:
        f.write(f"TITL serial electron diffraction, lattice symmetry only\nCELL {lam:.5f} " + " ".join(f"{x:.4f}" for x in cell) +
                f"\nZERR 4 0.010 0.010 0.010 0 0.05 0\nLATT 1\nSYMM -X, Y, -Z\nSFAC C H O\nUNIT {n * 7 // 10} {n * 6 // 10} {n * 3 // 10}\nREM composition estimated from the cell volume\nHKLF 4\nEND\n")


def notes(out, s):
    z = s.get("global_label_z")
    with open(os.path.join(out, "README_results.txt"), "w", encoding="utf-8") as f:
        f.write(("READY\n" if s["ready"] else "NOT READY: at least one check failed\n") + "\n" + "\n".join(f"{'PASS' if c['passed'] else 'FAIL'}  {c['test']}: {c['detail']}" for c in s["checks"]) + "\n\n")
        if z is not None:
            f.write("All crystals in merged.hkl share one a/c setting. No atomic positions or space group were used.\n"
                    "Which crystals belong together was decided by spot positions and by the agreement of measured intensities.\n"
                    f"Which of the two nearly equal axes is called a comes from the spot positions alone, at {z:.1f} sigma.\n"
                    + ("" if z >= 3 else "THIS IS NOT ENOUGH TO NAME THE AXES: try both files.\n") +
                    "\n  merged.hkl               the names that fit the cell best\n  merged_ac_exchanged.hkl  the same data with (h, k, l) -> (l, -k, h)\n")
