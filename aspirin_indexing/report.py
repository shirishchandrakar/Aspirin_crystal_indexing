"""Pictures and numbers for judging the indexing by eye. Reads the result folder, so it can be run again at any time:

    from aspirin_indexing.report import make_report, gallery
    make_report("results"); gallery("results", which="missed")
"""
import os
import numpy as np
from .geometry import SWAP, asu, bmatrix, hkl_list

BLUE, ORANGE, GREY, GREEN = "#1f5fa8", "#c8560b", "#8a8a8a", "#1a7f4b"


def _csv(path):
    import pandas as pd
    return pd.read_csv(path)


def _figure(nr, nc, size):
    from matplotlib.figure import Figure
    f = Figure(figsize=size, layout="constrained")
    ax = np.atleast_1d(f.subplots(nr, nc)).ravel()
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=8)
        a.title.set_fontsize(10)
    return f, ax


def _label(a, x, y, title):
    a.set_xlabel(x, fontsize=9); a.set_ylabel(y, fontsize=9); a.set_title(title, loc="left", fontsize=10)


def reflection_classes(m):
    """Mean intensity of the classes that P21/c treats specially, relative to all reflections."""
    h, k, l, I = (m[c].values for c in "hklI")
    z, odd, ref = k == 0, (lambda v: v % 2 == 1), np.clip(I, 0, None).mean()
    ax = (h == 0) & (l == 0)
    c = {"h0l, l odd": z & odd(l) & ~odd(h), "h0l, h odd": z & odd(h) & ~odd(l), "h0l, both odd": z & odd(h) & odd(l),
         "h0l, both even": z & ~odd(h) & ~odd(l), "0k0, k odd": ax & odd(k), "0k0, k even": ax & ~odd(k)}
    return {n: (I[j] / ref) for n, j in c.items()}


def shells(m, r, cell, dmin, n=8):
    """Completeness, multiplicity, I/sigma and CC1/2 in resolution shells of equal volume."""
    B = bmatrix(cell)
    q = np.linalg.norm(m[["h", "k", "l"]].values @ B.T, axis=1)
    H, _ = hkl_list(B, 1 / dmin)
    U = np.unique(asu(H), axis=0)
    qu = np.linalg.norm(U @ B.T, axis=1)
    e = (np.linspace(0, (1 / dmin)**3, n + 1))**(1 / 3)
    out = []
    rng = np.random.default_rng(1)
    code = asu(r[["h", "k", "l"]].values) @ np.array([10000, 100, 1])
    crystal = (r.file + r.crystal.astype(str)).values
    names, f = np.unique(crystal, return_inverse=True)
    qr = 1 / r.d_A.values
    s = np.ones(len(names))
    mI = dict(zip(asu(m[["h", "k", "l"]].values) @ np.array([10000, 100, 1]), m.I.values))
    ref = np.array([mI.get(c, np.nan) for c in code])
    for i in range(len(names)):  # one scale per crystal against the merged data
        j = (f == i) & np.isfinite(ref) & (r.sigma.values > 0)
        w = 1 / (r.sigma.values[j]**2 + (0.3 * np.abs(r.I.values[j]))**2 + 1)
        s[i] = (w * ref[j] * r.I.values[j]).sum() / max((w * r.I.values[j]**2).sum(), 1e-9)
    Y = r.I.values * s[f]
    half = rng.permutation(len(names)) % 2
    u, inv = np.unique(code, return_inverse=True)
    H2 = [np.bincount(inv, Y * (half[f] == t), len(u)) / np.maximum(np.bincount(inv, half[f] == t, len(u)), 1e-9) for t in (0, 1)]
    both = (np.bincount(inv, half[f] == 0, len(u)) > 0) & (np.bincount(inv, half[f] == 1, len(u)) > 0)
    qh = np.bincount(inv, qr, len(u)) / np.bincount(inv, minlength=len(u))
    for a, b in zip(e[:-1], e[1:]):
        g, t, c = (q > a) & (q <= b), (qu > a) & (qu <= b), both & (qh > a) & (qh <= b)
        cc = np.corrcoef(H2[0][c], H2[1][c])[0, 1] if c.sum() > 8 else np.nan
        out.append([1 / b, 100 * g.sum() / max(t.sum(), 1), m.n[g].mean(), (m.I[g] / m.sigma[g]).mean(), cc])
    return np.array(out)


def axis_ratio(spots, frames, cell, reps=40):
    """a/c refined from the indexed positions alone, starting from a = c. Returns a/c, its bootstrap error and the
    number of crystals. 1.003 supports the labels as they are, 0.997 the exchanged ones."""
    from .geometry import average_cell, rotvec
    S0, cr = 0.00583, []
    fr = frames[frames.used == 1].set_index(["file", "crystal"])
    for key, g in spots.groupby(["file", "crystal"]):
        if key in fr.index and len(g) >= 12:
            r = fr.loc[key]
            R = np.array([r[f"r{i}{j}"] for i in "123" for j in "123"], float).reshape(3, 3)
            cr.append((g[["h", "k", "l"]].values.astype(float), g[["x_ideal", "y_ideal"]].values, R, g[["x_ideal", "y_ideal"]].values.mean(0)))
    if len(cr) < 10:
        return None

    def solve(sample):
        c = np.array(average_cell(cell), float)
        st = {i: None for i in set(sample)}
        for _ in range(6):
            B, dB = bmatrix(c), []
            for j in (0, 2, 4):
                e, c2 = (1e-4, c.copy()) if j != 4 else (1e-2, c.copy())
                c2[j] = c2[j] * (1 + e) if j != 4 else c2[j] + e
                dB.append((bmatrix(c2) - B) / e)
            N, Y, keep = np.eye(3) * 1e-9, np.zeros(3), {}
            for i in sample:
                h, X, R0, _ = cr[i]
                if st[i] is None:
                    t = (h @ (R0 @ B).T)[:, :2] / S0
                    A = np.column_stack([t[:, 0], np.ones(len(t)), np.zeros(len(t))]); A2 = np.column_stack([t[:, 1], np.zeros(len(t)), np.ones(len(t))])
                    u = np.linalg.lstsq(np.vstack([A, A2]), np.r_[X[:, 0], X[:, 1]], rcond=None)[0]
                    st[i] = [R0, u[1:3], 1 / u[0]]
                R, ce, k = st[i]
                g = h @ (R @ B).T
                s = S0 * k
                t, z = g[:, :2] / s, g[:, 2] / s
                d = t - (X - ce)
                O, I1 = np.zeros(len(t)), np.ones(len(t))
                P = np.r_[np.c_[t[:, 1], -I1, O, t[:, 0], O, -z], np.c_[-t[:, 0], O, -I1, t[:, 1], z, O]]
                A = np.r_[np.column_stack([-(h @ (R @ b).T)[:, 0] / s for b in dB]), np.column_stack([-(h @ (R @ b).T)[:, 1] / s for b in dB])]
                w = np.sqrt(1 / (1 + (d**2).sum(1))); w = np.r_[w, w][:, None]
                pr = np.zeros((2, 6)); pr[0, 4] = pr[1, 5] = 0.6 / np.radians(0.3)
                P, A, y = np.r_[P * w, pr], np.r_[A * w, np.zeros((2, 3))], np.r_[np.r_[d[:, 0], d[:, 1]] * w[:, 0], 0, 0]
                Q, _ = np.linalg.qr(P)
                A2, y2 = A - Q @ (Q.T @ A), y - Q @ (Q.T @ y)
                N += A2.T @ A2; Y += A2.T @ y2; keep[i] = (P, A, y)
            x = np.linalg.solve(N, Y)
            for i, (P, A, y) in keep.items():
                u = np.linalg.lstsq(P, y - A @ x, rcond=None)[0]
                R, ce, k = st[i]
                st[i] = [rotvec([u[4], u[5], u[0]]) @ R, ce + u[1:3], k * np.exp(u[3])]
            c[0] *= np.exp(x[0]); c[2] *= np.exp(x[1]); c[4] += x[2]
        return c[0] / c[2]
    rng, n = np.random.default_rng(0), len(cr)
    best = solve(list(range(n)))
    b = [solve(list(rng.integers(0, n, n))) for _ in range(reps)]
    return float(best), float(np.std(b)), n


def make_report(out, det=None, cell=(11.429, 6.597, 11.395, 90, 95.75, 90), dmin=0.8, log=print):
    """Writes report_1 to report_4 and, if the raw folder is given, gallery pages. Returns the file names."""
    p = lambda n: os.path.join(out, n)
    f, s, r, m = (_csv(p(n)) for n in ("frames.csv", "observed_spots.csv", "reflections.csv", "merged.csv"))
    made = []
    x = f[f.status.isin(["indexed", "rescued"])]
    u = x.used == 1
    # ------------------------------------------------ 1 crystals
    fig, a = _figure(2, 2, (9, 7))
    n_f = f.groupby("file").peaks.max()
    n_i = x.file.nunique()
    b = np.arange(0, max(n_f.max(), 60) + 10, 10)
    a[0].hist([n_f[~n_f.index.isin(x.file)], n_f[n_f.index.isin(x.file)]], bins=b, stacked=True, color=["#cfcfcf", BLUE],
              label=[f"not indexed ({len(n_f) - n_i})", f"indexed ({n_i})"])
    a[0].legend(frameon=False, fontsize=8)
    _label(a[0], "Peaks found in the frame", "Frames", f"{n_i} of {len(n_f)} frames indexed")
    a[1].hist(x.rms_px, bins=np.arange(0.2, 1.4, 0.05), color=BLUE)
    _label(a[1], "Position error (pixels)", "Crystals", f"Spots sit {x.rms_px.median():.2f} px from prediction (median)")
    for sel, c, mk, lab in ((u, BLUE, "o", "used"), (~u, ORANGE, "x", "left out")):
        a[2].plot(x.matched[sel], x.cc_others[sel], mk, color=c, ms=5, alpha=.8, label=f"{lab} ({int(sel.sum())})")
    a[2].axhline(0.4, color=GREY, lw=.8, ls="--")
    a[2].set_ylim(min(-0.05, x.cc_others.min() - .05), 1)
    a[2].legend(frameon=False, fontsize=8, loc="lower right")
    _label(a[2], "Spots indexed in the crystal", "Agreement with other crystals", "Below the dashed line: treat with suspicion")
    h = a[3].scatter(x.cx, x.cy, c=100 * (x.scale / x.scale.median() - 1), cmap="RdBu_r", vmin=-3, vmax=3, s=26, edgecolor="#555", linewidth=.4)
    a[3].set_aspect("equal"); a[3].invert_yaxis(); a[3].margins(.06)
    fig.colorbar(h, ax=a[3], shrink=.8).set_label("Scale difference (%)", fontsize=9)
    _label(a[3], "Beam position x (pixels)", "Beam position y (pixels)", "Scale by beam position; should be pale all over")
    fig.savefig(p("report_1_crystals.png"), dpi=150); made.append(p("report_1_crystals.png"))
    # ------------------------------------------------ 2 labels and symmetry
    fig, a = _figure(1, 3, (12, 4))
    cl = reflection_classes(m)
    rng = np.random.default_rng(0)
    for i, (n, v) in enumerate(cl.items()):
        c = ORANGE if n in ("h0l, l odd", "h0l, both odd", "0k0, k odd") else BLUE
        a[0].plot(i + rng.uniform(-.2, .2, len(v)), np.clip(v, 0.005, None), "o", color=c, ms=3, alpha=.45, mew=0)
        if len(v):
            a[0].plot([i - .32, i + .32], [max(np.mean(v), .005)] * 2, color=c, lw=2.5)
    a[0].set_yscale("log"); a[0].set_xticks(range(len(cl)), [n.replace(", ", "\n") for n in cl], fontsize=7)
    _label(a[0], "", "Intensity / mean of all reflections", "Orange classes should be near zero in P2$_1$/c")
    g = np.sort(np.where(u, x.llr_geometry, np.nan)[u])[::-1]
    a[1].bar(range(len(g)), g, width=1, color=np.where(g >= 0, BLUE, ORANGE))
    a[1].axhline(0, color="k", lw=.7)
    _label(a[1], "Crystal (sorted)", "Log-likelihood, setting 1 over setting 2", "Position evidence, crystal by crystal")
    ratio = axis_ratio(s, f, cell) if "x_ideal" in s else None
    a[2].set_yticks([]); a[2].spines["left"].set_visible(False)
    want = cell[0] / cell[2]
    a[2].axvline(want, color=BLUE, lw=1.5); a[2].axvline(1 / want, color=ORANGE, lw=1.5)
    bx = dict(facecolor="white", edgecolor="none", pad=2)
    a[2].text(want, 1.03, "labels as given", color=BLUE, ha="center", fontsize=8, bbox=bx); a[2].text(1 / want, 1.03, "exchanged", color=ORANGE, ha="center", fontsize=8, bbox=bx)
    a[2].set_ylim(0, 1.15); a[2].set_xlim(0.991, 1.009)
    if ratio:
        a[2].errorbar([ratio[0]], [.5], xerr=[ratio[1]], fmt="ko", capsize=4)
        a[2].text(ratio[0], .6, f"{ratio[0]:.4f} ± {ratio[1]:.4f}", ha="center", fontsize=9, bbox=bx)
    _label(a[2], "a / c refined from spot positions", "", "Which label is right?" if ratio else "Not available for this result")
    a[2].title.set_position((0, 1)); a[2].set_title(a[2].get_title(loc="left"), loc="left", pad=14, fontsize=10)
    fig.savefig(p("report_2_labels.png"), dpi=150); made.append(p("report_2_labels.png"))
    # ------------------------------------------------ 3 data
    t = shells(m, r, cell, dmin)
    fig, a = _figure(1, 4, (13, 3.4))
    q = 1 / t[:, 0]
    for ax, j, n, lim in ((a[0], 1, "Reflections measured (%)", (0, 105)), (a[1], 2, "Measurements per reflection", (0, None)), (a[2], 3, "Mean I / sigma", (0, None)), (a[3], 4, "CC$_{1/2}$", (0, 1.03))):
        ax.plot(q, t[:, j], "o-", color=BLUE, ms=4); ax.set_ylim(lim[0], lim[1] or 1.1 * np.nanmax(t[:, j]))
        ax.set_xticks([1 / d for d in (1.6, 1.2, 1.0, .9, .8)], ["1.6", "1.2", "1.0", "0.9", "0.8"])
        _label(ax, "Resolution (Å)", n, "")
    a[0].set_title(f"{len(m)} unique reflections", loc="left", fontsize=10)
    fig.savefig(p("report_3_data.png"), dpi=150); made.append(p("report_3_data.png"))
    # ------------------------------------------------ 4 orientations and residuals
    has = "x_calc" in s
    fig, a = _figure(1, 2 if has else 1, (10 if has else 5.4, 4.8))
    A = np.linalg.inv(bmatrix(cell)).T
    R = x[[f"r{i}{j}" for i in "123" for j in "123"]].values.reshape(-1, 3, 3)
    d = R[:, 2, :]  # beam direction in the crystal frame (x along a, y along b)
    d = np.where((d[:, 1] < 0)[:, None], -d, d)
    pt = np.column_stack([d[:, 0], d[:, 2]]) / (1 + np.abs(d[:, 1]))[:, None]
    ph = np.linspace(0, 2 * np.pi, 200)
    a[0].plot(np.cos(ph), np.sin(ph), color="k", lw=.8)
    for sel, c, mk, lab in ((u.values, BLUE, "o", "used"), (~u.values, ORANGE, "x", "left out")):
        a[0].plot(*pt[sel].T, mk, color=c, ms=5, alpha=.75, label=lab)
    ea, ec = A[:, 0] / np.linalg.norm(A[:, 0]), A[:, 2] / np.linalg.norm(A[:, 2])
    for v, n in ((ea, "a"), (-ea, "−a"), (ec, "c"), (-ec, "−c")):
        a[0].text(1.1 * v[0], 1.1 * v[2], n, ha="center", va="center", fontsize=10)
    a[0].text(0.03, 0.03, "b", fontsize=10); a[0].plot(0, 0, "+", color="k")
    a[0].set_aspect("equal"); a[0].axis("off"); a[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-.1, -.08))
    a[0].set_title("Beam direction in the crystal; gaps are unmeasured", loc="left", fontsize=10)
    if has:
        n, w = 9, det.shape[1] if det is not None else 512
        i = np.clip((s[["x", "y"]].values / w * n).astype(int), 0, n - 1)
        k = i[:, 1] * n + i[:, 0]
        e = (s[["x_ideal", "y_ideal"]].values - s[["x_calc", "y_calc"]].values)
        e = np.where(np.abs(e) < 2, e, np.nan)
        c, v = [], []
        for j in range(n * n):
            if (k == j).sum() >= 8:
                c.append([(j % n + .5) * w / n, (j // n + .5) * w / n]); v.append(np.nanmedian(e[k == j], 0))
        c, v = np.array(c), np.array(v)
        z = a[1].quiver(c[:, 0], c[:, 1], v[:, 0], v[:, 1], angles="xy", scale_units="xy", scale=.02, color=BLUE, width=.004)
        a[1].quiverkey(z, .84, 1.03, .5, "0.5 px", labelpos="E", fontproperties=dict(size=8))
        a[1].set_xlim(0, w); a[1].set_ylim(w, 0); a[1].set_aspect("equal")
        _label(a[1], "Detector x (pixels)", "Detector y (pixels)", "Left-over displacement; should look random")
    fig.savefig(p("report_4_coverage.png"), dpi=150); made.append(p("report_4_coverage.png"))
    made += gallery(out, det=det, max_pages=2)
    log("pictures: " + ", ".join(os.path.basename(i) for i in made))
    return made


def gallery(out, det=None, per_page=12, max_pages=3, which="indexed"):
    """Contact sheets. which="indexed": worst agreement first. which="missed": frames with many strong spots that were not indexed."""
    from . import frames as fm, io
    f, s = _csv(os.path.join(out, "frames.csv")), _csv(os.path.join(out, "observed_spots.csv"))
    if which == "indexed":
        todo = f[f.status.isin(["indexed", "rescued"])].sort_values("cc_others")
    else:
        todo = f[f.status.isin(["no_solution", "rings", "few"])].sort_values("peaks", ascending=False).head(per_page * max_pages)
    made = []
    mask = det.mask if det is not None else None
    for pg in range(min(max_pages, int(np.ceil(len(todo) / per_page)))):
        fig, ax = _figure(3, 4, (16, 12.6))
        for a in ax:
            a.axis("off")
        for a, r in zip(ax, todo.iloc[pg * per_page:(pg + 1) * per_page].itertuples()):
            im = fm.patch(io.read(r.path, int(r.page)), mask)
            v = np.log1p(np.clip(im, 0, None))
            a.imshow(v, cmap="gray_r", vmin=np.percentile(v, 5), vmax=max(np.percentile(v, 99.7), 1e-3))
            p = fm.find_peaks(im, fm.find_center(im), snr=7)
            g = s[(s.file == r.file)] if r.status in ("indexed", "rescued") else s.iloc[:0]
            me = g[g.crystal == r.crystal]
            xy = np.column_stack([p["x"], p["y"]])
            rest = np.ones(len(xy), bool)
            if len(g) and len(xy):
                rest = np.hypot(xy[:, None, 0] - g.x.values, xy[:, None, 1] - g.y.values).min(1) > 3
            if len(xy):
                a.plot(*xy[rest].T, "s", mfc="none", mec="#e07b00", ms=8, mew=1)
            if len(me):
                a.plot(me.x, me.y, "o", mfc="none", mec="#0a8f3c", ms=8, mew=1.1)
            t = str(r.file).split("/")[-1][:22]
            if r.status in ("indexed", "rescued"):
                t += f"  #{r.crystal:.0f}  {r.matched:.0f} spots  {r.rms_px:.2f} px  agreement {r.cc_others:.2f}" + ("" if r.used == 1 else "  LEFT OUT")
            a.set_title(t, fontsize=8, color="k" if r.status not in ("indexed", "rescued") or r.cc_others >= .4 else ORANGE)
        fig.suptitle(("Indexed crystals, weakest agreement first. Green circle: indexed spot. Orange square: clear spot not explained."
                      if which == "indexed" else "Frames not indexed, most peaks first. Orange square: clear spot."), fontsize=12)
        n = os.path.join(out, f"gallery_{which}_{pg + 1:02d}.png")
        fig.savefig(n, dpi=100); made.append(n)
    return made


LABEL = dict(indexed="Indexed", indexed_second="Indexed, second crystal", rescued="Rescued by intensities", undecided="Left out: doubtful", blank="Blank", amorphous="Amorphous",
             few="Too few spots", rings="Rings", no_solution="Spots, no solution", error="Not readable")


def overview(out, rec, s, det=None):
    """report.png: the run on one page. gallery.png: three frames of every outcome, with found and predicted spots."""
    from matplotlib.figure import Figure
    fig, a = _figure(2, 3, (15, 8.6))
    n = {k: v for k, v in s["status"].items() if v or k in ("indexed", "rescued", "no_solution")}
    y = np.arange(len(n))[::-1]
    a[0].barh(y, list(n.values()), color=[BLUE if k in ("indexed", "indexed_second", "rescued") else "#b5bcc2" for k in n], height=.68)
    a[0].set_yticks(y, [LABEL[k] for k in n])
    for i, v in zip(y, n.values()):
        a[0].text(v, i, f" {v}", va="center", fontsize=9)
    a[0].margins(x=.12)
    _label(a[0], "Frames", "", f"{sum(s['status'][k] for k in ('indexed', 'indexed_second', 'rescued'))} of {s['frames']} frames went into the reflection list")
    g = [r for r in rec if r["status"] in ("indexed", "indexed_second", "rescued", "undecided")]
    m = [r for r in rec if r["status"] in ("no_solution", "rings", "few")]
    a[1].plot([r["n_peaks"] for r in m], [0] * len(m), "^", color=ORANGE, ms=5, alpha=.6, mew=0, label="not indexed")
    a[1].plot([r["n_peaks"] for r in g], [r["matched"] for r in g], "o", color=BLUE, ms=4.5, alpha=.6, mew=0, label="indexed")
    t = max([r["n_peaks"] for r in g] or [10])
    a[1].plot([0, t], [0, t], color=GREY, lw=.8); a[1].legend(frameon=False, fontsize=8)
    _label(a[1], "Spots found", "Spots matched", "Spots explained by the best orientation")
    iv = os.path.join(out, "invented_cells.csv")
    if os.path.exists(iv):
        d = _csv(iv)
        for c, col, mk, lab in (("invented", "#a9a9a9", "s", "invented cells"), ("true", BLUE, "o", "true cell")):
            q = d[d.cell == c]
            a[2].plot(q.spots, q.minus_log10_probability, mk, color=col, ms=4.5, alpha=.7, mew=0, label=lab)
        a[2].axhline(-s["invented_cells"]["bar"], color="k", lw=.9, ls="--"); a[2].legend(frameon=False, fontsize=8)
        _label(a[2], "Spots in the frame", "-log10 of chance probability", "True cell against invented cells, same frames")
    f = _csv(os.path.join(out, "frames.csv"))
    f = f[f.status.isin(["indexed", "rescued"])]
    sg = np.where(f.swapped == 1, -1, 1)
    x, yv = np.clip(f.llr_geometry.astype(float), -99, 99), sg * f.llr_total.astype(float)
    for k, c, mk, lab in (((f.used == 1) & (sg > 0), BLUE, "o", "kept as indexed"), ((f.used == 1) & (sg < 0), ORANGE, "^", "a and c exchanged"), (f.used == 0, GREY, "s", "left out")):
        a[3].plot(x[k], np.clip(yv[k], -99, 99), mk, color=c, ms=4.5, alpha=.7, mew=0, label=f"{lab} ({int(k.sum())})")
    a[3].axhline(0, color=GREY, lw=.7); a[3].axvline(0, color=GREY, lw=.7)
    a[3].set_xscale("symlog", linthresh=2); a[3].set_yscale("symlog", linthresh=3); a[3].set_ylim(-130, 400); a[3].legend(frameon=False, fontsize=8, loc="upper left", ncol=3, handletextpad=.1, columnspacing=.8)
    for q in (a[3].xaxis, a[3].yaxis):
        q.set_major_formatter(lambda v, _: f"{v:g}")
    z = s.get("global_label_z")
    _label(a[3], "a/c evidence from spot positions", "a/c evidence, all", "a/c setting of every crystal" + (f"; axes named at {z:.1f} sigma" if z is not None else ""))
    sc = s.get("pixel_check") or []
    if sc:
        a[4].plot(*np.array(sc).T, "o-", color=BLUE, ms=5); a[4].axvline(1, color=GREY, lw=.8); a[4].set_ylim(0, None)
    _label(a[4], "Pixel size / calibrated value", "Spots explained per frame", "Calibration check: 1.00 should be in the middle of the top")
    for c, col, mk in (("good_diffraction", BLUE, "o"), ("amorphous", ORANGE, "s"), ("background", "#6b6b6b", "^")):
        q = [r for r in _rows(os.path.join(out, "frame_classes.csv")) if r["frame_class"] == c]
        a[5].plot([max(float(r["diffuse"]), 1e-4) for r in q], [int(r["spots"]) for r in q], mk, color=col, ms=4.5, alpha=.6, mew=0, label=f"{c.replace('_', ' ')} ({len(q)})")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a[5].set_xscale("log"); a[5].legend(frameon=False, fontsize=8)
    a[5].xaxis.set_major_locator(LogLocator(subs=(1, 2, 5))); a[5].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a[5].xaxis.set_minor_formatter(NullFormatter())
    _label(a[5], "Diffuse scattering (electrons per pixel)", "Clear spots near the beam", "Sorting of the frames")
    fig.savefig(os.path.join(out, "report.png"), dpi=130)
    # ---- gallery
    from . import frames as fm, io
    from .preprocess import Frame
    sp = _csv(os.path.join(out, "observed_spots.csv"))
    rf = _csv(os.path.join(out, "reflections.csv"))
    kinds = [k for k in LABEL if k != "error" and s["status"].get(k)]
    fig = Figure(figsize=(12, 4.05 * len(kinds)), layout="constrained")
    ax = np.atleast_2d(fig.subplots(len(kinds), 3))
    rng = np.random.default_rng(1)
    for row, k in zip(ax, kinds):
        pick = [r for r in rec if r["status"] == k]
        pick = [pick[i] for i in rng.permutation(len(pick))[:3]]
        for i, b in enumerate(row):
            b.axis("off")
            if i >= len(pick):
                continue
            r = pick[i]
            F = Frame(io.read(r["path"], r["page"]), det.mask if det is not None else None)
            v = np.log1p(F.im)
            b.imshow(v, cmap="gray_r", vmin=np.percentile(v, 5), vmax=max(np.percentile(v, 99.8), 1e-3))
            q = rf[rf.file == r["name"]]
            b.plot(q.x, q.y, "+", color=BLUE, ms=4, mew=.6)
            q = sp[sp.file == r["name"]]
            if len(q):
                b.plot(q.x, q.y, "o", mfc="none", mec=ORANGE, ms=8, mew=1)
            elif k in ("no_solution", "rings", "few"):
                p = F.counts(6)
                b.plot(p[:, 0], p[:, 1], "s", mfc="none", mec=GREY, ms=8, mew=.8)
            b.set_title(f"{LABEL[k]}: {r['name'].split('/')[-1][:30]}" + (f"\n{r['matched']} of {r['n_peaks']} spots matched" if r["matched"] else ""), fontsize=9, loc="left")
    fig.suptitle("Orange circle: indexed spot. Blue cross: predicted reflection. Grey square: spot found but not explained.", fontsize=11)
    fig.savefig(os.path.join(out, "gallery.png"), dpi=75)


def _rows(path):
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))
