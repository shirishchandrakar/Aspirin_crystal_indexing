"""Frames in, consistently indexed reflections out.

Each image is read twice: once for its spots, once to integrate the reflections. Everything between works on the spots."""
import csv, json, os, shutil, sys, time
from multiprocessing import Pool
import numpy as np
from . import ambiguity, analyse, frames, io, merge as mg, single, sorting
from .calibration import Calibration
from .geometry import SWAP, ambiguous, asu, average_cell, bmatrix, electron_wavelength, hkl_list
from .detector import Detector, fit, fit_stretch
from .indexing import Geometry, acceptable, better, geometric_llr, index_frame, strong
from .preprocess import Preprocessor


def _geo(cfg):
    return Geometry(cfg["scale"] * cfg.get("k", 1), cfg["lam"], cfg["precession"])


def _spots(rec, finder, det, pooled=None):
    """Spots of one finder in ideal pixels, their SNR and the direct beam."""
    c0 = rec["centre"] if pooled is None else det.raw(np.array(pooled))[0]
    beam = det.ideal(c0)[0]
    p = rec["spots"][finder]
    return (det.ideal(p[:, :2], beam) if len(p) else np.zeros((0, 2))), p[:, 2], beam


def _try(xy, snr, c, B, geo, pooled, deep=False):
    """One spot list: the beam centre as found, then the one that the pairs of opposite spots ask for."""
    if len(xy) < 8:
        return None
    fc = frames.friedel_center(xy, snr, c)
    if pooled and fc is not None:
        c = fc  # the beam is hidden: the spot pairs of this frame know better than the average
    s = index_frame(xy, snr, c, B, geo)
    if fc is not None and np.hypot(*(fc - c)) > 1.2 and not (acceptable(s) and s["frac"] > 0.7):
        s = better(s, index_frame(xy, snr, fc, B, geo))
    if deep and len(xy) >= 15 and not (acceptable(s) and s["frac"] > 0.6):
        s = better(s, index_frame(xy, snr, s["c"] if s else c, B, geo, deep=True))
    return s


def _one(a):
    """Index one frame. Returns its number, the number of spots, a list of crystals or an error text."""
    i, rec, cfg, det, final = a
    try:
        geo, B, best, pooled = _geo(cfg), bmatrix(average_cell(cfg["cell"])), None, cfg.get("pooled")
        for f in cfg["order"] if final else cfg["order"][:2]:
            xy, snr, beam = _spots(rec, f, det, pooled)
            s = _try(xy, snr, beam, B, geo, pooled, deep=final)
            if s:
                s.update(finder=f, list=(xy, snr), beam=beam)
            best = better(best, s)
            if strong(best):
                break
        n = max(len(v) for v in rec["spots"].values()) if best is None else len(best["list"][0])
        if not acceptable(best):
            return i, n, []
        xy, snr = best.pop("list")
        out, seen = [best], rec["spots"][best["finder"]][:, 3] > 0
        if final:
            rest = _leftover(xy, best["xy"])
            if rest.sum() >= 15:
                t = index_frame(xy[rest], snr[rest], best["c"], B, geo)
                if acceptable(t, second=True):
                    t.update(beam=best["beam"], finder=best["finder"])
                    out.append(t)
        for s in out:  # noise is not a spot that the crystal fails to explain
            s["npeaks"] = s["n"] + int((seen & _leftover(xy, s["xy"])).sum())
        return i, n, out
    except Exception as e:  # one bad file must not stop the run
        return i, -1, repr(e)


def _leftover(xy, taken):
    return np.hypot(xy[:, None, 0] - taken[None, :, 0], xy[:, None, 1] - taken[None, :, 1]).min(1) > 1.5


def _second_look(a):
    """Every plausible orientation for a crystal whose intensities disagree with all others."""
    rec, cfg, det, center, other, finder = a
    try:
        xy, snr, _ = _spots(rec, finder, det, cfg.get("pooled"))
        if other is not None:
            r = _leftover(xy, other)
            xy, snr = xy[r], snr[r]
        s = index_frame(xy, snr, center, bmatrix(average_cell(cfg["cell"])), _geo(cfg), deep=True, wide=True)
        return s["alts"] if s else []
    except Exception:
        return []


def _integrate(a):
    """Integrate every reflection predicted for each (R, c, k) given for this frame."""
    (path, page), cfg, det, sets = a
    im = frames.patch(io.read(path, page), det.mask)
    geo, B = _geo(cfg), bmatrix(cfg["cell"])
    H0, q0 = hkl_list(B, 1 / cfg["dmin"])
    out = []
    for R, c, k, beam in sets:
        g = H0 @ (R @ B).T
        s, lim = geo.excitation(g)
        rho = np.hypot(g[:, 0], g[:, 1])
        ok = np.abs(s) < 0.85 * geo.phi * rho + 0.0012
        H, q, g, s, rho = H0[ok], q0[ok], g[ok], s[ok], rho[ok]
        P = geo.partiality(s, rho)
        ideal = geo.to_px(g, c, k)
        xy = det.raw(ideal, beam)
        I, sig, v = frames.integrate(im, xy[:, 0], xy[:, 1], mask=det.mask)
        v &= (np.hypot(*(ideal - c).T) > 12) & (P > 0.02)
        out.append(dict(h=H[v], q=q[v], I=(I / P)[v], sig=(sig / P)[v], xy=xy[v], raw=I[v], s=s[v]))
    return out


def _progress(pool, fn, tasks, text, log, t0, good=None, chunksize=2):
    """Work through tasks, one line of progress for every tenth of them."""
    res, step = [], max(1, len(tasks) // 10)
    for x in pool.imap(fn, tasks, chunksize=chunksize):
        res.append(x)
        if len(res) % step == 0 or len(res) == len(tasks):
            log(f"{text}: {len(res)} of {len(tasks)}" + (f", {sum(map(good, res))} indexed" if good else "") + f" ({time.time() - t0:.0f} s)")
    return res


def _invented(a):
    """One frame against the true cell and against invented ones: spots, accepted or not, log10 probability."""
    rec, cfg, det, cells = a
    try:
        geo, out = _geo(cfg), []
        for cell in cells:
            best, n = None, 0
            for f in cfg["order"]:
                xy, snr, c = _spots(rec, f, det, cfg.get("pooled"))
                best, n = better(best, _try(xy, snr, c, bmatrix(cell), geo, cfg.get("pooled"))), max(n, len(xy))
                if strong(best):
                    break
            out.append((n, bool(acceptable(best)), best["logp"] if best else 0.0))
        return out if n >= 8 else None
    except Exception:
        return None


def invented_cell_test(pool, recs, cfg, det, log):
    """What a wrong cell of the same volume reaches on the same frames. Nothing later can repair a bad answer here."""
    cells = [average_cell(cfg["cell"])] + single.invented_cells(cfg["cell"], 5)
    got = [g for g in pool.map(_invented, [(r, cfg, det, cells) for r in recs[::max(1, len(recs) // 40)][:40]], chunksize=1) if g]
    if len(got) < 5:
        return None
    p = np.array([[x[2] for x in g] for g in got])
    bar = float(np.percentile(p[:, 1:], 5))
    d = dict(frames=len(got), bar=bar, above_bar=float((p[:, 0] < bar).mean()),
             true=[[g[0][0], -g[0][2]] for g in got], invented=[[x[0], -x[2]] for g in got for x in g[1:]])
    log(f"invented-cell test on {len(got)} frames: at the limit that 5 % of invented cells pass, {100 * d['above_bar']:.0f} % pass with the true cell")
    return d


_CAL = {}


def _rescue(a):
    """A frame that the positions alone did not settle, judged by its intensities against the merged list."""
    rec, cal_path = a
    try:
        if cal_path not in _CAL:
            c = Calibration.load(cal_path)
            _CAL[cal_path] = c, single.Reference(c.ref, c.cell)
        cal, ref = _CAL[cal_path]
        r = single.index_image(io.read(rec["path"], rec["page"]), cal, ref)
        return r["status"], [c for c in r["crystals"] if c["state"] == "ok"][:1]
    except Exception:
        return "error", []


def run_set(source, out, cell, scale, *a, jobs=None, **kw):
    """Index a whole data set. source: folder, list of files or io.Frames. Returns the summary, with one record per frame.
    folders=True copies the frames into good_diffraction, amorphous and background. Other options: see _run_set."""
    with Pool(jobs or max(1, os.cpu_count() or 1)) as pool:
        return _run_set(pool, source, out, cell, scale, *a, **kw)


def _run_set(pool, source, out, cell, scale, kv=200.0, precession=1.0, dmin=0.8, snr=5.5, ncc=0.6, mode="both", min_llr=3.0,
            gap="auto", center=None, pictures=True, exchange=False, rescue=True, min_spots=5, film=None, folders=False, prep=None, log=print):
    """Index a whole data set. source: folder, list of files or io.Frames. Returns the summary.
    folders: copy the frames into good_diffraction, amorphous and background."""
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "log.txt"), "w").close()
    show = log

    def log(text):
        show(text)
        with open(os.path.join(out, "log.txt"), "a", encoding="utf-8") as fh:
            fh.write(str(text) + "\n")

    if abs(cell[3] - 90) > .01 or abs(cell[5] - 90) > .01:
        raise ValueError("merging is done in 2/m: alpha and gamma must be 90 degrees. Single frames can be indexed with any cell")
    fr = io.frames(source, log)
    if not len(fr):
        raise ValueError("no images found")
    cfg = dict(cell=tuple(cell), scale=scale, lam=electron_wavelength(kv), precession=precession, snr=snr, dmin=dmin)
    Bt, Ba = bmatrix(cell), bmatrix(average_cell(cell))
    prep = prep or Preprocessor(ncc, snr, sample=100).fit(fr, log)
    g0 = 0.0 if gap == "auto" else float(gap)
    det = Detector(prep.shape, [g0, g0, 0, 0, 0, 0], prep.mask)
    g = [x for x in pool.map(_gain, [(i, prep.mask) for i in fr.items[::max(1, len(fr) // 60)]]) if np.isfinite(x)]
    gain = max(float(np.median(g)), 1e-6) if g else 1.0
    recs = _progress(pool, analyse.work, [(i, prep.mask, prep.template, ncc, snr, gain) for i in fr.items], "finding spots", log, t0, chunksize=4)
    rows, info_sort = sorting.classify_records(recs, min_spots, film, log)
    counts = {c: sum(r["frame_class"] == c for r in rows) for c in sorting.CLASSES}
    log("sorted: " + ", ".join(f"{n} {c.replace('_', ' ')}" for c, n in counts.items()) + f" ({time.time() - t0:.0f} s)")
    sorting.write_table(rows, out)
    if folders:
        sorting.fill_folders(recs, rows, out, log)
    good = [i for i, r in enumerate(rows) if r["frame_class"] == sorting.CLASSES[0]]
    if len(good) < 10:
        raise ValueError(f"only {len(good)} frames with good diffraction: too few for a data set. Index them one by one with a calibration")
    cfg["order"] = list(analyse.FINDERS)
    sub = good[::max(1, len(good) // 180)]
    task = lambda ids, cfg, det, final=False: [(i, _light(recs[i]), cfg, det, final) for i in ids]
    explained = lambda r: sum(x["n"] - 4 * x["rms"]**2 for *_, s in r if isinstance(s, list) for x in s)
    if center:
        cfg["pooled"] = det.ideal(np.array(center, float))[0].tolist()
    else:
        got = [_spots(recs[i], "cnn", det) for i in good[::max(1, len(good) // 120)]]
        got = [x for x in got if len(x[0]) >= 15]
        if len(got) >= 8:
            pc, contrast = frames.pooled_center([x[:2] for x in got], det.c)
            off = float(np.median([np.hypot(*(x[2] - pc)) for x in got]))
            if contrast > 4 and off > 4:  # either a beam stop, or a beam that wanders: try both
                trial = good[::max(1, len(good) // 40)]
                hits = [explained(pool.map(_one, task(trial, c, det), chunksize=2)) for c in (cfg, dict(cfg, pooled=pc.tolist()))]
                if hits[1] > hits[0]:
                    log(f"direct beam hidden or misleading: centre from pairs of spots, x {pc[0]:.1f} y {pc[1]:.1f}")
                    cfg["pooled"] = pc.tolist()
    probe = good[::max(1, len(good) // 60)]
    if gap == "auto":
        # With an uncorrected gap few frames index, too few to fit it. Try rough values first.
        count = {}
        for g in (0.0, 2.0, 4.0) if not prep.cross else (0.0, 2.0, 4.0, 6.0):
            count[g] = explained(pool.map(_one, task(probe, dict(cfg, order=["cnn"]), Detector(det.shape, [g, g, 0, 0, 0, 0], det.mask)), chunksize=2))
        g0 = max(count, key=count.get)
        log("gap between detector chips, spots explained for each trial value: " + ", ".join(f"{g:.0f} px {c:.0f}" for g, c in count.items()))
        det = Detector(det.shape, [g0, g0, 0, 0, 0, 0], det.mask)
    score = {f: explained(pool.map(_one, task(probe, dict(cfg, order=[f]), det), chunksize=2)) for f in analyse.FINDERS}
    cfg["order"] = sorted(score, key=score.get, reverse=True)
    log("spots explained per finder: " + ", ".join(f"{f} {score[f]:.0f}" for f in cfg["order"]))
    for rnd in range(3):
        got = pool.map(_one, task(sub, cfg, det), chunksize=2)
        sols = [x for _, _, s in got if isinstance(s, list) for x in s]
        if len(sols) < 3:
            err = [s for *_, s in got if isinstance(s, str)]
            if err:
                log(f"{len(err)} frames gave an error, the first: {err[0]}")
            raise ValueError("too few frames fit the cell: check the cell, the pixel size and the voltage")
        cfg["k"] = cfg.get("k", 1.0) * float(np.median([s["k"] for s in sols]))  # overall calibration correction
        m = np.median([s["k"] for s in sols])
        for s in sols:
            s["k"] /= m
        old = det.p.copy()
        det = fit(sols, Ba, Geometry(scale * cfg["k"], cfg["lam"], precession), det, gap=(gap == "auto"))
        cfg["k"] *= float(np.median([s["k"] for s in sols]))
        det, moved = fit_stretch(sols, Ba, Geometry(scale * cfg["k"], cfg["lam"], precession), det)
        log(f"calibration round {rnd + 1}: {len(sols)} of {len(sub)} frames, scale x{cfg['k']:.4f}, "
            + ", ".join(f"{a} {b:.2f}" for a, b in det.describe().items()) + f" ({time.time() - t0:.0f} s)")
        if max(np.abs((det.p - old) * [1, 1, 200, 200, 200, 200]).max(), 200 * moved) < 0.5:
            break
    few = good[::max(1, len(good) // 24)][:24]
    pixel = []
    for f in (.96, .97, .98, .99, 1.0, 1.01, 1.02, 1.03, 1.04):
        pixel.append((f, max(explained(pool.map(_one, task(few, dict(cfg, k=cfg.get("k", 1.0) * f, order=cfg["order"][:1]), det), chunksize=2)), 0) / len(few)))
    decoy = invented_cell_test(pool, [_light(recs[i]) for i in good], cfg, det, log)
    hit = lambda x: isinstance(x[2], list) and len(x[2]) > 0
    res = _progress(pool, _one, task(good, cfg, det, True), "indexing", log, t0, hit)
    geo = Geometry(scale * cfg["k"], cfg["lam"], precession)
    where = lambda i: (recs[i]["path"], recs[i]["page"])

    def shared(res, det):
        keep = [(f, j, x) for f, _, s in res if isinstance(s, list) for j, x in enumerate(s)]
        sols, before, total = [s for *_, s in keep], det, 0.0
        for _ in range(2):
            det = fit(sols, Ba, geo, det, gap=(gap == "auto"))
            new, moved = fit_stretch(sols, Ba, geo, det)
            for s in sols:
                s["xy"] = new.ideal(s["raw"], s["beam"])
            det, total = new, total + moved
        det = fit(sols, Ba, geo, det, gap=(gap == "auto"))
        for s in sols:  # the alternatives were found under the previous distortion
            for a in s["alts"]:
                a["xy"] = det.ideal(before.raw(a["xy"], s["beam"]), s["beam"])
        return keep, sols, det, total

    keep, sols, better_det, moved = shared(res, det)
    missed = [i for i, (_, n, s) in enumerate(res) if isinstance(s, list) and not s and n >= 12]
    if missed and moved > 0.002:  # the distortion is now known better: another chance for the rest
        log(f"distortion improved; second try for {len(missed)} frames ({time.time() - t0:.0f} s)")
        again = pool.map(_one, task([res[i][0] for i in missed], cfg, better_det, True), chunksize=2)
        got = 0
        for i, r in zip(missed, again):
            if isinstance(r[2], list) and r[2]:
                res[i] = r
                got += 1
        log(f"{got} more frames indexed")
        det = better_det
        keep, sols, det, _ = shared(res, det)
    else:
        det = better_det
    log(f"{len(sols)} crystals in {len({f for f, *_ in keep})} frames ({time.time() - t0:.0f} s)")
    alts = [[dict(a) for a in s["alts"]] for s in sols]
    for s, al in zip(sols, alts):  # the first alternative is the solution itself, refined above
        al[0].update(R=s["R"], c=s["c"], k=s["k"], h=s["h"], xy=s["xy"], w=s["w"])
    ref = [[geometric_llr(a, Bt, Ba, geo) for a in al] for al in alts]
    rss = [np.array([[(w[:, None]**2 * np.minimum(d**2, 1.5**2)).sum() for *_, d, w in b] for b in r]) for r in ref]
    dof = sum(2 * len(s["h"]) for s in sols)
    var = sum(r[0].min() for r in rss) / max(dof - 6 * len(sols), 1)
    tasks = [(where(f), cfg, det, [(*b[0][:3], s["beam"]) for b in r]) for (f, _, s), r in zip(keep, ref)]
    flat = iter([o for part in pool.imap(_integrate, tasks, chunksize=4) for o in part])
    for al, r in zip(alts, rss):
        for a, x in zip(al, r):
            a.update(obs=next(flat), llr=float((x[1] - x[0]) / (2 * var)))
    pick = [0] * len(sols)
    for it in range(3 if mode == "both" else 1):
        llr = np.array([al[p]["llr"] for al, p in zip(alts, pick)])
        if not ambiguous(cell):
            flip, conf, info = np.zeros(len(llr), bool), np.full(len(llr), 99.0), dict(mode="a and c differ: no ambiguity")
            break
        flip, conf, info = ambiguity.solve([al[p]["obs"] for al, p in zip(alts, pick)], llr, use_intensity=(mode == "both"))
        if mode != "both" or it == 2:
            break
        # put the current choice first, then let the intensities reconsider the tilts
        order = [[p] + [j for j in range(len(al)) if j != p] for al, p in zip(alts, pick)]
        new = ambiguity.choose_tilts([[al[j] for j in o] for al, o in zip(alts, order)], flip,
                                     [len(al) == 1 for al in alts])
        new = [o[n] for o, n in zip(order, new)]
        if new == pick:
            break
        log(f"{sum(a != b for a, b in zip(new, pick))} tilts revised by intensity agreement")
        pick = new
    alone = None
    if mode == "both" and ambiguous(cell):
        f2, c2, _ = ambiguity.solve([al[p]["obs"] for al, p in zip(alts, pick)], np.zeros(len(pick)))
        sure = c2 >= min_llr
        if sure.sum() >= 10:
            same = float((f2 == flip)[sure].mean())
            alone = max(same, 1 - same)
    if exchange:  # the user has decided that the metric named the axes the wrong way round
        flip = ~flip
    both = [r[p] for r, p in zip(ref, pick)]
    for s, al, p in zip(sols, alts, pick):
        s.update(h=al[p]["h"], xy=al[p]["xy"], n=len(al[p]["h"]))
    final = [o[0] for o in pool.map(_integrate, [(where(f), cfg, det, [(*b[int(x)][:3], s["beam"])]) for (f, _, s), b, x in zip(keep, both, flip)], chunksize=4)]
    use = conf >= min_llr
    if use.sum() < 2:
        use[:] = True
    cc, nc = mg.agreement(final, use)
    bad = np.zeros(len(final), bool)
    if mode == "both":  # crystals that agree with no one are probably misindexed
        bad = mg.disagreeing(cc, nc, use)
        use &= ~bad
        lost = [i for i in np.nonzero(bad)[0]]
        n_back = 0
        if lost and use.sum() >= 20:
            floor = np.median(cc[use]) - 1.5 * 1.4826 * np.median(np.abs(cc[use] - np.median(cc[use])))
            look = []
            for i in lost:
                f, j, s = keep[i]
                o = [x["xy"] for (g, m, x) in keep if g == f and m < j]
                look.append((_light(recs[f]), cfg, det, s["c"], o[0] if o else None, s["finder"]))
            cand = pool.map(_second_look, look, chunksize=1)
            tr = [[geometric_llr(a, Bt, Ba, geo) for a in c] for c in cand]
            ob = pool.map(_integrate, [(where(keep[i][0]), cfg, det, [(*x[:3], sols[i]["beam"]) for b in t for x in b]) for i, t in zip(lost, tr)], chunksize=1)
            for i, c, t, o in zip(lost, cand, tr, ob):
                if not c:
                    continue
                w, m = mg.agreement([x for x, u in zip(final, use) if u] + o, np.arange(use.sum() + len(o)) < use.sum())
                w, m = w[-len(o):], m[-len(o):]
                w = np.where(m >= 25, w, -1)
                b = int(np.argmax(w))
                rival = np.max(np.delete(w, b)) if len(w) > 1 else -1
                if w[b] > floor:
                    a, x = divmod(b, 2)
                    both[i], flip[i], final[i], cc[i] = t[a], bool(x), o[b], w[b]
                    d = [(y[4]**2 * y[5][:, None]**2).sum() for y in t[a]]
                    llr[i] = (d[1] - d[0]) / (2 * var)
                    sols[i].update(h=c[a]["h"], xy=c[a]["xy"], n=len(c[a]["h"]))
                    use[i], bad[i] = True, False
                    n_back += 1
            log(f"{len(lost)} crystals disagreed with the rest; {n_back} of them recovered in another orientation")
    n_doubt = 0
    if decoy and mode == "both":
        # positions no better than what 5 % of the invented cells reach: the intensities have to vouch for the crystal
        c2, n2 = mg.agreement(final, use)
        z2 = np.arctanh(np.clip(c2, -.99, .99)) * np.sqrt(np.maximum(n2 - 3, 0))
        doubt = use & np.array([s["logp"] > decoy["bar"] for s in sols]) & (z2 < 3.5)
        if doubt.any() and (use & ~doubt).sum() >= 2:
            n_doubt = int(doubt.sum())
            use, bad = use & ~doubt, bad | doubt
            log(f"{n_doubt} crystals left out: no better than an invented cell, and their intensities do not agree with the others")
    M = mg.merge([o for o, u in zip(final, use) if u])
    cal = Calibration(cell, scale, cfg["k"], kv, precession, dmin, snr, det, ref=M, name=os.path.basename(os.path.abspath(out)), note=f"from {len(good)} frames",
                      bar=decoy["bar"] if decoy else None, gain=gain, film=info_sort["film_threshold"], template=prep.template, ncc=ncc, order=cfg["order"])
    cal_path = os.path.join(out, "calibration.npz")
    cal.save(cal_path)
    n_rescued, reasons = 0, {}
    rescued = np.zeros(len(final), bool)
    used_first = int(use.sum())
    if rescue and mode == "both" and ambiguous(cell) and use.sum() >= 40 and np.median(cc[use]) > 0.4:
        todo = [i for i, (_, n, s) in enumerate(res) if isinstance(s, list) and not s]
        for i, (status, got) in zip(todo, pool.imap(_rescue, [(dict(path=recs[res[i][0]]["path"], page=recs[res[i][0]]["page"]), cal_path) for i in todo], chunksize=2)):
            reasons[res[i][0]] = status
            if not got:
                continue
            c = got[0]
            sol = dict(c["sol"], beam=c["beam"], h=c["h"], xy=det.ideal(c["xy"], c["beam"]), n=c["n"], npeaks=c["npeaks"], rms=c["rms"])
            keep.append((res[i][0], 0, sol)); sols.append(sol)
            both.append([c["fit"], c["fit"]]); final.append(c["obs"])
            flip, conf, llr = np.append(flip, False), np.append(conf, c["llr"]), np.append(llr, c["llr_geometry"])
            cc, use, bad, rescued = np.append(cc, c["cc"]), np.append(use, True), np.append(bad, False), np.append(rescued, True)
            n_rescued += 1
        log(f"rescue: {n_rescued} of {len(todo)} frames that were not indexed agree with the merged intensities ({time.time() - t0:.0f} s)")
        if n_rescued:
            M = mg.merge([o for o, u in zip(final, use) if u])
            cal.ref = M
            cal.save(cal_path)
    from . import output
    summary = dict(frames=len(recs), frame_classes=counts, frames_to_index=len(good), frames_indexed=len({f for f, *_ in keep}), crystals=len(keep), used=int(use.sum()),
                   used_first_pass=used_first, rescued=n_rescued, left_out_as_chance=n_doubt, unresolved=int((conf < min_llr).sum()), rejected_by_agreement=int(bad.sum()),
                   median_agreement=float(np.median(cc[use])), intensity_only_agreement=alone, finders=cfg["order"], calibration_factor=cfg["k"], detector=det.describe(),
                   position_rms_px=float(np.sqrt(var)), unique_reflections=len(M["h"]), completeness=completeness(M["h"], cell, dmin), completeness_105=completeness(M["h"], cell, 1.05),
                   cc_half=M["cc_half"], r_merge=M["rmerge"], mode=info["mode"], global_label_z=info.get("global_label_z"), global_llr=info.get("global_llr"),
                   absences_seen=mg.absences(M), dmin=dmin, kv=kv, cell=list(cell), invented_cells={k: v for k, v in decoy.items() if k not in ("true", "invented")} if decoy else None)
    for i, x in enumerate(sols):
        x.update(conf=float(conf[i]), llr_geo=float(llr[i]), cc=float(cc[i]))
    rec_out = output.records(recs, rows, res, keep, sols, both, flip, conf, llr, cc, use, rescued, reasons, det, cfg, geo, Bt, min_llr)
    output.tables(out, rec_out, keep, sols, both, flip, final, use, det, geo, Bt, M, recs, cell, decoy)
    from .report import _csv, axis_ratio
    try:
        ratio = axis_ratio(_csv(os.path.join(out, "observed_spots.csv")), _csv(os.path.join(out, "frames.csv")), cell) if ambiguous(cell) else None
    except Exception as e:
        log(f"a/c refinement skipped: {e!r}"); ratio = None
    if ratio:
        summary["a_over_c_refined"], summary["a_over_c_error"] = ratio[:2]
    summary["pixel_check"] = pixel
    summary["status"] = {k: sum(r["status"] == k for r in rec_out) for k in REASONS}
    summary["checks"] = checks(summary)
    summary["ready"] = all(c["passed"] for c in summary["checks"])
    summary["verdict"] = verdict(summary)
    summary["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    output.notes(out, summary)
    log(f"{summary['used']} crystals merged, {len(M['h'])} unique reflections, CC1/2 {M['cc_half']:.2f} ({time.time() - t0:.0f} s)")
    for c in summary["checks"]:
        log(f"{'PASS' if c['passed'] else 'FAIL'}  {c['test']}: {c['detail']}")
    if pictures:
        try:
            from .report import make_report, overview
            overview(out, rec_out, summary, det=det)
            make_report(out, det=det, cell=cell, dmin=dmin, log=lambda *_: None)
            log(f"pictures written ({time.time() - t0:.0f} s)")
        except ImportError:
            log("pictures skipped (matplotlib or pandas is not installed)")
    return dict(summary, records=rec_out)

def completeness(h, cell, dmin):
    """Share of the possible unique reflections to this resolution."""
    B = bmatrix(cell)
    H, _ = hkl_list(B, 1 / dmin)
    return float((np.linalg.norm(np.asarray(h) @ B.T, axis=1) <= 1 / dmin).sum() / max(len(np.unique(asu(H), axis=0)), 1))


def _light(rec):
    return dict(centre=rec["centre"], spots=rec["spots"])


def _gain(a):
    (name, path, page), mask = a
    try:
        return sorting.electron_size(frames.patch(io.read(path, page), mask))
    except Exception:
        return np.nan


REASONS = dict(indexed="indexed, a/c setting decided", indexed_second="indexed; a second crystal is also present",
               rescued="weaker fit, accepted because its intensities agree with the other frames",
               undecided="indexed, but a/c is undecided or the intensities disagree with the other frames",
               blank="no diffraction: empty hole, grid bar or lost beam", amorphous="only the diffuse rings of the support film",
               few="too few spots for a unique orientation", rings="spots lie on common rings: ice or many small crystals",
               no_solution="enough spots, but no orientation of the given cell explains them", error="the file could not be read")
ACCEPT_N = 8


REASON = dict(no_spots="no diffraction spots", amorphous="only diffuse rings", too_few="too few spots", unconfirmed="an orientation fits, but the intensities do not back it",
              undecided="a/c setting undecided")


def checks(s):
    """Pass or fail, with the number behind it. The naming of the axes is a test of its own: frames can agree perfectly
    with each other and still carry exchanged names."""
    d, z = s.get("invented_cells"), s.get("global_label_z")
    r, e = s.get("a_over_c_refined"), max(s.get("a_over_c_error") or 1, 1e-5)
    w = s["cell"][0] / s["cell"][2]
    out = []
    add = lambda name, ok, text: out.append(dict(test=name, passed=bool(ok), detail=text))
    if d:
        add("the cell beats invented cells", d["above_bar"] >= .3, f"{100 * d['above_bar']:.0f} % of frames pass a limit that 5 % of invented cells pass; at least 30 % needed")
    add("crystals agree with each other", s["median_agreement"] >= .4, f"median correlation {s['median_agreement']:.2f}; at least 0.40 needed")
    add("half of the good frames are used", s["used"] >= .5 * s["frames_to_index"], f"{s['used']} crystals from {s['frames_to_index']} frames with good diffraction; half needed")
    if s.get("intensity_only_agreement") is not None:
        add("intensities alone give the same a/c setting", s["intensity_only_agreement"] >= .9, f"{100 * s['intensity_only_agreement']:.0f} % of crystals; at least 90 % needed")
    add("half data sets agree (CC1/2)", s["cc_half"] >= .5, f"{s['cc_half']:.2f}; at least 0.50 needed")
    add("the list is complete to 1.05 A", s["completeness_105"] >= .7, f"{100 * s['completeness_105']:.0f} %; at least 70 % needed")
    if z is not None:
        add("a and c are named by the spot positions", z >= 3, f"{z:.1f} sigma; at least 3 needed. If this fails, a and c may be exchanged throughout: use merged_ac_exchanged.hkl as well")
    if r is not None:
        add("refined a/c is nearer these labels", abs(r - w) < abs(r - 1 / w), f"{r:.4f} +- {e:.4f}; these labels {w:.4f}, exchanged {1 / w:.4f}")
    return out


def verdict(s):
    """Plain statements about whether the result can be trusted. The absences are only reported:
    nothing in the indexing has used them."""
    v = []
    z, a = s["global_label_z"], s["absences_seen"]
    if s["median_agreement"] < 0.4:
        return [f"DO NOT USE: the crystals do not agree with each other (median correlation {s['median_agreement']:.2f}). "
                "The orientations are probably wrong. Check the beam centre, the pixel size and the voltage."]
    if z is not None:
        v.append(f"a/c naming from the cell: {z:.1f} sigma, " + ("clear" if z > 5 else "usable" if z > 3 else "NOT DECIDED"))
    if "a_over_c_refined" in s:
        r, e = s["a_over_c_refined"], max(s["a_over_c_error"], 1e-5)
        w = s["cell"][0] / s["cell"][2]
        v.append(f"a/c refined from spot positions: {r:.4f} +- {e:.4f}; these labels need {w:.4f}, exchanged labels {1 / w:.4f}")
    l, h = a["h0l_l_odd"], a["h0l_h_odd_l_even"]
    if l is not None and h is not None:
        if l < 0.35 and l < 0.6 * h:
            v.append("h0l with l odd is weak: agrees with P21/c and these labels")
        elif h < 0.35 and h < 0.6 * l:
            v.append("h0l with h odd is weak: in P21/c this means a and c are EXCHANGED throughout; merged_ac_exchanged.hkl holds the same data with the labels exchanged")
        else:
            v.append("no clear c-glide absence: settings may be mixed, or multiple scattering is strong")
    if abs(s["calibration_factor"] - 1) > 0.03:
        v.append("the calibration moved by more than 3 %: check the pixel size")
    if s["frames_indexed"] < 0.2 * s["frames_to_index"]:
        v.append("few frames indexed: look at gallery.png and check the cell and the pixel size")
    return v


# ---------------------------------------------------------------- the interface of version 1, so that its notebook still runs
class WithBackup:
    """Preprocessor plus the other finders. Kept for compatibility: the chain of finders is always on."""

    def __init__(self, prep):
        self.prep = prep

    def __call__(self, im):
        return self.prep(im)


def decoy_bar(ix, spots, n_cells=6, log=print):
    """Index the same spots with the true cell and with invented ones. spots: list of (peaks, centre)."""
    from .index import Indexer
    cells = [ix] + [Indexer(c, ix.scale, ix.kv, ix.precession) for c in single.invented_cells(ix.cell, n_cells)]
    sets = [(p, c) for p, c in spots if len(p) >= ACCEPT_N]
    T, D = [], []
    for p, c in sets[::max(1, len(sets) // 40)][:40]:
        for j, k in enumerate(cells):
            s = k(p, c)
            (D if j else T).append((len(p), -s["logp"] if s else 0.0))
    D, T = np.array(D or [(0, 0)], float), np.array(T or [(0, 0)], float)
    b1 = max(np.polyfit(*D.T, 1)[0], 0) if len(D) > 10 and np.ptp(D[:, 0]) > 5 else 0.0
    b0 = float(np.percentile(D[:, 1] - b1 * D[:, 0], 90))
    rate = lambda A: float((A[:, 1] > b0 + b1 * A[:, 0]).mean())
    d = dict(decoy=D.tolist(), true=T.tolist(), bar=(b0, float(b1)), true_rate=rate(T), decoy_rate=rate(D))
    log(f"decoy test on {len(T)} frames: {100 * d['true_rate']:.0f}% of them beat the bar with the true cell, {100 * d['decoy_rate']:.0f}% with invented cells")
    return d


def run(source, cell, out, scale, kv=200.0, precession=1.0, prepare=None, bar=None, **kw):
    """Version 1: returns indexer, names, one record per frame, and a dict about the result."""
    from .index import Indexer
    prep = prepare.prep if isinstance(prepare, WithBackup) else prepare
    s = run_set(source, out, cell, scale, kv, precession, prep=prep, **kw)
    recs = s.pop("records")
    s["completeness"] = s["completeness_105"]
    return Indexer(cell, scale * s["calibration_factor"], kv, precession), [r["name"] for r in recs], recs, s


def write_hkl(path, h, I, sig):
    mg.write_shelx(path, h, I, sig)
