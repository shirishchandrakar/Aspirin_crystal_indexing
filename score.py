"""Compare a run on simulated frames with the truth."""
import csv, json, os, sys
import numpy as np
from aspirin_indexing.geometry import SWAP, asu, bmatrix, electron_wavelength, hkl_list


def score(sim, out):
    T = json.load(open(os.path.join(sim, "truth.json")))
    B = bmatrix(T["cell"])
    lam = electron_wavelength(200)
    H, q = hkl_list(B, 1.28)
    key = lambda h: asu(h) @ [10000, 100, 1]
    kt, kx = key(H), key(H @ SWAP.T)
    per = {}
    for r in csv.DictReader(open(os.path.join(out, "observed_spots.csv"))):
        per.setdefault((r["file"], r["crystal"]), []).append([float(r[c]) for c in ("h", "k", "l", "x", "y")])
    tr = {f["file"]: f for f in T["frames"]}
    rows = []
    for r in csv.DictReader(open(os.path.join(out, "frames.csv"))):
        t = tr[r["file"]]
        d = dict(file=r["file"], rescued=r["status"] == "rescued", kind=t["kind"], indexed=r["status"] in ("indexed", "rescued"), used=r["used"] == "1", correct=None, setting=None)
        if d["indexed"]:
            a = np.array(per[r["file"], r["crystal"]])
            ka, best = key(a[:, :3].astype(int)), (0, None)
            for R in t["R"]:  # indices given to the observed spots against the true reflections there
                g = H @ (np.array(R).reshape(3, 3) @ B).T
                rho = np.hypot(g[:, 0], g[:, 1])
                e = np.abs(g[:, 2] + lam * rho**2 / 2) < np.radians(1) * rho + .006
                xy = g[e, :2] / (0.00583 * T["cal"]) + t["c"]
                gp = T.get("gap", 0); mid = T.get("N", 512) / 2
                if gp:
                    xy = np.where(np.abs(xy - mid) > gp / 2, xy - np.sign(xy - mid) * gp / 2, mid)
                near = np.hypot(xy[:, 0] - a[:, 3, None], xy[:, 1] - a[:, 4, None]) < 7
                for s, k in ((1, kt), (0, kx)):
                    f = (near & (k[e] == ka[:, None])).any(1).mean()
                    if f > best[0]:
                        best = (f, s)
            d.update(angle=1 - best[0], correct=best[0] > 0.9, setting=best[1], llr=float(r["llr_total"]), geo=float(r["llr_geometry"]), swapped=int(r["swapped"]))
        rows.append(d)
    ix = [d for d in rows if d["indexed"]]
    ok = [d for d in ix if d["correct"]]
    us = [d for d in ok if d["used"]]
    I0 = {tuple(asu([x[:3]])[0]): x[3] for x in T["I"]}
    M = np.genfromtxt(os.path.join(out, "merged.csv"), delimiter=",", names=True)
    h = np.column_stack([M["h"], M["k"], M["l"]]).astype(int)
    cc = lambda hh: float(np.corrcoef(np.sqrt(np.clip(M["I"], 0, None)), [np.sqrt(I0[tuple(x)]) for x in asu(hh)])[0, 1])
    geo_alone = [(d["geo"] < 0) == bool(d["swapped"]) if d["setting"] else (d["geo"] < 0) != bool(d["swapped"]) for d in ok]
    rs = [d for d in ix if d["rescued"]]
    return dict(rescued=len(rs), rescued_indices_right=len([d for d in rs if d["correct"]]), rescued_setting_right=sum(bool(d["setting"]) for d in rs if d["correct"]), good_frames=sum(d["kind"] == "good" for d in rows), good_indexed=sum(d["kind"] == "good" for d in ix),
                indexed=len(ix), misindexed=len(ix) - len(ok), blank_indexed=sum(d["kind"] == "blank" for d in ix),
                setting_correct_all=sum(d["setting"] for d in ok), of_correct=len(ok),
                setting_correct_used=sum(d["setting"] for d in us), of_used=len(us),
                geometry_alone_correct=int(sum(geo_alone)), 
                cc_true=cc(h), cc_swapped=cc(h @ SWAP.T)), rows


if __name__ == "__main__":
    print(json.dumps(score(*sys.argv[1:3])[0], indent=1))
