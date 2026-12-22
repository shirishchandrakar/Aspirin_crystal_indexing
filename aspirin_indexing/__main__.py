"""Command line: python -m aspirin_indexing FOLDER -o OUT, python -m aspirin_indexing check OUT CIF, python -m aspirin_indexing.gui"""
import argparse, sys


def check(out, cif, log=print):
    """Correlation of the measured amplitudes with those of a known structure, for both namings of a and c.
    Changes nothing. Returns both numbers."""
    from .cif import compare
    r = compare(out, cif)
    log(f"correlation with |F| from the CIF, as submitted: {r['as submitted']:.3f}")
    log(f"correlation with |F| from the CIF, a and c exchanged: {r['exchanged']:.3f}")
    log(f"the same without the common fall-off with angle: {r['as submitted, flattened']:.3f} and {r['exchanged, flattened']:.3f}")
    if r["exchanged"] > r["as submitted"] + .1:
        log("The axes are named the wrong way round: merged_ac_exchanged.hkl is the list that matches this CIF.")
    return {k: r[k] for k in ("as submitted", "exchanged")}


def main():
    if sys.argv[1:2] == ["check"]:
        return check(*sys.argv[2:4])
    from .pipeline import run_set
    p = argparse.ArgumentParser("aspirin_indexing", description="Serial electron diffraction: index every frame in one a/c setting and merge.")
    p.add_argument("source", help="folder with the frames, or a stack")
    p.add_argument("-o", "--out", default="results")
    p.add_argument("--cell", type=float, nargs=6, default=[11.429, 6.597, 11.395, 90, 95.750, 90])
    p.add_argument("--scale", type=float, default=0.00583, help="1/Angstrom per pixel")
    p.add_argument("--kv", type=float, default=200.0)
    p.add_argument("--precession", type=float, default=1.0, help="semi-angle in degrees")
    p.add_argument("--dmin", type=float, default=0.8)
    p.add_argument("--snr", type=float, default=5.5)
    p.add_argument("--ncc", type=float, default=0.6, help="threshold of the template finder")
    p.add_argument("--mode", choices=["both", "geometry"], default="both", help="geometry: spot positions only, no comparison of intensities")
    p.add_argument("--min-llr", type=float, default=3.0, help="crystals below this a/c evidence are left out")
    p.add_argument("--min-spots", type=int, default=5, help="clear spots a frame needs to count as good")
    p.add_argument("--gap", default="auto", help="px missing between the chips of a quad detector, or auto")
    p.add_argument("--center", type=float, nargs=2, help="direct beam x y, if a beam stop hides it")
    p.add_argument("--folders", action="store_true", help="copy the frames into good_diffraction, amorphous and background")
    p.add_argument("--exchange", action="store_true", help="exchange all a and c labels at the end")
    p.add_argument("--no-rescue", dest="rescue", action="store_false")
    p.add_argument("--no-pictures", dest="pictures", action="store_false")
    p.add_argument("--jobs", type=int)
    a = vars(p.parse_args())
    if a["mode"] == "geometry":
        a["min_llr"] = 0.0
    try:
        s = run_set(a.pop("source"), a.pop("out"), a.pop("cell"), a.pop("scale"), **a)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"stopped: {e}")
    print("READY" if s["ready"] else "NOT READY: see the FAIL lines")


if __name__ == "__main__":
    main()
