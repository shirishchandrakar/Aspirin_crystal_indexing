"""What a finished run knows about the microscope and the crystal, in one file.

It holds the detector and lens corrections, the settings and, if there is one, the merged reflection list. With it a
new frame can be indexed on its own, and its a/c setting decided by comparing its intensities with that list."""
import json, os
import numpy as np
from .detector import Detector

BUNDLED = os.path.join(os.path.dirname(__file__), "profiles")


class Calibration:
    def __init__(self, cell, scale, k=1.0, kv=200.0, precession=1.0, dmin=0.8, snr=5.5, det=None, gain=None, film=0.0,
                 ref=None, name="", note="", bar=None, template=None, ncc=0.6, order=None):
        self.cell, self.scale, self.k = tuple(map(float, cell)), float(scale), float(k)
        self.kv, self.precession, self.dmin, self.snr = float(kv), float(precession), float(dmin), float(snr)
        self.det, self.gain, self.film = det, gain, film
        self.ref = ref  # dict(h, I, sig) in the final labels, or None
        self.bar = bar  # what invented cells reach: log10 probability that 95 % of them do not pass
        self.name, self.note = name, note
        if template is None:  # a round spot of usual size
            y, x = np.mgrid[-5:6, -5:6]
            template = np.exp(-(x**2 + y**2) / (2 * 1.3**2))
        self.template, self.ncc, self.order = np.asarray(template, float), float(ncc), list(order or ("cnn", "template", "counts"))

    def save(self, path):
        d = self.det
        meta = dict(cell=self.cell, scale=self.scale, k=self.k, kv=self.kv, precession=self.precession, dmin=self.dmin, snr=self.snr,
                    gain=self.gain, film=self.film, name=self.name, note=self.note, bar=self.bar, ncc=self.ncc, order=self.order, format=2)
        a = dict(meta=np.array(json.dumps(meta)), shape=np.array(d.shape), p=d.p, template=self.template)
        if d.stretch is not None:
            a["stretch"] = d.stretch
        if d.mask is not None:
            a["mask"] = np.array(np.nonzero(d.mask), np.int32)
        if self.ref is not None:
            a.update(h=np.asarray(self.ref["h"], np.int16), I=self.ref["I"], sig=self.ref["sig"])
        np.savez_compressed(path, **a)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
            m.pop("format", None)
            shape = tuple(int(v) for v in z["shape"])
            mask = None
            if "mask" in z:
                mask = np.zeros(shape, bool)
                mask[tuple(z["mask"])] = True
            det = Detector(shape, z["p"], mask, z["stretch"] if "stretch" in z else None)
            ref = dict(h=z["h"].astype(int), I=z["I"], sig=z["sig"]) if "h" in z else None
            t = z["template"] if "template" in z else None
        return cls(det=det, ref=ref, template=t, **m)


def bundled():
    return sorted(os.path.join(BUNDLED, f) for f in os.listdir(BUNDLED) if f.endswith(".npz")) if os.path.isdir(BUNDLED) else []
