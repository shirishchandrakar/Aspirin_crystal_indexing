"""Indexer of version 1: one frame's spots against one cell."""
import numpy as np
from .geometry import average_cell, bmatrix, electron_wavelength
from .indexing import Geometry, acceptable, index_frame


class Indexer:
    def __init__(self, cell, scale, kv=200.0, precession=1.0):
        self.cell, self.scale, self.kv, self.precession = tuple(cell), scale, kv, precession
        self.B = bmatrix(average_cell(cell))
        self.geo = Geometry(scale, electron_wavelength(kv), precession)

    def __call__(self, peaks, centre, deep=False):
        """peaks: x, y and, if known, the signal-to-noise ratio. Returns the best orientation or None."""
        p = np.atleast_2d(np.asarray(peaks, float))
        if p.shape[1] < 2 or len(p) < 8:
            return None
        snr = p[:, 2] if p.shape[1] > 2 else np.full(len(p), 10.0)
        return index_frame(p[:, :2], snr, np.asarray(centre, float), self.B, self.geo, deep=deep)

    accepted = staticmethod(acceptable)
