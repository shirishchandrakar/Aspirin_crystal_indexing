"""Cell mathematics under the names of version 1."""
from .geometry import SWAP, ambiguous, asu as laue_2m, average_cell, bmatrix, electron_wavelength, hkl_list  # noqa: F401


def swap(h):
    """(h, k, l) -> (l, -k, h): the same reflection with a and c exchanged."""
    import numpy as np
    return np.asarray(h) @ SWAP.T
