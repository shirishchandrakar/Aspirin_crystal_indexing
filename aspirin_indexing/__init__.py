"""Aspirin crystal indexing: serial electron diffraction, indexed consistently when a and c are nearly equal."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_v, "1")
__version__ = "2.1"
