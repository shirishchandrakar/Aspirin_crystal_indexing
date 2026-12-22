"""Reading frames: single images, stacks and whole folders, one interface for all."""
import os
import numpy as np
from .frames import clean

DIRECT = (".tif", ".tiff", ".npy", ".mrc", ".png", ".jpg", ".jpeg")
OTHER = (".blo", ".mib", ".h5", ".hdf5", ".hspy", ".dm3", ".dm4", ".emd", ".ser")  # read through rosettasciio, if installed
_OPEN = {}


def _array(path):
    """All frames of a file as (n, height, width), without loading more than needed where the format allows it."""
    e = os.path.splitext(path)[1].lower()
    if e in (".tif", ".tiff"):
        import tifffile
        try:
            a = tifffile.memmap(path, mode="r")
        except Exception:
            a = tifffile.imread(path)
    elif e == ".npy":
        a = np.load(path, mmap_mode="r", allow_pickle=False)
    elif e == ".mrc":
        h = np.fromfile(path, "<i4", 256)
        nx, ny, nz, mode = h[:4]
        kind = {0: "i1", 1: "<i2", 2: "<f4", 6: "<u2"}.get(int(mode))
        if kind is None:
            raise ValueError(f"MRC mode {mode} is not supported")
        a = np.memmap(path, kind, "r", offset=1024 + int(h[23]), shape=(int(nz), int(ny), int(nx)))
    elif e in (".png", ".jpg", ".jpeg"):
        from PIL import Image
        a = np.asarray(Image.open(path))
    elif e in OTHER:
        try:
            import rsciio
        except ImportError:
            raise ValueError(f"{e} files need one more package: pip install rosettasciio")
        import importlib
        plug = next((p for p in rsciio.IO_PLUGINS if e[1:] in [x.lower() for x in p["file_extensions"]]), None)
        if plug is None:
            raise ValueError(f"rosettasciio cannot read {e}")
        sig = max(importlib.import_module(plug["api"]).file_reader(path, lazy=False), key=lambda s: np.size(s["data"]))
        a = np.asarray(sig["data"])
    else:
        raise ValueError(f"file type {e or '(none)'} is not supported")
    if a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] > 16:
        a = np.asarray(a)[..., :3].mean(2)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2:
        a = a[None]
    if a.ndim < 3 or min(a.shape[-2:]) < 64:
        raise ValueError(f"not a diffraction image or a stack of them: shape {a.shape}")
    return a.reshape(-1, *a.shape[-2:])


def count(path):
    return len(_array(path))


def read(path, page=0):
    """One frame as clean floats. Stacks stay open between calls."""
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    if _OPEN.get("key") != key:
        a = _array(path)
        if len(a) == 1:
            return clean(np.array(a[0]))
        _OPEN.update(key=key, a=a)
    return clean(np.array(_OPEN["a"][page]))


class Frames:
    """Iterates over (name, image). Knows its files, so the work can be shared out to several processes."""

    def __init__(self, items):
        self.items = items  # (name, path, page)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        for n, p, i in self.items:
            yield n, read(p, i)

    def sample(self, n):
        out = []
        for _, p, i in self.items[::max(1, len(self.items) // n)][:n]:
            try:
                out.append(read(p, i))
            except Exception:
                pass
        return out


def frames(source, log=print):
    """Folder (with its subfolders), one file, or a list of files."""
    if isinstance(source, Frames):
        return source
    if isinstance(source, (list, tuple)):
        files, root = list(source), None
    elif os.path.isdir(source):
        files, root = sorted(os.path.join(d, f) for d, _, fs in os.walk(source) for f in fs if f.lower().endswith(DIRECT + OTHER)), source
    elif os.path.exists(source):
        files, root = [source], None
    else:
        raise FileNotFoundError(f"not found: {source}")
    out, sizes = [], {}
    for f in files:
        # files of one size hold the same number of frames: open only the first of them
        k = (os.path.splitext(f)[1].lower(), os.path.getsize(f))
        if k not in sizes or k[0] not in (".tif", ".tiff", ".npy", ".mrc"):
            try:
                sizes[k] = count(f)
            except Exception as e:
                log(f"skipped {os.path.basename(f)}: {e}")
                sizes[k] = 0
        n = sizes[k]
        name = os.path.relpath(f, root).replace(os.sep, "/") if root else os.path.basename(f)
        out += [(name if n == 1 else f"{name}#{i + 1}", f, i) for i in range(n)]
    return Frames(out)
