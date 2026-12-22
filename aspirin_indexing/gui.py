"""Window for indexing: python -m aspirin_indexing.gui

A small web server on this computer only, shown in the browser. Nothing is sent anywhere. Frames are indexed in worker
processes, so the window stays responsive."""
import argparse, csv, glob, io, json, os, re, secrets, shutil, signal, struct, subprocess, sys, tempfile, threading, time, webbrowser, zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
import numpy as np
from . import __version__, io as fio, single
from .calibration import Calibration, bundled
from .detector import Detector
from .geometry import ambiguous

PAGE = os.path.join(os.path.dirname(__file__), "gui.html")
_W = {}


def _follow_parent():
    """A worker ends with the window, also when the window is killed and cannot tell its workers."""
    import multiprocessing as mp

    def wait():
        mp.parent_process().join()
        os._exit(0)
    threading.Thread(target=wait, daemon=True).start()


def _warm(cal_path):
    """Load everything a worker needs before the first image arrives."""
    from . import analyse
    analyse.net()
    _setup(cal_path, {})
    single.index_image(np.random.default_rng(0).poisson(3, _W["cal"].det.shape).astype(np.float32), _W["cal"], None)
    time.sleep(.2)  # so that each worker gets one of these


def _setup(cal_path, over):
    key = (cal_path, os.path.getmtime(cal_path), json.dumps(over, sort_keys=True))
    if _W.get("key") != key:
        cal = load_cal(cal_path, over)
        _W.update(key=key, cal=cal, ref=single.Reference(cal.ref, cal.cell) if cal.ref is not None else None)


def _work(path, page, cal_path, over, decoys):
    """Runs in a worker process. Everything returned is plain data."""
    try:
        _setup(cal_path, over)
        cal = _W["cal"]
        t = time.time()
        r = single.index_image(fio.read(path, page), cal, _W["ref"], decoys=decoys, center=over.get("center"))
        f = lambda a, n=2: np.round(np.asarray(a, float), n).tolist()
        out = dict(status=r["status"], clear=r["clear"], center=f(r["center"]), peaks=f(r["peaks"]), grade=r["grade"].astype(int).tolist(), warning=r["warning"], decoy=r["decoy"], finder=r["finder"],
                   seconds=round(time.time() - t, 1), amb=ambiguous(cal.cell), has_ref=_W["ref"] is not None, crystals=[])
        for c in r["crystals"]:
            o = c["obs"]
            uvw, ang = single.zone(c["R"], cal.cell)
            snr = np.where(o["rawsig"] > 0, o["raw"] / o["rawsig"], 0)
            out["crystals"].append(dict(
                state=c["state"], rescued=c["rescued"], n=c["n"], npeaks=c["npeaks"], clear=c["clear"], rms=round(c["rms"], 2), logp=round(c["logp"], 1),
                llr=round(min(c["llr"], 99), 1), llr_geometry=round(c["llr_geometry"], 1), cc=round(c["cc"], 2), ncc=c["ncc"], z=round(c["z"], 1),
                z_null=None if c["z_null"] is None else round(c["z_null"], 1), zone=uvw, zone_angle=round(ang, 1), R=f(c["R"], 6), scale=round(float(c["k"]), 4),
                h=c["h"].tolist(), xy=f(c["xy"]), calc=f(c["calc"]),
                pred=dict(h=o["h"].tolist(), xy=f(o["xy"]), I=[float(f"{v:.5g}") for v in o["I"]], sig=[float(f"{v:.4g}") for v in o["sig"]], d=f(1 / o["q"], 3), snr=f(snr, 1))))
        return out
    except Exception as e:
        return dict(status="error", error=f"{type(e).__name__}: {e}", crystals=[], peaks=[])


def load_cal(path, over):
    cal = Calibration.load(path)
    if over.get("cell"):
        cell = tuple(float(v) for v in over["cell"])
        if max(abs(a / b - 1) for a, b in zip(cell, cal.cell)) > .002:
            cal.ref, cal.bar = None, None  # another crystal: the stored intensities do not apply
        cal.cell = cell
    for k in ("scale", "kv", "precession", "snr"):
        if over.get(k):
            v = float(over[k])
            if k == "scale" and abs(v / cal.scale - 1) > 1e-6:
                cal.k = 1.0
            setattr(cal, k, v)
    if over.get("plain"):
        cal.det = Detector(cal.det.shape, None, cal.det.mask)
    return cal


def check_settings(o):
    """Only known keys, only sensible numbers."""
    out, lim = {}, dict(scale=(1e-5, 1), kv=(20, 1500), precession=(0, 5), snr=(2, 50))
    for k, (a, b) in lim.items():
        if o.get(k) not in (None, ""):
            v = float(o[k])
            if not a <= v <= b:
                raise ValueError(f"{k} = {v:g} is outside {a:g} to {b:g}")
            out[k] = v
    if o.get("cell"):
        c = [float(v) for v in o["cell"]]
        if len(c) != 6 or not all(2 <= v <= 200 for v in c[:3]) or not all(30 <= v <= 150 for v in c[3:]):
            raise ValueError("the cell needs three lengths (2 to 200 A) and three angles (30 to 150 degrees)")
        al, be, ga = np.radians(c[3:])
        if 1 - np.cos(al)**2 - np.cos(be)**2 - np.cos(ga)**2 + 2 * np.cos(al) * np.cos(be) * np.cos(ga) <= 1e-4:
            raise ValueError("these three angles do not form a cell")
        out["cell"] = c
    if o.get("center"):
        c = [float(v) for v in o["center"]]
        if len(c) == 2 and all(0 < v < 20000 for v in c):
            out["center"] = c
    if o.get("plain"):
        out["plain"] = True
    return out


def png(v):
    """8-bit grey PNG."""
    h, w = v.shape
    raw = np.hstack([np.zeros((h, 1), np.uint8), v]).tobytes()
    part = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + part(b"IDAT", zlib.compress(raw, 1)) + part(b"IEND", b"")


class App:
    def __init__(self, jobs=None):
        self.lock = threading.RLock()
        self.news, self.v = threading.Condition(), 1
        self.pngs = OrderedDict()
        self.items, self.next = OrderedDict(), 1
        self.tmp = tempfile.mkdtemp(prefix="aspirin_indexing_")
        self.jobs = jobs or max(1, min(4, (os.cpu_count() or 2) - 1))
        self.pool = None
        self.cals = list(bundled())
        self.run = None
        threading.Thread(target=self.executor, daemon=True).start()

    def executor(self):
        with self.lock:
            if self.pool is None:
                import multiprocessing as mp
                self.pool = ProcessPoolExecutor(self.jobs, mp_context=mp.get_context("spawn"), initializer=_follow_parent)
                for _ in range(self.jobs if self.cals else 0):
                    self.pool.submit(_warm, self.cals[0])
            return self.pool

    def touch(self, *items):
        """Something changed: wake the page, which is waiting for news."""
        with self.news:
            self.v += 1
            for it in items:
                it["v"] = self.v
            self.news.notify_all()

    def wait(self, v, seconds=20):
        with self.news:
            self.news.wait_for(lambda: self.v > v, seconds)

    def add(self, path):
        path = os.path.expanduser(path.strip().strip('"'))
        if os.path.isdir(path):
            fs = path
        elif os.path.isfile(path):
            fs = [path]
            fio.count(path)  # says what is wrong with an unreadable file
        else:
            raise ValueError(f"not found: {path}")
        fr = fio.frames(fs, log=lambda *_: None)
        if not len(fr):
            raise ValueError("no images in this folder")
        new = []
        with self.lock:
            for n, f, i in fr.items:
                self.items[self.next] = dict(id=self.next, path=f, page=i, name=n, state="new", result=None, v=0)
                new.append(self.next)
                self.next += 1
        self.touch(*[self.items[i] for i in new])
        return new

    def index(self, ids, cal, over, decoys):
        if cal not in self.cals:
            raise ValueError("choose a calibration first")
        for i in ids:
            with self.lock:
                it = self.items.get(i)
                if it is None or it["state"] == "busy":
                    continue
                it.update(state="busy", result=None)
            self.touch(it)
            f = self.executor().submit(_work, it["path"], it["page"], cal, over, decoys)
            it["future"] = f
            f.add_done_callback(lambda f, it=it: self.done(f, it))

    def done(self, f, it):
        if f.cancelled():
            it.update(state="new")
            return self.touch(it)
        e = f.exception()
        it.update(result=dict(status="error", error=str(e), crystals=[], peaks=[]) if e else f.result(), state="done")
        if e and "process" in str(e).lower():
            self.pool = None  # a worker died: start fresh ones next time
        self.touch(it)

    def brief(self, since=0):
        with self.lock:
            out = []
            for it in self.items.values():
                if it["v"] <= since:
                    continue
                r = it["result"]
                c = r["crystals"][0] if r and r["crystals"] else None
                out.append(dict(id=it["id"], name=it["name"], state=it["state"], status=r["status"] if r else None, n=c["n"] if c else None, npeaks=c["npeaks"] if c else (sum(g > 0 for g in r.get("grade", [])) if r else None)))
            return out

    def picture(self, i):
        if i in self.pngs:
            return self.pngs[i]
        it = self.items[i]
        v = np.log1p(fio.read(it["path"], it["page"]))
        few = v[::3, ::3]
        a, b = np.percentile(few, 5), max(np.percentile(few, 99.8), 1e-3)
        self.pngs[i] = p = png((255 - 255 * np.clip((v - a) / max(b - a, 1e-6), 0, 1)).astype(np.uint8))
        while len(self.pngs) > 300:
            self.pngs.popitem(last=False)
        return p

    # ---- results as files
    def table(self, ids, what):
        b = io.StringIO()
        w = csv.writer(b, lineterminator="\n")
        its = [self.items[i] for i in ids if i in self.items and self.items[i]["state"] == "done"]
        if what == "frames":
            w.writerow("file status crystal state rescued spots_indexed spots_found rms_px log10_chance ac_llr ac_llr_positions agreement z zone_u zone_v zone_w zone_angle_deg r11 r12 r13 r21 r22 r23 r31 r32 r33".split())
            for it in its:
                r = it["result"]
                if not r["crystals"]:
                    w.writerow([it["name"], r["status"], 0])
                for j, c in enumerate(r["crystals"]):
                    w.writerow([it["name"], r["status"], j + 1, c["state"], int(c["rescued"]), c["n"], c["npeaks"], c["rms"], c["logp"], c["llr"], c["llr_geometry"], c["cc"], c["z"],
                                *c["zone"], c["zone_angle"], *[v for row in c["R"] for v in row]])
        elif what == "spots":
            w.writerow("file crystal state h k l x y x_calc y_calc".split())
            for it in its:
                for j, c in enumerate(it["result"]["crystals"]):
                    w.writerows([it["name"], j + 1, c["state"], *h, *p, *q] for h, p, q in zip(c["h"], c["xy"], c["calc"]))
        elif what == "reflections":
            w.writerow("file crystal state h k l I sigma d_A x y".split())
            for it in its:
                for j, c in enumerate(it["result"]["crystals"]):
                    p = c["pred"]
                    w.writerows([it["name"], j + 1, c["state"], *h, I, s, d, *xy] for h, I, s, d, xy in zip(p["h"], p["I"], p["sig"], p["d"], p["xy"]))
        else:
            raise ValueError("unknown table")
        return b.getvalue()

    # ---- whole data set
    def start_run(self, d):
        if self.run and self.run["proc"].poll() is None:
            raise ValueError("a run is already going")
        raw, out = (os.path.expanduser(str(d.get(k, "")).strip().strip('"')) for k in ("raw", "out"))
        if not raw or not os.path.exists(raw):
            raise ValueError(f"raw frames not found: {raw or '(empty)'}")
        if not out:
            raise ValueError("give a result folder")
        o = check_settings(d)
        if "cell" not in o or "scale" not in o:
            raise ValueError("cell and pixel size are needed")
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "aspirin_indexing", os.path.abspath(raw), "-o", os.path.abspath(out), "--cell", *map(repr, o["cell"]), "--scale", repr(o["scale"]),
               "--kv", repr(o.get("kv", 200.0)), "--precession", repr(o.get("precession", 1.0)), "--snr", repr(o.get("snr", 5.5)), "--mode", "geometry" if d.get("geometry") else "both"]
        if d.get("copy"):
            cmd.append("--folders")
        env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), PYTHONIOENCODING="utf-8")
        env.pop("PYTHONSAFEPATH", None)
        kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else dict(start_new_session=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, encoding="utf-8", errors="replace", **kw)
        self.run = dict(proc=p, out=os.path.abspath(out), lines=[], t0=time.time(), end=None, stopped=False)
        threading.Thread(target=self.follow, args=(self.run,), daemon=True).start()

    def follow(self, run):
        for line in run["proc"].stdout:
            run["lines"].append(line.rstrip()[:400])
            self.touch()
        run["proc"].wait()
        run["end"] = time.time()
        c = os.path.join(run["out"], "calibration.npz")
        if run["proc"].returncode == 0 and os.path.exists(c):
            self.add_cal(c)
        self.touch()

    def add_cal(self, path):
        path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
        if os.path.isdir(path):
            path = next((p for p in (os.path.join(path, "calibration.npz"), os.path.join(path, "indexing", "calibration.npz")) if os.path.exists(p)), path)
        Calibration.load(path)
        if path not in self.cals:
            self.cals.append(path)
            self.touch()
        return path

    def cal_list(self):
        if getattr(self, "_cl", (None,))[0] != tuple(self.cals):
            out = []
            for c in self.cals:
                try:
                    k = Calibration.load(c)
                    out.append(dict(path=c, name=k.name or os.path.basename(c), note=k.note, cell=k.cell, scale=k.scale, kv=k.kv, precession=k.precession, snr=k.snr, shape=k.det.shape,
                                    n_ref=0 if k.ref is None else len(k.ref["h"])))
                except Exception:
                    pass
            self._cl = (tuple(self.cals), out)
        return self._cl[1]

    def stop_run(self):
        r = self.run
        if r and r["proc"].poll() is None:
            r["stopped"] = True
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(r["proc"].pid), "/T", "/F"], capture_output=True)
            else:
                os.killpg(r["proc"].pid, signal.SIGTERM)

    def run_state(self):
        r = self.run
        if not r:
            return None
        code = r["proc"].poll()
        d = dict(going=code is None, ok=code == 0, stopped=r["stopped"], seconds=round((r["end"] or time.time()) - r["t0"]), out=r["out"], log=[s for s in r["lines"] if s and not re.match(r'^[ \]{}]', s)][-40:])
        ix = r["out"]
        if code == 0 and os.path.exists(os.path.join(ix, "summary.json")):
            with open(os.path.join(ix, "summary.json")) as f:
                s = json.load(f)
            d["summary"] = {k: s.get(k) for k in ("frames", "frame_classes", "frames_indexed", "rescued", "used", "status", "unique_reflections", "cc_half", "checks", "ready", "mode")}
            d["pictures"] = [os.path.relpath(p, r["out"]).replace(os.sep, "/") for p in
                             [os.path.join(ix, "report.png"), os.path.join(ix, "gallery.png")] + sorted(glob.glob(os.path.join(glob.escape(ix), "report_*.png"))) + sorted(glob.glob(os.path.join(glob.escape(ix), "gallery_*.png"))) if os.path.exists(p)]
        return d

    def close(self):
        self.stop_run()
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(self.tmp, ignore_errors=True)


def pick(kind):
    """The system's own file dialog, in a process of its own because tkinter needs the main thread."""
    code = ("import tkinter as t,tkinter.filedialog as f,sys,json\nr=t.Tk();r.withdraw();r.attributes('-topmost',True)\n"
            "a=f.askdirectory() if sys.argv[1]=='folder' else list(f.askopenfilenames(filetypes=[('Images','*.tif *.tiff *.npy *.mrc *.blo *.mib *.h5 *.hspy *.dm3 *.dm4 *.png *.jpg'),('All','*.*')]) if sys.argv[1]=='files' else list(f.askopenfilenames(filetypes=[('Calibration','*.npz')]) if sys.argv[1]=='cal' else f.askopenfilenames(filetypes=[('Structure','*.cif')])))\n"
            "print(json.dumps(a))")
    p = subprocess.run([sys.executable, "-c", code, kind], capture_output=True, text=True, timeout=600)
    if p.returncode:
        raise ValueError("no file dialog on this system: drag files into the window or type the path")
    return json.loads(p.stdout.strip() or "[]")


def handler(app, token, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep the connection: opening a new one for every request is slow on Windows

        def log_message(self, *a):
            pass

        def send(self, data, kind="application/json", code=200, name=None):
            if not isinstance(data, (bytes, bytearray)):
                data = (json.dumps(data) if kind == "application/json" else data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text") else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code != 200:  # the rest of the request may be unread
                self.send_header("Connection", "close")
                self.close_connection = True
            if name:
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, q):
            # other web pages must not be able to drive this server: right host name and the secret of this session
            t = self.headers.get("X-Token") or q.get("t", [""])[0]
            return self.headers.get("Host") in hosts and secrets.compare_digest(t.encode(), token.encode())

        def do_GET(self):
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            if not self.allowed(q):
                return self.send("Open the address printed in the terminal.", "text/plain", 403)
            try:
                if u.path == "/":
                    with open(PAGE, encoding="utf-8") as f:
                        return self.send(f.read(), "text/html")
                if u.path == "/api/state":
                    v = int(q.get("v", ["0"])[0])
                    if v:
                        app.wait(v)
                    now = app.v
                    return self.send(dict(v=now, version=__version__, items=app.brief(v), ids=list(app.items), cals=app.cal_list(), run=app.run_state(), cwd=os.getcwd()))
                if u.path == "/api/result":
                    it = app.items[int(q["id"][0])]
                    return self.send(dict(id=it["id"], name=it["name"], state=it["state"], result=it["result"]))
                if u.path == "/api/image":
                    return self.send(app.picture(int(q["id"][0])), "image/png")
                if u.path == "/api/table":
                    ids = [int(v) for v in q["ids"][0].split(",") if v]
                    return self.send(app.table(ids, q["what"][0]), "text/csv", name=q["what"][0] + ".csv")
                if u.path == "/api/picture":
                    name = q["name"][0]
                    if app.run and name in (app.run_state().get("pictures") or []):
                        with open(os.path.join(app.run["out"], *name.split("/")), "rb") as f:
                            return self.send(f.read(), "image/png")
                self.send(dict(error="not found"), code=404)
            except (KeyError, ValueError, IndexError) as e:
                self.send(dict(error=str(e)), code=400)
            except Exception as e:
                self.send(dict(error=f"{type(e).__name__}: {e}"), code=500)

        def do_POST(self):
            u = urlsplit(self.path)
            q = parse_qs(u.query)
            if not self.allowed(q):
                return self.send(dict(error="not allowed"), code=403)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if u.path == "/api/upload":
                    if n > 2**31:
                        raise ValueError("file too large: give its path instead")
                    name = re.sub(r'[^\w.\- ()]', "_", os.path.basename(q["name"][0].replace("\\", "/")))[-120:]
                    d = tempfile.mkdtemp(dir=app.tmp)
                    with open(os.path.join(d, name), "wb") as f:
                        while n > 0:
                            b = self.rfile.read(min(n, 1 << 20))
                            if not b:
                                break
                            f.write(b)
                            n -= len(b)
                    return self.send(dict(ids=app.add(os.path.join(d, name))))
                d = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/add":
                    ids = []
                    for p in d["paths"]:
                        ids += app.add(p)
                    return self.send(dict(ids=ids))
                if u.path == "/api/pick":
                    return self.send(dict(paths=pick(d["kind"])))
                if u.path == "/api/index":
                    app.index([int(i) for i in d["ids"]], d["cal"], check_settings(d.get("settings") or {}), 4 if d.get("decoys") else 0)
                    return self.send(dict(ok=True))
                if u.path == "/api/remove":
                    with app.lock:
                        for i in d["ids"]:
                            it = app.items.pop(int(i), None)
                            app.pngs.pop(int(i), None)
                            if it and it.get("future"):
                                it["future"].cancel()
                    app.touch()
                    return self.send(dict(ok=True))
                if u.path == "/api/cal":
                    return self.send(dict(path=app.add_cal(d["path"])))
                if u.path == "/api/check":
                    from .cif import compare
                    p = os.path.expanduser(str(d["cif"]).strip().strip('"'))
                    if not app.run or not os.path.exists(os.path.join(app.run["out"], "merged.npz")):
                        raise ValueError("no finished data set")
                    if not os.path.isfile(p):
                        raise ValueError(f"CIF not found: {p}")
                    return self.send(compare(app.run["out"], p))
                if u.path == "/api/run":
                    app.start_run(d)
                    return self.send(dict(ok=True))
                if u.path == "/api/stop":
                    app.stop_run()
                    return self.send(dict(ok=True))
                self.send(dict(error="not found"), code=404)
            except (KeyError, ValueError, IndexError, OSError) as e:
                self.send(dict(error=str(e)), code=400)
            except Exception as e:
                self.send(dict(error=f"{type(e).__name__}: {e}"), code=500)
    return H


def main():
    p = argparse.ArgumentParser("aspirin_indexing.gui", description="Window for indexing diffraction frames.")
    p.add_argument("files", nargs="*", help="images, stacks or folders to open")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--jobs", type=int)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--token", help=argparse.SUPPRESS)
    a = p.parse_args()
    app = App(a.jobs)
    for f in a.files:
        app.add(f)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), BaseHTTPRequestHandler)
    server.daemon_threads = True
    port, token = server.server_address[1], a.token or secrets.token_urlsafe(18)
    server.RequestHandlerClass = handler(app, token, port)
    url = f"http://127.0.0.1:{port}/?t={token}"
    print(f"Aspirin crystal indexing {__version__}: {url}\nKeep this window open. Press Ctrl+C here to quit.", flush=True)
    if not a.no_browser:
        threading.Timer(.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
