"""`nadir gui`: the desktop app. A local HTTP server (stdlib) serves one HTML page and a JSON API
that calls the same functions as the CLI and the MCP server; every API answer carries the
equivalent CLI command, which the page shows next to each action. The page opens in a native
window (pywebview: WKWebView on macOS, WebView2 on Windows, GTK/Qt on Linux) or, without it, in the
default browser. Built for computer use too (docs/AGENT_INTERFACE.md §4): labeled controls,
keyboard shortcuts, fixed layout, progress as text."""

import json
import logging
import secrets
import shlex
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from . import api, features, gcp, pipeline, report
from .project import NadirError, read_json

log = logging.getLogger("nadir")
PAGE = Path(__file__).with_name("gui.html")
PRODUCTS = ["ortho.tif", "dsm.tif", "dtm.tif", "ndvi.tif", "ndre.tif", "slope.tif", "ponding.tif", "dense.ply"]


def _q(path) -> str:
    """Quote a path for the shown command, the way this OS's shell reads it."""
    if sys.platform == "win32":
        return subprocess.list2cmdline([str(path)])
    return shlex.quote(str(path))


def cli(*args) -> str:
    return "nadir " + " ".join(_q(a) if not str(a).startswith("-") else str(a) for a in args)


def _stage_text(job: dict) -> str:
    """'Stage 4/11 — sfm — 62% — about 2 min left' (state in words, not only colors)."""
    stages = list(job.get("stages", {}))
    pct = round(100 * job.get("progress", 0))
    if job["state"] == "done":
        return f"Done — {len(stages)}/{len(stages)} stages — 100% — {job['elapsed_s']:.0f} s"
    if job["state"] in ("failed", "cancelled"):
        err = job.get("error") or {}
        return f"{job['state'].capitalize()} at {job.get('stage') or '?'}: {err.get('message', '')} {err.get('fix') or ''}".strip()
    k = stages.index(job["stage"]) + 1 if job.get("stage") in stages else 0
    eta = f" — about {max(1, round(job['eta_s'] / 60))} min left" if job.get("eta_s") else ""
    return f"Stage {k}/{len(stages)} — {job.get('stage') or 'starting'} — {pct}%{eta}"


def _in_words(rep: dict) -> dict:
    """The same answer with each check also in plain words (label, shown, needs) for the page."""
    return {**rep, "checks": [{**c, **report.describe(c)} for c in rep["checks"]]}


def write_gcp_file(path: Path, crs: str, points: list[dict]) -> int:
    """ODM gcp_list.txt from marks [{name, xyz, check, obs: [[image, px, py], ...]}]; returns lines."""
    gcp.parse_crs(crs)  # fail early on a bad CRS
    lines = [crs]
    for p in points:
        name = p["name"].strip() or "gcp"
        if p.get("check") and not name.lower().startswith(("chk", "check")):
            name = "chk_" + name
        x, y, z = map(float, p["xyz"])
        for image, px, py in p.get("obs", []):
            lines.append(f"{x:.4f} {y:.4f} {z:.4f} {float(px):.2f} {float(py):.2f} {image} {name}")
    Path(path).write_text("\n".join(lines) + "\n")
    return len(lines) - 1


class App:
    """State shared by requests: the files the page may load, the last decoded photo."""

    def __init__(self):
        self.roots: set[Path] = set()
        self.token = secrets.token_urlsafe(16)
        self.window = None  # pywebview window, for native folder dialogs
        self._photo = (None, None)
        self.lock = threading.Lock()

    def allow(self, *paths) -> None:
        for p in paths:
            if p:
                self.roots.add(Path(p).resolve())

    def allowed(self, path: Path) -> bool:
        path = path.resolve()
        return any(path == r or r in path.parents for r in self.roots)

    def photo(self, path: str) -> np.ndarray:
        with self.lock:
            if self._photo[0] != path:
                self._photo = (path, features.decode(path))
            return self._photo[1]

    # ------------------------------------------------------------------ actions (one per button)

    def pick_folder(self, a):
        if self.window is None:
            return {"path": None, "note": "type the folder path in the box (no native dialog in a browser)"}
        import webview
        res = self.window.create_file_dialog(webview.FOLDER_DIALOG)
        return {"path": res[0] if res else None}

    def inspect(self, a):
        self.allow(a["photos"])
        return _in_words(api.inspect_photos(a["photos"])), cli("inspect", a["photos"])

    def estimate(self, a):
        return pipeline.estimate(a["photos"]), cli("estimate", a["photos"])

    def run(self, a):
        self.allow(a["photos"], a["out"])
        config = json.loads(a["config"]) if a.get("config", "").strip() else None
        command = cli("run", a["photos"], "-o", a["out"])
        if config:  # the CLI takes options as a JSON file: shown next to the command
            command += f" --config config.json   # config.json: {json.dumps(config)}"
        return pipeline.start_background(a["photos"], a["out"], config=config), command

    def status(self, a):
        self.allow(a["out"])
        job = pipeline.status(a["out"])
        return {**job, "text": _stage_text(job)}, cli("status", a["out"])

    def report(self, a):
        self.allow(a["out"])
        rep = _in_words(api.quality_report(a["out"]))
        html = Path(a["out"]) / "report.html"
        return {**rep, "report_html": str(html) if html.exists() else None}, cli("report", a["out"])

    def open_report(self, a):
        html = Path(a["out"]) / "report.html"
        if not html.exists():
            raise NadirError("no_report", f"{html} does not exist yet", "run the flight first")
        webbrowser.open(html.resolve().as_uri())
        return {"opened": str(html)}, f"open {_q(html)}"

    def products(self, a):
        self.allow(a["out"])
        out = Path(a["out"])
        return {"products": [p for p in PRODUCTS if (out / p).exists()]}, cli("report", a["out"])

    def preview(self, a):
        self.allow(a["out"])
        path = Path(a["out"]) / a["product"]
        res = api.preview(path)
        self.allow(res["png"])
        return {**res, "url": f"/file?path={res['png']}"}, cli("preview", path)

    def photos(self, a):
        self.allow(a["out"])
        data = read_json(Path(a["out"]) / "images.json")
        self.allow(*{str(Path(im["path"]).parent) for im in data["images"]})
        return {"photos": [{"name": im["name"], "path": im["path"], "width": im["width"], "height": im["height"]}
                           for im in data["images"]]}, cli("inspect", Path(data["images"][0]["path"]).parent)

    def gcp_locate(self, a):
        res = gcp.locate_in_photos(a["out"], a["xyz"], a["crs"])
        return res, cli("gcp-locate", a["out"], *[f"{v:.12g}" for v in map(float, a["xyz"])], "--crs", a["crs"])

    def gcp_load(self, a):
        path = Path(a["out"]) / "gcp_marks.txt"
        if not path.exists():
            return {"crs": None, "points": []}, f"cat {_q(path)}"
        crs, pts = gcp.parse(path)
        lines = path.read_text().splitlines()
        return {"crs": lines[0].strip(), "points": [{"name": p["name"].removeprefix("chk_") if p["check"] else p["name"],
                                                    "xyz": p["xyz"], "check": p["check"],
                                                    "obs": [list(o) for o in p["obs"]]} for p in pts]}, f"cat {_q(path)}"

    def gcp_save(self, a):
        path = Path(a["out"]) / "gcp_marks.txt"
        n = write_gcp_file(path, a["crs"], a["points"])
        return {"file": str(path), "observations": n}, cli("add-gcp", a["out"], path, "--dry-run")

    def gcp_apply(self, a):
        path = Path(a["out"]) / "gcp_marks.txt"
        write_gcp_file(path, a["crs"], a["points"])
        job = pipeline.start_background(None, a["out"], gcp_file=path)
        return {**job, "file": str(path)}, cli("run", "-o", a["out"], "--gcp", path)

    ACTIONS = ("pick_folder", "inspect", "estimate", "run", "status", "report", "open_report", "products", "preview",
               "photos", "gcp_locate", "gcp_load", "gcp_save", "gcp_apply")

    def call(self, action: str, args: dict) -> dict:
        if action not in self.ACTIONS:
            return {"ok": False, "error": {"error": "unknown_action", "message": action, "fix": None}}
        try:
            res = getattr(self, action)(args)
            result, command = res if isinstance(res, tuple) else (res, None)
            return {"ok": True, "result": result, "cli": command}
        except NadirError as e:
            return {"ok": False, "error": e.to_json()}
        except KeyError as e:
            return {"ok": False, "error": {"error": "missing_field", "message": f"missing {e}", "fix": "fill in the form"}}
        except Exception as e:  # noqa: BLE001 — the page shows every failure as text
            log.exception("gui action %s failed", action)
            return {"ok": False, "error": {"error": "failed", "message": f"{type(e).__name__}: {e}", "fix": None}}

    def crop(self, q: dict) -> bytes:
        """PNG of a photo region (x0, y0, w, h in full-resolution pixels) scaled to `size` px wide."""
        img = self.photo(q["path"])
        x0, y0, w, h = (int(float(q[k])) for k in ("x0", "y0", "w", "h"))
        size = int(q.get("size", 640))
        H, W = img.shape[:2]
        x0, y0 = max(0, min(x0, W - 1)), max(0, min(y0, H - 1))
        part = img[y0:min(H, y0 + h), x0:min(W, x0 + w)]
        s = size / max(part.shape[1], 1)
        part = cv2.resize(part, (size, max(1, round(part.shape[0] * s))),
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
        return cv2.imencode(".png", part)[1].tobytes()


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet: the page shows what happens
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except ConnectionError:  # the page moved on (another map, window closed) before the answer
                pass

        def _authorized(self, q) -> bool:
            return q.get("t", [""])[0] == app.token

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                if not self._authorized(q):
                    return self._send(403, b"forbidden", "text/plain")
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if not self._authorized(q):
                return self._send(403, b"forbidden", "text/plain")
            flat = {k: v[0] for k, v in q.items()}
            if u.path == "/file":
                path = Path(flat.get("path", ""))
                if not (path.is_file() and app.allowed(path)):
                    return self._send(404, b"not found", "text/plain")
                ctype = {".png": "image/png", ".html": "text/html; charset=utf-8", ".jpg": "image/jpeg"}.get(
                    path.suffix.lower(), "application/octet-stream")
                return self._send(200, path.read_bytes(), ctype)
            if u.path == "/crop":
                if not app.allowed(Path(flat.get("path", ""))):
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, app.crop(flat), "image/png")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            if not self._authorized(parse_qs(u.query)) or not u.path.startswith("/api/"):
                return self._send(403, b"forbidden", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                args = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                args = {}
            out = app.call(u.path.removeprefix("/api/"), args)
            self._send(200, json.dumps(out, default=str).encode(), "application/json")

    return Handler


class _LocalServer(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind resolves the host name (socket.getfqdn), a reverse lookup that can go
        # out over mDNS: macOS then asks the user for local-network access. Loopback needs none of it.
        import socketserver
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


def serve(port: int = 0) -> tuple[ThreadingHTTPServer, App, str]:
    app = App()
    server = _LocalServer(("127.0.0.1", port), make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, app, f"http://127.0.0.1:{server.server_address[1]}/?t={app.token}"


def main(browser: bool = False, port: int = 0) -> None:
    """Open the app window (or the browser) and block until it is closed."""
    server, app, url = serve(port)
    log.info("gui: %s", url)
    try:
        if not browser:
            try:
                import webview
            except ImportError:
                browser = True
        if browser:
            print(url, flush=True)
            webbrowser.open(url)
            threading.Event().wait()  # until Ctrl+C
        else:
            app.window = webview.create_window("Nadir", url, width=1360, height=880, min_size=(1100, 720))
            webview.start()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()

