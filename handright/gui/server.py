# coding: utf-8
"""The local web interface behind ``handright gui``.

A stdlib :class:`http.server.ThreadingHTTPServer` bound to the loopback
interface serves one self-contained page (``index.html``: no CDN, no web
fonts, works offline) and a small JSON API::

    GET  /                   the app
    GET  /api/options        handright.api.options() plus a "gui" block
    POST /api/render         {"text": ..., **api.write kwargs} -> previews
    GET  /api/page/<id>.png  a full-resolution page (.jpg too; ?download=1
                             saves it)
    POST /api/pdf            {"render": id} or {"pages": [ids]} -> PDF
    POST /api/zip            same body (+ "format": auto|png|jpg) -> ZIP of
                             the page images and handright.json
    GET  /api/status         progress of the running render
    POST /api/cancel         stop the running render after the next page

One render runs at a time (409 while busy). Pages of the latest renders
stay in a small in-memory LRU; every error is ``{"ok": false, "error",
"hint"}`` JSON with a meaningful HTTP status.
"""
import argparse
import base64
import collections
import copy
import http.server
import io
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import socketserver
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
import zipfile
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

import PIL.Image

__all__ = ("main", "serve", "make_server", "GuiServer", "PageStore",
           "MAX_TEXT", "MAX_DPI", "MAX_PAGES", "MAX_PAGE_PIXELS",
           "MAX_RENDER_PIXELS")

#: Longest text one render accepts (characters).
MAX_TEXT = 20000
#: Largest request body (bytes).
MAX_BODY = 2 * 1024 * 1024
#: Highest resolution the GUI renders at (the API allows up to 1200).
MAX_DPI = 600
#: Largest page (pixels), before and after the capture effect: Legal at
#: 600 dpi fits.
MAX_PAGE_PIXELS = 48_000_000
#: Most pages one render may produce.
MAX_PAGES = 80
#: Pixels of all pages of one render (about 1.2 GB as RGB): 46 A4 pages at
#: 300 dpi, 11 at 600 dpi.
MAX_RENDER_PIXELS = 400_000_000
#: Worker processes per render. api.write only stops at a page boundary
#: (Stop, the page limits) when pages render serially: a process pool
#: finishes every queued page first.
MAX_JOBS = 1
MAX_FONT_SIZE = 1000
#: Pixels of full-resolution pages kept across renders (the latest render
#: is always kept whole).
CACHE_PIXELS = 100_000_000
CACHE_RENDERS = 4
#: Encoded full-size page files (PNG/JPEG) kept for re-downloads: at most
#: this many, and this many bytes.
ENCODED_CACHE = 8
ENCODED_BYTES = 64 * 1024 * 1024
#: Output resolution of the fax device (fine mode, horizontal).
_FAX_DPI = 204.0

_LOOPBACK_NAMES = ("localhost", "localhost.")
_RID_RE = re.compile(r"^[0-9a-f]{12}$")
_PID_RE = re.compile(r"^([0-9a-f]{12})-([1-9][0-9]{0,3})$")
_PAGE_PATH_RE = re.compile(r"^/api/page/([0-9a-f]{12}-[1-9][0-9]{0,3})"
                           r"\.(png|jpg)$")
_PREVIEW_FORMATS = {"jpeg": ("JPEG", "image/jpeg"),
                    "jpg": ("JPEG", "image/jpeg"),
                    "png": ("PNG", "image/png"),
                    "webp": ("WEBP", "image/webp")}


# -- errors -------------------------------------------------------------------
class HttpError(Exception):
    """An error answered as ``{"ok": false, ...}`` JSON."""

    def __init__(self, status: int, message: str,
                 hint: Optional[str] = None, headers: Optional[
                     Dict[str, str]] = None, **extra: Any) -> None:
        super().__init__(message)
        self.status = status
        self.hint = hint
        self.headers = headers or {}
        self.extra = extra

    def payload(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"ok": False, "error": str(self)}
        if self.hint:
            data["hint"] = self.hint
        data.update(self.extra)
        return data


class _Abort(BaseException):
    """Stops api.write() from its progress callback.

    A BaseException, so the progress wrapper (which swallows Exception)
    lets it through.
    """

    def __init__(self, status: int, message: str, hint: str,
                 **extra: Any) -> None:
        super().__init__(message)
        self.status = status
        self.hint = hint
        self.extra = extra


# -- helpers ------------------------------------------------------------------
def _is_loopback(host: Optional[str]) -> bool:
    if not host:
        return False
    host = host.strip().strip("[]").lower()
    if host in _LOOPBACK_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return bool(ip.is_loopback or (mapped is not None and mapped.is_loopback))


def _index_html() -> bytes:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "index.html")
    with open(path, "rb") as f:
        return f.read()


def _number(value) -> bool:
    """A finite JSON number (not a bool, NaN or infinity)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("number out of range: {}".format(text))
    return value


def _no_constant(name: str):
    raise ValueError("{} is not a JSON number".format(name))


def _mp(pixels: float) -> str:
    return "{:g}".format(round(pixels / 1e6, 1))


def _size_mm(size) -> Tuple[float, float]:
    """(width, height) mm of a size spec, read exactly as api.write reads
    it (so no spelling of a size slips past the pixel cap)."""
    from handright import api, paper
    try:
        value = api._parse_size(size)
    except api.OptionError as e:
        raise HttpError(400, str(e), api.hint_for(e),
                        type="OptionError") from None
    except (TypeError, ValueError):
        raise HttpError(400, "size must be a paper name or [width_mm, "
                        "height_mm], got {!r}".format(size)[:200],
                        "A4, A5, B5, Letter... or e.g. [148, 210]") from None
    if isinstance(value, str):
        value = paper.SIZES[value]
    w, h = float(value[0]), float(value[1])
    if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
        raise HttpError(400, "size must be positive millimetres, got "
                        "{!r}".format(size)[:200])
    return w, h


def _page_pixels(kwargs: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """Page size in pixels the renderer draws, None when api.write will
    refuse the background before rendering."""
    background = kwargs.get("background")
    if isinstance(background, str):
        path = os.path.expanduser(background)
        try:
            with PIL.Image.open(path) as im:  # reads the header only
                return im.size
        except PIL.Image.DecompressionBombError:
            return (1 << 16, 1 << 16)  # far too large
        except (OSError, ValueError):
            return None  # api.write reports it
    dpi = kwargs.get("dpi", 300)
    w_mm, h_mm = _size_mm(kwargs.get("size", "A4"))
    return (int(round(w_mm * dpi / 25.4)), int(round(h_mm * dpi / 25.4)))


_EFFECT_NAMES: List[str] = []


def _effect_params(kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Resolved parameters of the capture effect, None for no effect (or
    one api.write refuses before rendering)."""
    from handright import api
    effect = kwargs.get("effect", api.EFFECT_AUTO)
    options = kwargs.get("effect_options")
    if options is not None and not isinstance(options, dict):
        raise HttpError(400, "effect_options must be an object")
    if effect is None or effect is False:
        return None
    if not isinstance(effect, str):
        raise HttpError(400, "effect must be a preset name",
                        "GET /api/options lists the effects")
    name = effect.strip().lower()
    if name == api.EFFECT_AUTO:
        if kwargs.get("background") is not None:
            return None
        name = api.AUTO_EFFECT
    if name in ("", "none", "off", "false", "no"):
        return None
    try:
        from handright import effects
    except Exception:
        return None  # api.write reports it (or skips "auto")
    if not _EFFECT_NAMES:
        _EFFECT_NAMES.extend(effects.presets())
    if name not in _EFFECT_NAMES:
        return None  # api.write: unknown effect, with "did you mean"
    try:
        params = effects.Effect(name, **(options or {})).params
    except (TypeError, ValueError) as e:
        raise HttpError(400, "invalid effect settings: {}".format(e),
                        "GET /api/options lists the effects; see "
                        "'handright effects --json' for every option",
                        type="OptionError") from None
    out_dpi, page_dpi = params.get("dpi"), params.get("page_dpi")
    if out_dpi is not None and not 50 <= out_dpi <= MAX_DPI:
        raise HttpError(413 if out_dpi > MAX_DPI else 400,
                        "effect dpi {:g} is out of range for the GUI "
                        "(50..{})".format(out_dpi, MAX_DPI),
                        "leave it unset to keep the page's dpi")
    if page_dpi is not None and not 50 <= page_dpi <= 2400:
        raise HttpError(400, "effect page_dpi must be within 50..2400",
                        "leave it unset: the page's own dpi is used")
    return params


def _capture_pixels(params: Optional[Dict[str, Any]],
                    page: Tuple[int, int], dpi: float) -> int:
    """Pixels of one page after the capture: scanners resample to their
    dpi, a phone photo frames the sheet (1.15x its long side, 3:4)."""
    w, h = page
    if params is None:
        return w * h
    device = params.get("device")
    page_dpi = params.get("page_dpi") or dpi
    out_dpi = None
    if device in ("flatbed", "adf", "copier"):
        out_dpi = params.get("dpi")
    elif device == "fax":
        out_dpi = _FAX_DPI
    if out_dpi:
        f = float(out_dpi) / float(page_dpi)
        return max(int(round(w * f)), 1) * max(int(round(h * f)), 1)
    if device in ("phone", "scan-app"):
        frame = params.get("frame")
        if frame:
            return max(int(frame[0]) * int(frame[1]), w * h)
        side = 1.15 * max(w, h)
        return max(int(side * side * 0.75), w * h)
    return w * h


def _flatten(image: PIL.Image.Image, fmt: str) -> PIL.Image.Image:
    if fmt == "PNG":
        if image.mode in ("1", "L", "LA", "P", "RGB", "RGBA", "I;16"):
            return image
        return image.convert("RGBA" if "A" in image.getbands() else "RGB")
    if image.mode in ("RGB", "L"):
        return image
    if "A" in image.getbands() or image.mode == "P":
        rgba = image.convert("RGBA")
        white = PIL.Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return PIL.Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("L" if image.mode in ("1", "I", "I;16", "F")
                         else "RGB")


def _page_dpi(page: PIL.Image.Image, meta: Dict[str, Any]
              ) -> Optional[float]:
    """The page's own dpi (set by the renderer or the capture), else the
    render's."""
    try:
        dpi = float(page.info["dpi"][0])
        if dpi > 0:
            return dpi
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    return meta.get("dpi")


def _encode(image: PIL.Image.Image, fmt: str, dpi: Optional[float]
            ) -> bytes:
    """``image`` as PNG or JPEG (``fmt`` "png" / "jpg") bytes."""
    pil_fmt = "PNG" if fmt == "png" else "JPEG"
    params: Dict[str, Any] = ({"compress_level": 6} if pil_fmt == "PNG"
                              else {"quality": 95})
    if dpi:
        params["dpi"] = (float(dpi), float(dpi))
    buf = io.BytesIO()
    _flatten(image, pil_fmt).save(buf, pil_fmt, **params)
    return buf.getvalue()


def _preview(image: PIL.Image.Image, side: int, fmt: str
             ) -> Tuple[str, int, int]:
    """(data URL, width, height) of ``image`` shrunk to ``side``."""
    pil_fmt, mime = _PREVIEW_FORMATS[fmt]
    small = image
    if max(image.size) > side:
        small = image.copy()
        small.thumbnail((side, side), PIL.Image.Resampling.LANCZOS)
    small = _flatten(small, pil_fmt)
    buf = io.BytesIO()
    params = {"quality": 86} if pil_fmt in ("JPEG", "WEBP") else {}
    small.save(buf, pil_fmt, **params)
    url = "data:{};base64,{}".format(
        mime, base64.b64encode(buf.getvalue()).decode("ascii"))
    return url, small.width, small.height


def _safe_name(seed, rid: str) -> str:
    text = str(seed)
    if re.match(r"^[A-Za-z0-9_-]{1,40}$", text):
        return "handwriting-{}".format(text)
    return "handwriting-{}".format(rid)


# -- page store ---------------------------------------------------------------
class PageStore(object):
    """Full-resolution pages of recent renders (LRU, thread-safe).

    Whole renders are evicted, oldest first, while more than
    ``max_renders`` are held or they hold more than ``max_pixels``; the
    newest render is always kept.
    """

    def __init__(self, max_pixels: int = CACHE_PIXELS,
                 max_renders: int = CACHE_RENDERS,
                 encoded_cache: int = ENCODED_CACHE,
                 encoded_bytes: int = ENCODED_BYTES) -> None:
        self.max_pixels = max_pixels
        self.max_renders = max_renders
        self.encoded_cache = encoded_cache
        self.encoded_bytes = encoded_bytes
        self._lock = threading.Lock()
        self._renders: "collections.OrderedDict[str, Dict[str, Any]]" = \
            collections.OrderedDict()
        self._encoded: "collections.OrderedDict[str, bytes]" = \
            collections.OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._renders)

    def add(self, pages: List[PIL.Image.Image],
            meta: Dict[str, Any]) -> str:
        """Store ``pages``; returns the new render id."""
        pixels = sum(p.width * p.height for p in pages)
        with self._lock:
            rid = secrets.token_hex(6)
            while rid in self._renders:  # pragma: no cover - 48 bits
                rid = secrets.token_hex(6)
            self._renders[rid] = {"id": rid, "pages": list(pages),
                                  "meta": dict(meta), "pixels": pixels}
            total = sum(r["pixels"] for r in self._renders.values())
            while len(self._renders) > 1 and (
                    len(self._renders) > self.max_renders
                    or total > self.max_pixels):
                old_id, old = self._renders.popitem(last=False)
                total -= old["pixels"]
                for key in [k for k in self._encoded
                            if k.startswith(old_id + "-")]:
                    del self._encoded[key]
        return rid

    def render(self, rid: str) -> Optional[Dict[str, Any]]:
        if not isinstance(rid, str) or not _RID_RE.match(rid):
            return None
        with self._lock:
            entry = self._renders.get(rid)
            if entry is not None:
                self._renders.move_to_end(rid)
            return entry

    def page(self, pid: str
             ) -> Optional[Tuple[Dict[str, Any], int]]:
        """(render entry, 0-based index) for a page id ``<rid>-<n>``."""
        m = _PID_RE.match(pid) if isinstance(pid, str) else None
        if not m:
            return None
        entry = self.render(m.group(1))
        index = int(m.group(2)) - 1
        if entry is None or index >= len(entry["pages"]):
            return None
        return entry, index

    def encoded(self, key: str, encode: Callable[[], bytes]) -> bytes:
        """Encoded page bytes cached under ``key`` (``<page id>.<ext>``)."""
        with self._lock:
            data = self._encoded.get(key)
            if data is not None:
                self._encoded.move_to_end(key)
                return data
        data = encode()
        with self._lock:
            self._encoded[key] = data
            size = sum(len(v) for v in self._encoded.values())
            while len(self._encoded) > 1 and (
                    len(self._encoded) > self.encoded_cache
                    or size > self.encoded_bytes):
                size -= len(self._encoded.popitem(last=False)[1])
        return data


# -- the server ---------------------------------------------------------------
class GuiServer(http.server.ThreadingHTTPServer):
    """The GUI's HTTP server; holds the page store and render state."""

    daemon_threads = True

    def __init__(self, address, handler=None) -> None:
        self.render_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.store = PageStore()
        self.max_text = MAX_TEXT
        self.max_pages = MAX_PAGES
        self.max_page_pixels = MAX_PAGE_PIXELS
        self.max_render_pixels = MAX_RENDER_PIXELS
        self.max_jobs = MAX_JOBS
        self.verbose = False
        self._status_lock = threading.Lock()
        self._status: Dict[str, Any] = {
            "busy": False, "stage": "idle", "done": 0, "total": 0,
            "started": None, "render": None, "error": None}
        super().__init__(address, handler or Handler)

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, socket.timeout)):
            return  # the browser went away; nothing to report
        super().handle_error(request, client_address)

    def server_bind(self) -> None:
        # HTTPServer.server_bind() calls socket.getfqdn(), which can stall
        # for seconds on a Mac; a loopback server needs no name.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        host = self.server_address[0]
        if ":" in host:
            host = "[{}]".format(host)
        return "http://{}:{}/".format(host, self.port)

    def set_status(self, **values: Any) -> None:
        with self._status_lock:
            self._status.update(values)

    def status(self) -> Dict[str, Any]:
        with self._status_lock:
            data = dict(self._status)
        started = data.pop("started")
        data["elapsed_s"] = (round(time.time() - started, 2)
                             if data["busy"] and started else None)
        return data


class _GuiServer6(GuiServer):
    address_family = socket.AF_INET6


def make_server(host: str = "127.0.0.1", port: int = 0) -> GuiServer:
    """A :class:`GuiServer` listening on ``host:port`` (0: a free port).

    Only loopback addresses (127.0.0.1, ::1, localhost) are allowed: the
    GUI reads and writes local files and has no authentication.
    """
    if not _is_loopback(host):
        raise ValueError("the GUI only listens on the loopback interface "
                         "(127.0.0.1, ::1 or localhost), not {!r}".format(
                             host))
    host = host.strip().strip("[]")
    if host.lower() in _LOOPBACK_NAMES:
        host = "127.0.0.1"
    port = int(port)
    if not 0 <= port <= 65535:
        raise ValueError("port must be within 0..65535")
    cls = _GuiServer6 if ":" in host else GuiServer
    return cls((host, port))


# -- request handling ---------------------------------------------------------
_GET = ("/", "/index.html", "/api/options", "/api/status")
_POST = ("/api/render", "/api/pdf", "/api/zip", "/api/cancel")
_CSP = ("default-src 'none'; script-src 'unsafe-inline'; "
        "style-src 'unsafe-inline'; img-src 'self' data: blob:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'")


class Handler(http.server.BaseHTTPRequestHandler):
    """Routes requests to the GUI endpoints."""

    server: GuiServer
    protocol_version = "HTTP/1.1"
    timeout = 120  # idle keep-alive connections end after this
    server_version = "HandrightGUI"
    sys_version = ""

    # -- plumbing ---------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            sys.stderr.write("[gui] {} {}\n".format(
                self.address_string(), format % args))

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        try:
            self._check_access(method)
            split = urlsplit(self.path)
            path = split.path
            query = parse_qs(split.query)
            if method in ("GET", "HEAD"):
                if path in ("/", "/index.html"):
                    return self._index()
                if path == "/api/options":
                    return self._options(query)
                if path == "/api/status":
                    return self._send_json(200, dict(
                        ok=True, **self.server.status(),
                        renders_cached=len(self.server.store)))
                if path.startswith("/api/page/"):
                    return self._page(path, query)
            elif method == "POST":
                if path == "/api/render":
                    return self._render()
                if path == "/api/pdf":
                    return self._export("pdf")
                if path == "/api/zip":
                    return self._export("zip")
                if path == "/api/cancel":
                    return self._cancel()
            if path in _GET or path in _POST or \
                    path.startswith("/api/page/"):
                allow = "GET" if (path in _GET or path.startswith(
                    "/api/page/")) else "POST"
                raise HttpError(405, "use {} for {}".format(allow, path),
                                headers={"Allow": allow})
            raise HttpError(404, "not found: {}".format(path),
                            "the API is under /api/ (options, render, "
                            "page/<id>.png, pdf, zip, status, cancel)")
        except HttpError as e:
            self.close_connection = True
            self._send_json(e.status, e.payload(), e.headers)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # pragma: no cover - defensive
            self.close_connection = True
            traceback.print_exc(file=sys.stderr)
            self._send_json(500, {"ok": False, "error": "{}: {}".format(
                type(e).__name__, e), "hint": "see the server log"})

    def _check_access(self, method: str) -> None:
        if not _is_loopback(self.client_address[0]):
            raise HttpError(403, "the GUI only answers local requests")
        host = self.headers.get("Host")
        try:
            hostname = urlsplit("//" + host).hostname if host else None
        except ValueError:
            hostname = "?"
        if host and not _is_loopback(hostname):
            # DNS rebinding: a page on another name resolving to 127.0.0.1
            raise HttpError(403, "unexpected Host header {!r}".format(host),
                            "open the GUI at {}".format(self.server.url))
        if method in ("GET", "HEAD"):
            return
        if self.headers.get("Sec-Fetch-Site", "") == "cross-site":
            raise HttpError(403, "cross-site requests are not allowed")
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlsplit(origin)
            try:
                port = parsed.port
            except ValueError:
                port = None
            if not (_is_loopback(parsed.hostname)
                    and port == self.server.port):
                raise HttpError(403, "requests from {} are not allowed"
                                .format(origin))

    def _send(self, status: int, body: bytes, ctype: str,
              headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if "Cache-Control" not in (headers or {}):
            self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, data: Dict[str, Any],
                   headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(data, ensure_ascii=False, default=str,
                          separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8",
                   headers)

    def _read_json(self) -> Dict[str, Any]:
        ctype = self.headers.get("Content-Type", "")
        if ctype.split(";")[0].strip().lower() != "application/json":
            raise HttpError(415, "send the body as application/json")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            if self.headers.get("Transfer-Encoding"):
                raise HttpError(411, "send a Content-Length header")
            return {}
        try:
            length = int(raw_length)
        except ValueError:
            raise HttpError(400, "bad Content-Length") from None
        if length < 0:
            raise HttpError(400, "bad Content-Length")
        if length > MAX_BODY:
            if length <= 8 * MAX_BODY:  # drain it so the client reads 413
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(left, 65536))
                    if not chunk:
                        break
                    left -= len(chunk)
            raise HttpError(413, "request body too large ({} bytes, limit "
                            "{})".format(length, MAX_BODY),
                            "the text may hold at most {} characters"
                            .format(self.server.max_text))
        raw = self.rfile.read(length) if length else b""
        if not raw.strip():
            return {}
        try:  # NaN, Infinity and 1e400 are refused like bad syntax
            data = json.loads(raw.decode("utf-8"), parse_float=_finite_float,
                              parse_constant=_no_constant)
        except (UnicodeDecodeError, ValueError) as e:
            raise HttpError(400, "invalid JSON: {}".format(e)) from None
        if not isinstance(data, dict):
            raise HttpError(400, "the body must be a JSON object")
        return data

    # -- GET --------------------------------------------------------------
    def _index(self) -> None:
        self._send(200, _index_html(), "text/html; charset=utf-8",
                   {"Content-Security-Policy": _CSP,
                    "X-Frame-Options": "DENY"})

    def _options(self, query: Dict[str, List[str]]) -> None:
        from handright import api, __version__
        refresh = query.get("refresh", ["0"])[0] not in ("", "0", "false")
        data = dict(api.options(refresh=refresh))
        data["gui"] = {"version": __version__,
                       "max_text": self.server.max_text,
                       "max_pages": self.server.max_pages,
                       "dpi": [50, MAX_DPI],
                       "max_page_pixels": self.server.max_page_pixels,
                       "max_render_pixels": self.server.max_render_pixels,
                       "max_jobs": self.server.max_jobs,
                       "max_font_size": MAX_FONT_SIZE}
        self._send_json(200, data)

    def _page(self, path: str, query: Dict[str, List[str]]) -> None:
        m = _PAGE_PATH_RE.match(path)
        found = self.server.store.page(m.group(1)) if m else None
        if found is None:
            raise HttpError(404, "no such page",
                            "page ids come from POST /api/render; old "
                            "renders expire, so render again")
        entry, index = found
        pid, ext = m.group(1), m.group(2)
        page = entry["pages"][index]
        dpi = _page_dpi(page, entry["meta"])
        data = self.server.store.encoded(
            "{}.{}".format(pid, ext), lambda: _encode(page, ext, dpi))
        headers = {"Cache-Control": "private, max-age=3600, immutable"}
        if query.get("download", ["0"])[0] not in ("", "0", "false"):
            headers["Content-Disposition"] = (
                'attachment; filename="{}-p{:03d}.{}"'.format(
                    _safe_name(entry["meta"].get("seed"), entry["id"]),
                    index + 1, ext))
        self._send(200, data, "image/png" if ext == "png" else "image/jpeg",
                   headers)

    # -- POST -------------------------------------------------------------
    def _cancel(self) -> None:
        self._read_json()
        busy = self.server.status()["busy"]
        if busy:
            self.server.cancel_event.set()
        self._send_json(200, {"ok": True, "cancelled": bool(busy)})

    def _render_args(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """The checked request: text, api.write kwargs, preview (side,
        scale) and format, estimated pixels per page and notes."""
        text = body.pop("text", None)
        if not isinstance(text, str):
            raise HttpError(400, "text must be a string",
                            "POST {\"text\": \"...\", ...api.write "
                            "options}")
        if len(text) > self.server.max_text:
            raise HttpError(413, "text is too long: {} characters (limit "
                            "{})".format(len(text), self.server.max_text),
                            "split it and render the parts separately",
                            limit=self.server.max_text, length=len(text))
        side = body.pop("preview_side", None)
        scale = body.pop("preview_scale", None)
        fmt = str(body.pop("preview_format", None) or "jpeg").lower()
        if fmt not in _PREVIEW_FORMATS:
            raise HttpError(400, "preview_format must be jpeg, png or webp")
        for key, value in (("preview_side", side), ("preview_scale", scale)):
            if value is not None and not _number(value):
                raise HttpError(400, "{} must be a number".format(key))
        scale = max(0.5, min(3.0, float(scale or 1.0)))
        template = body.pop("template", None) or {}
        if not isinstance(template, dict):
            raise HttpError(400, "template must be an object")
        if "progress" in body or "progress" in template:
            raise HttpError(400, "progress can not be set over HTTP",
                            "poll GET /api/status instead")
        kwargs = {k: v for k, v in body.items() if v is not None}
        for key, value in template.items():
            if key in kwargs:
                raise HttpError(400, "{!r} is given twice (as an option and "
                                "in template)".format(key))
            if value is not None:
                kwargs[key] = value
        dpi = kwargs.get("dpi", 300)
        if not _number(dpi):
            raise HttpError(400, "dpi must be a number")
        if dpi > MAX_DPI:
            raise HttpError(413, "dpi {} is too high for the GUI (limit {})"
                            .format(dpi, MAX_DPI),
                            "300 is print quality, 150 a fast draft")
        font_size = kwargs.get("font_size")
        if _number(font_size) and font_size > MAX_FONT_SIZE:
            raise HttpError(400, "font_size must be at most {} px".format(
                MAX_FONT_SIZE))
        # the GUI has no shell to expand "~" (font, fallback_fonts and
        # background are expanded by api.write)
        if isinstance(kwargs.get("hand"), str):
            kwargs["hand"] = os.path.expanduser(kwargs["hand"])
        notes: List[str] = []
        if "jobs" in kwargs:
            jobs = kwargs["jobs"]
            if not isinstance(jobs, int) or isinstance(jobs, bool):
                raise HttpError(400, "jobs must be an integer")
            cpus = os.cpu_count() or 1
            want = cpus if jobs <= 0 else min(jobs, cpus)
            kwargs["jobs"] = max(1, min(want, self.server.max_jobs))
            if kwargs["jobs"] < want:
                notes.append("jobs is limited to {} in the GUI, so that "
                             "Stop and the page limits act after the "
                             "current page".format(kwargs["jobs"]))
        limit = self.server.max_page_pixels
        px = _page_pixels(kwargs)
        pixels = 0
        if px is not None:
            if px[0] * px[1] > limit:
                raise HttpError(413, "pages of {}x{} px are too large (limit "
                                "{} megapixels)".format(px[0], px[1],
                                                        _mp(limit)),
                                "lower dpi or use a smaller paper size")
            captured = _capture_pixels(_effect_params(kwargs), px, dpi)
            if captured > limit:
                raise HttpError(413, "the capture effect makes pages of "
                                "about {} megapixels (limit {})".format(
                                    _mp(captured), _mp(limit)),
                                "lower effect_options dpi or frame, or "
                                "the page dpi")
            pixels = max(px[0] * px[1], captured)
        else:
            _effect_params(kwargs)  # still refuse bad effect options
        return {"text": text, "kwargs": kwargs,
                "preview": (int(side or 0), scale), "format": fmt,
                "pixels": pixels, "notes": notes}

    def _render(self) -> None:
        from handright import api
        from handright._exceptions import LayoutError
        body = self._read_json()
        job = self._render_args(body)
        text, kwargs, fmt = job["text"], job["kwargs"], job["format"]
        server = self.server
        page_pixels = job["pixels"]
        page_limit = server.max_pages
        if page_pixels:
            page_limit = min(page_limit, max(
                1, server.max_render_pixels // page_pixels))
        if not server.render_lock.acquire(blocking=False):
            raise HttpError(409, "another render is running",
                            "wait for it (GET /api/status) or stop it "
                            "(POST /api/cancel)",
                            headers={"Retry-After": "1"}, busy=True)
        t0 = time.perf_counter()
        try:
            server.cancel_event.clear()
            server.set_status(busy=True, stage="layout", done=0, total=0,
                              started=time.time(), error=None)

            def progress(done: int, total: int) -> None:
                server.set_status(stage="render", done=done, total=total)
                if total > server.max_pages:
                    raise _Abort(413, "the text needs {} pages (limit {})"
                                 .format(total, server.max_pages),
                                 "use a smaller font_size or larger "
                                 "paper, or split the text",
                                 pages=total, limit=server.max_pages)
                if total > page_limit:
                    raise _Abort(413, "the text needs {} pages of {} "
                                 "megapixels, {} megapixels in all (limit "
                                 "{} per render: {} page{} at this size)"
                                 .format(total, _mp(page_pixels),
                                         _mp(total * page_pixels),
                                         _mp(server.max_render_pixels),
                                         page_limit,
                                         "" if page_limit == 1 else "s"),
                                 "lower dpi (300 prints well, 150 is a "
                                 "fast draft) or split the text",
                                 pages=total, limit=page_limit)
                if server.cancel_event.is_set():
                    raise _Abort(409, "render cancelled",
                                 "render again when ready",
                                 cancelled=True)

            try:
                result = api.write(text, progress=progress, **kwargs)
            except _Abort as e:
                server.set_status(error=str(e))
                raise HttpError(e.status, str(e), e.hint,
                                **e.extra) from None
            except api.OptionError as e:
                server.set_status(error=str(e))
                raise HttpError(400, str(e), api.hint_for(e),
                                type="OptionError") from None
            except LayoutError as e:
                server.set_status(error=str(e))
                raise HttpError(422, str(e), api.hint_for(e),
                                type="LayoutError") from None
            except api.SetupError as e:
                server.set_status(error=str(e))
                raise HttpError(500, str(e), api.hint_for(e),
                                type="SetupError") from None
            except (FileNotFoundError, ValueError, TypeError) as e:
                server.set_status(error=str(e))
                raise HttpError(400, str(e), api.hint_for(e),
                                type=type(e).__name__) from None
            except MemoryError as e:
                server.set_status(error="out of memory")
                raise HttpError(507, "out of memory", api.hint_for(e),
                                type="MemoryError") from None
            except Exception as e:
                server.set_status(error="{}: {}".format(type(e).__name__, e))
                raise

            render_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            pages = result.pages
            n = len(pages)
            side, scale = job["preview"]
            if not side:
                side = (1200 if n <= 2 else (900 if n <= 8 else 640)) * scale
            side = int(max(160, min(2400, side)))
            server.set_status(stage="preview", done=0, total=n)
            settings = result.settings
            rid = server.store.add(pages, {"seed": result.seed,
                                           "dpi": settings.get("dpi"),
                                           "result": result})
            out = []
            for i, page in enumerate(pages):
                url, w, h = _preview(page, side, fmt)
                pid = "{}-{}".format(rid, i + 1)
                out.append({"id": pid, "n": i + 1, "width": page.width,
                            "height": page.height,
                            "url": "/api/page/{}.png".format(pid),
                            "download": "/api/page/{}.png?download=1"
                                        .format(pid),
                            "preview": url, "preview_width": w,
                            "preview_height": h})
                server.set_status(done=i + 1)
            timing = dict(result.timing)
            timing["preview_s"] = round(time.perf_counter() - t1, 3)
            timing["request_s"] = round(time.perf_counter() - t0, 3)
            timing.setdefault("total_s", round(render_s, 3))
            server.set_status(render=rid)
            self._send_json(200, {
                "ok": True, "render": rid, "seed": result.seed,
                "page_count": n, "pages": out,
                "warnings": list(result.warnings) + job["notes"],
                "timing": timing,
                "font": result.font, "font_name": settings.get("font_name"),
                "paper": result.paper, "style": settings.get("style"),
                "effect": settings.get("effect"),
                "format": getattr(result, "format", "png"),
                "settings": settings, "name": _safe_name(result.seed, rid)})
        finally:
            server.set_status(busy=False, stage="idle")
            server.render_lock.release()

    def _export_result(self, body: Dict[str, Any]) -> Tuple[Any, str]:
        """(WriteResult, render id) for ``{"render": id}`` or
        ``{"pages": [ids]}`` (pages of one render, in that order)."""
        store = self.server.store
        ids = body.get("pages")
        if ids is not None:
            if not isinstance(ids, list) or not ids or not all(
                    isinstance(i, str) for i in ids):
                raise HttpError(400, "pages must be a list of page ids")
            entry, indexes = None, []
            for pid in ids:
                found = store.page(pid)
                if found is None:
                    raise HttpError(404, "no such page: {!r}".format(
                        pid[:40]), "old renders expire; render again")
                if entry is not None and found[0] is not entry:
                    raise HttpError(400, "pages must come from one render")
                entry = found[0]
                indexes.append(found[1])
            result = copy.copy(entry["meta"]["result"])
            result.pages = [entry["pages"][i] for i in indexes]
            return result, entry["id"]
        rid = body.get("render")
        if not isinstance(rid, str):
            raise HttpError(400, "pass {\"render\": id} or {\"pages\": "
                            "[ids]}", "ids come from POST /api/render")
        entry = store.render(rid)
        if entry is None:
            raise HttpError(404, "no such render",
                            "old renders expire; render again")
        return entry["meta"]["result"], entry["id"]

    def _export(self, kind: str) -> None:
        body = self._read_json()
        fmt = str(body.get("format") or "auto").lower()
        if fmt not in ("auto", "png", "jpg", "jpeg"):
            raise HttpError(400, "format must be auto, png or jpg")
        result, rid = self._export_result(body)
        name = _safe_name(result.seed, rid)
        with tempfile.TemporaryDirectory(prefix="handright-gui-") as tmp:
            if kind == "pdf":
                # WriteResult.save sizes every PDF page from its own dpi,
                # so a 200 dpi scan still prints at the paper size
                saved = result.save(os.path.join(tmp, name + ".pdf"))
                with open(saved["pdf"], "rb") as f:
                    data = f.read()
                ctype = "application/pdf"
            else:
                saved = result.save(os.path.join(tmp, name), fmt=fmt)
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
                    names = []
                    for path in saved["pages"]:
                        arc = "{}/{}".format(name, os.path.basename(path))
                        z.write(path, arc)
                        names.append(arc)
                    info = result.to_dict(saved)
                    info.update(pages=names, pdf=None)
                    z.writestr("{}/handright.json".format(name), json.dumps(
                        info, ensure_ascii=False, indent=2, default=str))
                data = buf.getvalue()
                ctype = "application/zip"
        self._send(200, data, ctype, {
            "Content-Disposition": 'attachment; filename="{}.{}"'.format(
                name, kind)})


# -- entry points -------------------------------------------------------------
def _open_browser(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception as e:  # pragma: no cover - platform dependent
        sys.stderr.write("could not open a browser ({}); open {} "
                         "yourself\n".format(e, url))


def _fail(json_output: bool, message: str, code: int, hint: str) -> int:
    if json_output:
        sys.stdout.write(json.dumps({"ok": False, "error": message,
                                     "hint": hint}) + "\n")
        sys.stdout.flush()
    else:
        sys.stderr.write("handright gui: {} ({})\n".format(message, hint))
    return code


def serve(host: str = "127.0.0.1", port: int = 0, open_browser: bool = True,
          *, verbose: bool = False, json_output: bool = False,
          ready: Optional[Callable[[GuiServer], None]] = None) -> int:
    """Run the GUI until interrupted; returns an exit code.

    ``port`` 0 picks a free port. The URL is printed on stdout (as one JSON
    line ``{"ok": true, "url": ...}`` with ``json_output``, for agents).
    ``ready`` is called with the server once it listens (tests stop it
    with ``server.shutdown()`` from another thread).
    """
    try:
        server = make_server(host, port)
    except ValueError as e:
        return _fail(json_output, str(e), 2,
                     "use 127.0.0.1 and open it on this machine")
    except OSError as e:
        return _fail(json_output, "can not listen on {}:{} ({})".format(
            host, port, e), 1, "use --port 0 for a free port")
    server.verbose = verbose
    url = server.url
    if json_output:
        line = json.dumps({"ok": True, "url": url,
                           "host": server.server_address[0],
                           "port": server.port, "pid": os.getpid()})
    else:
        line = "Handright GUI: {}  (Ctrl+C to stop)".format(url)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    if open_browser:
        threading.Thread(target=_open_browser, args=(url,),
                         daemon=True).start()
    if ready is not None:
        ready(server)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        sys.stderr.write("handright gui: stopped\n")
    finally:
        server.server_close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """``handright gui [--host H] [--port P] [--no-browser]``."""
    parser = argparse.ArgumentParser(
        prog="handright gui",
        description="Open the local web interface (127.0.0.1 only).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="loopback address to listen on")
    parser.add_argument("--port", type=int, default=0,
                        help="0 picks a free port")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open a browser window")
    parser.add_argument("--json", action="store_true",
                        help="print {\"ok\": true, \"url\": ...} as one "
                             "JSON line (for agents)")
    parser.add_argument("--verbose", action="store_true",
                        help="log every request to stderr")
    args = parser.parse_args(argv)
    return serve(args.host, args.port, open_browser=not args.no_browser,
                 verbose=args.verbose, json_output=args.json)
