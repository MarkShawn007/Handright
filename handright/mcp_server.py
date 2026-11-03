# coding: utf-8
"""Model Context Protocol server for Handright (stdio, no dependencies).

Register it with Claude Code::

    claude mcp add handright -- python -m handright mcp

(use the absolute path of the Python that has Handright installed, e.g.
``claude mcp add handright -- /path/to/.venv/bin/python -m handright mcp``).
Other MCP clients::

    {"mcpServers": {"handright": {"command": "python",
                                  "args": ["-m", "handright", "mcp"]}}}

Transport: newline-delimited JSON-RPC 2.0 on stdin/stdout; logs go to
stderr only (file descriptor 1 is moved to stderr, so nothing a library or
a worker process prints can corrupt the protocol). Protocol versions
2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05.

Tools: ``handwrite`` (text -> page images, returns the paths, the seed and a
preview image the model can look at; ``notifications/progress`` per page
when the call carries a progress token), ``list_options``, ``fetch_font``
and the personal-handwriting tools ``hand_init``, ``hand_sheet``,
``hand_ingest``, ``hand_segment``, ``hand_label``, ``hand_review``,
``hand_remove``, ``hand_stats``, ``hand_habits``, ``hand_plan`` and
``hand_synth_report``
(listed only when their modules import). Invalid arguments come back as
tool errors (``isError``) the model can read and fix. Images are written
to ``output_dir``, by default a new folder under ``./handwriting/``; when
the server's working directory is ``/`` or not writable (clients often
start servers there) under ``~/Documents/Handright/`` instead
(``$HANDRIGHT_OUTPUT_DIR`` overrides the base).
"""
import base64
import contextlib
import errno
import io
import json
import os
import re
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ("Server", "main", "serve", "validate", "PROTOCOL_VERSIONS")

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
LATEST = PROTOCOL_VERSIONS[0]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

PREVIEW_SIDE = 1024
REVIEW_SIDE = 1568

INSTRUCTIONS = """\
Handright turns text into Chinese handwriting pages meant to pass as real \
documents: printed paper, written in pen, then scanned or photographed.
- Call handwrite with the text. It saves the pages (and a PDF with \
pdf=true) and returns their absolute paths, the seed and a preview image \
of page 1; detail=true adds a 100% crop to check the writing up close. \
Pass the same seed and options again to reproduce a result exactly.
- By default (effect="auto") the page looks printed, hand-written and \
flatbed-scanned (print-scan) and is saved as JPEG. Other looks: \
effect="phone" (phone photo), "phone-wechat", "scan-app" (scanner app, \
how homework is handed in), "photocopy", "fax", "mfp-pdf"...; \
effect="none" gives a clean digital page.
- Papers: lined (default), grid, manuscript-400 (作文纸), tianzige, \
letter, blank, none... Styles: neat, casual (default), messy, rushed. \
paper_options adds e.g. {"edge": "torn", "fold": "half"}; background=\
a photo or scan of real paper writes on it instead.
- Start paragraphs with two ideographic spaces "　　" as Chinese essays do; \
use \\n for line breaks.
- list_options shows installed fonts (pass a font's "use" value as font), \
papers, inks, pens and effects.
- The user's own handwriting: hand_init -> hand_sheet (the user prints \
it, writes one character per cell, photographs it) -> hand_ingest (look \
at the returned review image; hand_remove bad samples) -> \
handwrite(hand=profile). Its result says which characters still came \
from the font; hand_plan says what to write next. Photos of existing \
handwriting: hand_segment -> read the contact sheet, comparing each box \
with its character (a radical missing or extra means a wrong cut; \
hand_label also checks the cuts and lists doubtful ones under \
suspect_boundaries) -> hand_label. Photos \
of whole sentences or a paragraph also teach the writer's habits (how far \
apart they write characters, words and lines, size variation, baseline \
wander): transcribe each line with a space between words; handwrite(hand=\
profile) then follows them (hand_habits shows or clears them)."""


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class ToolError(Exception):
    """A tool failed in a way the model can fix (reported as isError)."""

    def __init__(self, message: str, hint: Optional[str] = None) -> None:
        super().__init__(message)
        self.hint = hint


class ArgumentError(ToolError):
    """The arguments do not match the tool's input schema."""


def _log(message: str) -> None:
    print("handright-mcp: " + message, file=sys.stderr, flush=True)


# -- content helpers ----------------------------------------------------------
def _text(obj) -> Dict[str, Any]:
    if not isinstance(obj, str):
        obj = json.dumps(obj, ensure_ascii=False, default=str)
    return {"type": "text", "text": obj}


def _image(image, max_side: int = PREVIEW_SIDE,
           fmt: str = "JPEG") -> Dict[str, Any]:
    import PIL.Image
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), PIL.Image.Resampling.LANCZOS)
    if fmt == "JPEG" and image.mode not in ("RGB", "L"):
        rgba = image.convert("RGBA")
        page = PIL.Image.new("RGB", image.size, "white")
        page.paste(rgba, mask=rgba.getchannel("A"))
        image = page
    buf = io.BytesIO()
    if fmt == "JPEG":
        image.save(buf, "JPEG", quality=85)
        mime = "image/jpeg"
    else:
        image.save(buf, "PNG", optimize=True)
        mime = "image/png"
    return {"type": "image", "mimeType": mime,
            "data": base64.b64encode(buf.getvalue()).decode("ascii")}


def _ok(data: Dict[str, Any]) -> Dict[str, Any]:
    """``data`` with ``"ok"`` first (it is what a model reads first)."""
    out = {"ok": data.get("ok", True)}
    out.update((k, v) for k, v in data.items() if k != "ok")
    return out


# -- argument validation ------------------------------------------------------
_TYPES = {"string": str, "integer": int, "number": (int, float),
          "boolean": bool, "object": dict, "array": list}


def _type_ok(value, expected) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if name == "null" and value is None:
            return True
        py = _TYPES.get(name)
        if py is None:
            continue
        if name in ("integer", "number") and isinstance(value, bool):
            continue
        if name == "integer" and isinstance(value, float) \
                and value.is_integer():
            return True
        if isinstance(value, py):
            return True
    return False


def _type_name(expected) -> str:
    names = expected if isinstance(expected, list) else [expected]
    return " or ".join(map(str, names))


def _close(value, choices) -> str:
    import difflib
    close = difflib.get_close_matches(str(value), list(map(str, choices)),
                                      n=1)
    return " (did you mean {!r}?)".format(close[0]) if close else ""


def validate(arguments: Any, schema: Dict[str, Any]) -> Dict[str, Any]:
    """Check ``arguments`` against a flat JSON schema; returns a copy.

    Raises :class:`ArgumentError` naming the first problem (a tool error
    the model sees and can fix), or RpcError(INVALID_PARAMS) when
    ``arguments`` is not an object at all.
    """
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise RpcError(INVALID_PARAMS, "arguments must be an object")
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", ()) if k not in arguments
               or arguments[k] is None]
    if missing:
        raise ArgumentError("missing required argument(s): {}".format(
            ", ".join(missing)), "required: {}".format(
                ", ".join(schema.get("required", ()))))
    out = {}
    for key, value in arguments.items():
        spec = props.get(key)
        if spec is None:
            if schema.get("additionalProperties", True) is False:
                raise ArgumentError(
                    "unknown argument {!r}{}".format(key,
                                                     _close(key, props)),
                    "allowed: {}".format(", ".join(props)))
            out[key] = value
            continue
        if value is None:
            continue
        expected = spec.get("type")
        if expected and not _type_ok(value, expected):
            raise ArgumentError("argument {!r} must be {}, got {}".format(
                key, _type_name(expected), type(value).__name__))
        if "enum" in spec and value not in spec["enum"]:
            raise ArgumentError("argument {!r} must be one of {}, got {!r}"
                                "{}".format(key, spec["enum"], value,
                                            _close(value, spec["enum"])))
        items = spec.get("items")
        if isinstance(value, list) and isinstance(items, dict):
            for i, item in enumerate(value):
                if items.get("type") and not _type_ok(item, items["type"]):
                    raise ArgumentError(
                        "argument {!r}[{}] must be {}, got {}".format(
                            key, i, _type_name(items["type"]),
                            type(item).__name__))
                if "enum" in items and item not in items["enum"]:
                    raise ArgumentError(
                        "argument {!r} has an unknown item {!r}{}".format(
                            key, item, _close(item, items["enum"])),
                        "allowed items: {}".format(", ".join(
                            map(str, items["enum"]))))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                raise ArgumentError("argument {!r} must be >= {}".format(
                    key, spec["minimum"]))
            if "maximum" in spec and value > spec["maximum"]:
                raise ArgumentError("argument {!r} must be <= {}".format(
                    key, spec["maximum"]))
            if expected == "integer" and isinstance(value, float):
                value = int(value)
        out[key] = value
    return out


# -- tools --------------------------------------------------------------------
class Context(object):
    """What a tool handler may use besides its arguments."""

    def __init__(self, notify: Optional[Callable[[Dict[str, Any]], None]]
                 = None, progress_token: Any = None) -> None:
        self._notify = notify
        self._token = progress_token

    def progress(self, done: float, total: Optional[float] = None,
                 message: Optional[str] = None) -> None:
        """Send ``notifications/progress`` (when the client asked)."""
        if self._notify is None or self._token is None:
            return
        params: Dict[str, Any] = {"progressToken": self._token,
                                  "progress": done}
        if total is not None:
            params["total"] = total
        if message:
            params["message"] = message
        try:
            self._notify({"jsonrpc": "2.0",
                          "method": "notifications/progress",
                          "params": params})
        except Exception:  # pragma: no cover - a closed pipe
            pass


class Tool(object):
    def __init__(self, name: str, title: str, description: str,
                 properties: Dict[str, Any], handler: Callable,
                 required: Tuple[str, ...] = (), modules: Tuple[str, ...] = (),
                 read_only: bool = False, open_world: bool = False,
                 destructive: bool = False) -> None:
        self.name = name
        self.title = title
        self.description = description
        self.schema = {"type": "object", "properties": properties,
                       "required": list(required),
                       "additionalProperties": False}
        self.handler = handler
        self.modules = modules
        self.read_only = read_only
        self.open_world = open_world
        self.destructive = destructive

    def definition(self, version: str) -> Dict[str, Any]:
        out = {"name": self.name, "description": self.description,
               "inputSchema": self.schema}
        if version >= "2025-03-26":
            out["annotations"] = {"title": self.title,
                                  "readOnlyHint": self.read_only,
                                  "destructiveHint": self.destructive,
                                  "idempotentHint": self.read_only,
                                  "openWorldHint": self.open_world}
        if version >= "2025-06-18":
            out["title"] = self.title
        return out


def _api():
    from handright import api
    return api


def _path(value: str) -> str:
    return os.path.abspath(os.path.expanduser(value))


def _base_out_dir() -> str:
    """``$HANDRIGHT_OUTPUT_DIR``, else ``./handwriting``; clients often
    start servers in ``/`` or another read-only folder, then
    ``~/Documents/Handright`` (or a temp folder)."""
    env = os.environ.get("HANDRIGHT_OUTPUT_DIR")
    if env:
        return _path(env)
    writable = _api()._writable
    try:
        cwd = os.getcwd()
    except OSError:  # the folder was deleted
        cwd = None
    if cwd and cwd != os.path.abspath(os.sep) and writable(cwd):
        return os.path.join(cwd, "handwriting")
    home = os.path.expanduser("~")
    candidates = []
    if home != "~":
        if os.path.isdir(os.path.join(home, "Documents")):
            candidates.append(os.path.join(home, "Documents", "Handright"))
        candidates.append(os.path.join(home, "handwriting"))
    for base in candidates:
        if writable(base):
            return base
    return os.path.join(tempfile.gettempdir(), "handright")


def _fresh_dir(seed) -> str:
    base = _base_out_dir()
    stem = "{}-{}".format(time.strftime("%Y%m%d-%H%M%S"),
                          re.sub(r"[^\w.-]+", "_", str(seed))[:40])
    path = os.path.join(base, stem)
    n = 2
    while os.path.exists(path):
        path = os.path.join(base, "{}-{}".format(stem, n))
        n += 1
    return path


def _choices() -> Dict[str, List[str]]:
    """Enum values for the handwrite schema (empty when unavailable)."""
    out: Dict[str, List[str]] = {}
    try:
        from handright import paper
        out["paper"] = ["none"] + list(paper.kinds())
    except Exception:
        out["paper"] = []
    try:
        from handright import styles
        out["style"] = list(styles.STYLES)
    except Exception:
        out["style"] = []
    try:
        out["pen"] = list(_api()._pen_names())
    except Exception:
        out["pen"] = []
    try:
        out["ink"] = list(_api()._ink_table())
    except Exception:
        out["ink"] = []
    try:
        api = _api()
        out["effect"] = [api.EFFECT_AUTO, "none"] + [
            p["name"] for p in api._effect_presets(api._effects_module())]
    except Exception:
        out["effect"] = []
    return out


def _enum(spec: Dict[str, Any], values: List[str]) -> Dict[str, Any]:
    if values:
        spec = dict(spec, enum=values)
    return spec


def handwrite_tool() -> Tool:
    c = _choices()
    props = {
        "text": {"type": "string", "description":
                 "The text to write (Chinese, Latin, digits, punctuation). "
                 "\\n breaks lines; start paragraphs with two ideographic "
                 "spaces \"　　\"."},
        "output_dir": {"type": "string", "description":
                       "Directory for the page images (created; absolute "
                       "path recommended). Default: a new folder under "
                       "./handwriting/ of the server (~/Documents/Handright"
                       "/ when that is not writable); the result has the "
                       "paths."},
        "font": {"type": "string", "description":
                 "A font's \"use\" value from list_options (e.g. "
                 "\"HanziPen SC\"), a font file path (.ttf/.otf/.ttc; a "
                 ".ttc face as path#index) or a downloaded font key. "
                 "Default: the best handwriting font installed."},
        "fallback_fonts": {"type": "array", "items": {"type": "string"},
                           "description": "Fonts for characters the main "
                           "font lacks. Default: picked automatically."},
        "paper": _enum({"type": "string", "description":
                        "Paper kind; \"none\" is a plain white page. "
                        "Default: lined."}, c["paper"]),
        "paper_options": {"type": "object", "description":
                          "Extra paper settings, e.g. {\"edge\": \"torn\"}, "
                          "{\"fold\": \"half\"}, {\"color\": \"cream\"}, "
                          "{\"texture\": 0.5} (list_options "
                          "include=[\"papers\"] shows each paper's "
                          "defaults)."},
        "background": {"type": "string", "description":
                       "Path of your own photo or scan of a blank page to "
                       "write on instead of generated paper. effect "
                       "\"auto\" then adds no capture (it already is one) "
                       "and a JPEG photo is saved as JPEG with its own "
                       "encoding."},
        "size": {"type": "string", "description":
                 "Page size: A4 (default), A5, B5, 16K, Letter, Legal or "
                 "WIDTHxHEIGHT in mm such as \"148x210\"."},
        "orientation": {"type": "string",
                        "enum": ["portrait", "landscape"]},
        "dpi": {"type": "number", "minimum": 50, "maximum": 1200,
                "description": "Paper resolution. Default 300; 150 renders "
                               "about 4x faster."},
        "style": _enum({"type": "string", "description":
                        "How carefully it is written. Default: casual."},
                       c["style"]),
        "ink": {"type": "string", "description":
                "Ink name ({}) or a colour such as \"#223355\". Default: "
                "blue-black.".format(", ".join(c["ink"]) or "see "
                                     "list_options")},
        "pen": _enum({"type": "string", "description":
                      "Pen model. Default: ballpoint."}, c["pen"]),
        "effect": _enum({"type": "string", "description":
                         "How the page reached the reader. Default \"auto\""
                         ": print-scan (printed paper, written in pen, "
                         "flatbed-scanned). \"phone\" photographed, "
                         "\"phone-wechat\" sent by chat app, \"scan-app\" "
                         "scanner-app look, \"photocopy\", \"fax\"...; "
                         "\"none\" a clean digital page."}, c["effect"]),
        "effect_strength": {"type": "number", "minimum": 0, "maximum": 3,
                            "description": "0 subtle, 1 calibrated "
                                           "(default), 2 heavy."},
        "effect_options": {"type": "object", "description":
                           "Override single capture parameters, e.g. "
                           "{\"age\": 0.4} (yellowed paper), {\"light\": "
                           "\"lamp\"} (phone at night), {\"skew_deg\": "
                           "1.0}; list_options include=[\"effect_"
                           "parameters\"] lists them all."},
        "augraphy": {"type": "array", "description":
                     "Add Augraphy augmentations to the capture (needs the "
                     "augraphy package): class names such as \"InkBleed\", "
                     "\"DirtyDrum\" or objects {\"name\": \"InkBleed\", "
                     "\"phase\": \"ink\"|\"paper\"|\"post\", ...its "
                     "keyword arguments}. Ink and paper steps act on the "
                     "written page before the capture, post steps after "
                     "it. For Augraphy's own default pipeline use effect "
                     "\"augraphy\".",
                     "items": {"type": ["string", "object"]}},
        "seed": {"type": ["integer", "string"], "description":
                 "Same seed + same options = identical pages. Default: "
                 "random (returned in the result)."},
        "pdf": {"type": "boolean", "description":
                "Also save all pages as one PDF (pages keep the paper "
                "size). Default false."},
        "hand": {"type": "string", "description":
                 "Personal handwriting profile directory (see hand_init); "
                 "its glyphs are used first. The result's hand_coverage "
                 "says how much of the text came from it."},
        "persona": {"type": "string", "description":
                    "Any name; gives the writer stable personal quirks so "
                    "two people using one font still differ."},
        "vertical": {"type": "boolean", "description":
                     "Vertical right-to-left columns (竖排)."},
        "layout": {"type": "string", "enum": ["flow", "grid"],
                   "description": "Default: from the paper (grid on "
                                  "squared papers)."},
        "font_size": {"type": "integer", "minimum": 8, "description":
                      "Font size in pixels. Default: fits the paper."},
        "typo_rate": {"type": "number", "minimum": 0, "maximum": 0.2,
                      "description": "Chance per character of a "
                                     "crossed-out slip; 0.005-0.02 looks "
                                     "natural. Default 0."},
        "format": {"type": "string",
                   "enum": ["auto", "png", "jpg", "webp"],
                   "description": "Image format. Default auto: jpg after "
                                  "a JPEG capture (scan, phone...), else "
                                  "png."},
        "jobs": {"type": "integer", "minimum": 0, "description":
                 "Render pages in this many processes (0 = all CPUs). "
                 "Default 1; use 0 for long texts."},
        "template": {"type": "object", "description":
                     "Advanced: any other Template parameter, e.g. "
                     "{\"slant\": 0.1, \"line_spacing\": 120}."},
        "preview": {"type": "boolean", "description":
                    "Return page 1 as an image (<=1024 px JPEG) to check "
                    "the result. Default true."},
        "detail": {"type": "boolean", "description":
                   "Also return a 100% crop of the writing (1024x768) to "
                   "check strokes, ink and scan texture up close. Default "
                   "false."},
    }
    return Tool(
        "handwrite", "Write text as handwriting",
        "Render text as realistic Chinese handwriting pages that look "
        "printed, hand-written and scanned (or photographed, see effect), "
        "and save them as images. Returns JSON with the absolute page "
        "paths, the PDF path, the seed (pass it back to reproduce), the "
        "font used and warnings, plus a preview image of page 1. About "
        "1-3 s per A4 page at 300 dpi; sends progress notifications per "
        "page when the call has a progressToken.", props, _handwrite,
        required=("text",))


#: template keys that are not Template parameters: the argument to use.
_NOT_TEMPLATE = {"text": "text", "format": "format", "fmt": "format",
                 "output_dir": "output_dir", "out": "output_dir",
                 "pdf": "pdf", "preview": "preview", "detail": "detail",
                 "progress": None, "template": None}
_NOT_WRITABLE = "pass output_dir: an absolute folder you can write to"


def _handwrite(args: Dict[str, Any], ctx: Context):
    api = _api()
    text = args.pop("text")
    preview = args.pop("preview", True)
    detail = args.pop("detail", False)
    pdf = bool(args.pop("pdf", False))
    fmt = args.pop("format", None) or api.FORMAT_AUTO
    template = args.pop("template", None) or {}
    if not isinstance(template, dict):
        raise ToolError("template must be an object")
    out = args.pop("output_dir", None)
    augraphy = args.pop("augraphy", None)
    if augraphy:
        if not isinstance(augraphy, list):
            raise ToolError("augraphy must be an array of Augraphy class "
                            "names or step objects",
                            "e.g. [\"InkBleed\", {\"name\": \"DirtyDrum\", "
                            "\"p\": 1}]")
        options = dict(args.get("effect_options") or {})
        if "augraphy" in options:
            raise ToolError("augraphy is given twice (as an argument and in "
                            "effect_options)", "pass it once")
        options["augraphy"] = augraphy
        args["effect_options"] = options
    if args.get("seed") is None:
        args["seed"] = api._new_seed()
    kwargs = {k: v for k, v in args.items() if v is not None}
    for key in ("hand", "background"):
        if isinstance(kwargs.get(key), str):
            kwargs[key] = _path(kwargs[key])
    for key in template:
        if key in _NOT_TEMPLATE:
            arg = _NOT_TEMPLATE[key]
            raise ToolError("{!r} can not go in template".format(key),
                            "pass it as the handwrite argument {!r}".format(
                                arg) if arg else "the server sets it")
        if key in kwargs:
            raise ToolError("{!r} is given twice (as an argument and in "
                            "template)".format(key),
                            "pass it once, as the argument")
    out = _path(out) if out else _fresh_dir(kwargs["seed"])
    if not api._writable(out):  # before minutes of rendering
        raise ToolError("can not write to {}".format(out), _NOT_WRITABLE)
    t = time.perf_counter()
    result = api.write(text, progress=lambda d, n: ctx.progress(
        d, n, "page {}/{}".format(d, n)), **kwargs, **template)
    try:
        saved = result.save(out, fmt=fmt, pdf=pdf)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EROFS, errno.EPERM):
            raise ToolError("can not save the pages to {}: {}".format(
                out, e.strerror or e), _NOT_WRITABLE) from None
        raise
    data = {"ok": True}
    data.update(result.to_dict(saved))
    data["elapsed_s"] = round(time.perf_counter() - t, 3)
    content = [_text(data)]
    if result.pages:
        if preview:
            content.append(_image(result.pages[0]))
        if detail:
            content.append(_image(api._detail(result.pages[0]), 1024))
    return content, data


def list_options_tool() -> Tool:
    return Tool(
        "list_options", "List Handright options",
        "List what handwrite accepts: defaults, installed Chinese fonts "
        "(best handwriting fonts first; pass a font's \"use\" value as "
        "handwrite font), paper kinds, sizes, styles, inks, pens, "
        "scan/photo effects and downloadable fonts. Pass 'include' to get "
        "only some sections; 'template_parameters' (advanced Template "
        "options) is only returned when asked for.",
        {"include": {"type": "array", "items": {"type": "string", "enum": [
            "defaults", "fonts", "papers", "sizes", "styles", "inks", "pens",
            "effects", "fetchable_fonts", "template_parameters",
            "effect_parameters"]},
            "description": "Sections to return. Default: all but "
                           "template_parameters and effect_parameters "
                           "(for handwrite effect_options)."},
         "max_fonts": {"type": "integer", "minimum": 1, "description":
                       "Return at most this many fonts (default 30)."},
         "handwriting_only": {"type": "boolean", "description":
                              "Only fonts that look handwritten."}},
        _list_options, read_only=True)


def _list_options(args: Dict[str, Any], ctx: Context):
    opts = _api().options()
    include = args.get("include") or ["defaults", "fonts", "papers",
                                      "sizes", "styles", "inks", "pens",
                                      "effects", "fetchable_fonts"]
    data: Dict[str, Any] = {"ok": True}
    for key in include:
        if key == "fonts":
            fonts = opts.get("fonts", [])
            if args.get("handwriting_only"):
                fonts = [f for f in fonts if f.get("handwriting")]
            limit = int(args.get("max_fonts") or 30)
            data["fonts"] = [{k: f[k] for k in ("use", "name", "style",
                                                "path", "index",
                                                "handwriting", "default")
                              if k in f} for f in fonts[:limit]]
            data["fonts_total"] = len(fonts)
            data["default_font"] = opts.get("default_font")
        elif key == "effect_parameters":
            data[key] = _effect_parameters()
        elif key == "papers":
            data["papers"] = [{"kind": p["kind"], "name_zh": p.get("name_zh"),
                               "description": p.get("description")}
                              for p in opts.get("papers", [])]
        elif key in opts:
            data[key] = opts[key]
    for key in ("fonts_error", "effects_error"):
        if key in opts:
            data[key] = opts[key]
    unavailable = _unavailable()
    if unavailable:
        data["unavailable_tools"] = unavailable
    return [_text(data)], data


def _effect_parameters() -> Dict[str, Any]:
    """``{name: {default, doc, choices}}`` of the capture parameters."""
    fx = _api()._effects_module()
    params = fx.describe().get("params", {}) if hasattr(
        fx, "describe") else {}
    out = {}
    for name, spec in params.items():
        if name in ("device", "page_dpi"):  # set by the preset / the page
            continue
        entry = {"default": spec.get("default"), "doc": spec.get("doc")}
        if spec.get("choices"):
            entry["choices"] = spec["choices"]
        out[name] = entry
    return out


def fetch_font_tool() -> Tool:
    try:
        from handright import fontfinder
        keys = list(fontfinder.FETCHABLE)
    except Exception:
        keys = []
    return Tool(
        "fetch_font", "Download a free handwriting font",
        "Download a free (SIL OFL) Chinese handwriting font into "
        "Handright's font folder and return its path; then pass it as "
        "handwrite font. lxgw-wenkai is the best general choice. Needs "
        "network access; an existing download is reused.",
        {"name": _enum({"type": "string", "description": "Font key."},
                       keys),
         "force": {"type": "boolean", "description":
                   "Download again even if present."}},
        _fetch_font, required=("name",), open_world=True)


def _fetch_font(args: Dict[str, Any], ctx: Context):
    from handright import fontfinder

    def progress(done: int, total: Optional[int]) -> None:
        ctx.progress(done, total, "downloading")

    path = fontfinder.fetch_font(args["name"], force=bool(args.get("force")),
                                 progress=progress)
    _api().options(refresh=True)
    data = {"ok": True, "name": args["name"], "path": path,
            "next": "handwrite(font={!r})".format(path)}
    return [_text(data)], data


# -- personal handwriting tools -----------------------------------------------
_PROFILE = {"type": "string", "description":
            "Handwriting profile directory (created by hand_init)."}


def _profile(path: str):
    from handright.hand.profile import HandProfile
    try:
        return HandProfile(_path(path))
    except FileNotFoundError as e:
        raise ToolError(str(e), "create it with hand_init first") from None
    except ValueError as e:
        raise ToolError(str(e), "pass the profile directory (the one "
                                "holding profile.json)") from None


def _review_image(prof, items, notes=None, title=None):
    """First review page of ``items`` ((char, index) pairs) or None."""
    if not items:
        return None, 0
    from handright.hand import cli as hand_cli
    pages = hand_cli.review_sheets(prof, items, notes=notes, title=title,
                                   cell=96, cols=12, max_side=REVIEW_SIDE)
    return pages[0], len(pages)


def _sample_summary(samples) -> Dict[str, Any]:
    """Compact form of a list of added samples."""
    out: Dict[str, Any] = {
        "added_chars": "".join(s.get("char", "") for s in samples)}
    low = ["{}#{}".format(s["char"], s["index"]) for s in samples
           if s.get("index") is not None and s.get("quality", 1.0) < 0.6]
    if low:
        out["low_quality"] = low
    return out


def _hand_init(args, ctx: Context):
    from handright.hand.profile import HandProfile
    path = _path(args["profile"])
    existed = os.path.exists(os.path.join(path, "profile.json"))
    prof = HandProfile(path, create=True, name=args.get("name"))
    data = {"ok": True, "profile": prof.path, "name": prof.name,
            "existed": existed, "chars": len(prof.chars()),
            "samples": len(prof),
            "next": "hand_sheet to print a sample sheet, or hand_segment "
                    "for a photo of existing handwriting"}
    return [_text(data)], data


def _sheet_capacity(args) -> int:
    """Characters one sheet page holds with these settings (64 for A4,
    20 mm cells), as the hand CLI sizes its batches."""
    try:
        from handright.hand import cli as hand_cli
        cells = hand_cli._capacity(args.get("page") or "A4",
                                   int(args.get("dpi") or 300),
                                   float(args.get("cell_mm") or 20.0),
                                   None, None)
    except Exception:
        cells = 64
    return max(int(cells) // max(int(args.get("repeats") or 1), 1), 1)


def _hand_sheet(args, ctx: Context):
    from handright.hand import sheet as hsheet
    prof = _profile(args["profile"])
    chars = args.get("chars")
    if not chars or chars == "auto":
        from handright.hand import plan
        chars = plan.next_chars(prof, args.get("target_text") or (),
                                batch=int(args.get("count")
                                          or _sheet_capacity(args)))
    chars = [c for c in chars if not c.isspace()]
    if not chars:
        raise ToolError("no characters to put on the sheet",
                        "pass chars, or target_text for chars='auto'")
    kwargs = {}
    for key in ("repeats", "page", "cell_mm", "guides", "title", "dpi"):
        if args.get(key) is not None:
            kwargs[key] = args[key]
    sheets = hsheet.make_sheet(prof, chars, **kwargs)
    out = args.get("output") or os.path.join(
        prof.path, "sheets", "sheet-{}.pdf".format(sheets[0].sheet_id))
    paths = hsheet.save_sheets(sheets, _path(out))
    data = {"ok": True, "paths": [os.path.abspath(p) for p in paths],
            "sheet_ids": [s.sheet_id for s in sheets],
            "pages": len(sheets), "chars": "".join(dict.fromkeys(chars)),
            "cells": sum(len(s.manifest.get("cells", ())) for s in sheets),
            "next": "the user prints it at 100% scale, writes one "
                    "character per cell with their usual pen, photographs "
                    "each page flat with all four corner markers visible; "
                    "then call hand_ingest with the photo"}
    content = [_text(data)]
    if args.get("preview", True):
        content.append(_image(sheets[0].image, PREVIEW_SIDE))
    return content, data


def _hand_ingest(args, ctx: Context):
    from handright.hand import ingest
    prof = _profile(args["profile"])
    image = _path(args["image"])
    if not os.path.isfile(image):
        raise ToolError("image not found: {}".format(image))
    if image.lower().endswith(".pdf"):
        raise ToolError("{} is a printable sheet, not a photo of a filled-"
                        "in one".format(os.path.basename(image)),
                        "the user prints it, writes one character per cell "
                        "and photographs or scans it; pass that photo or "
                        "scan (JPEG/PNG) as image")
    fn = ingest.ingest_scan if args.get("scan") else ingest.ingest_photo
    kwargs: Dict[str, Any] = {}
    for key in ("sheet_id", "debug_dir", "manifest"):
        if args.get(key):
            kwargs[key] = (_path(args[key]) if key != "sheet_id"
                           else args[key])
    if args.get("skip_flagged"):
        kwargs["skip_flagged"] = True
    report = dict(fn(prof, image, **kwargs))
    if report.get("error"):
        raise ToolError(report["error"], "check that all four corner "
                        "markers are visible; for flatbed scans pass "
                        "scan=true; pass debug_dir to see what was found")
    samples = report.pop("samples", None) or []
    report = {k: v for k, v in report.items()
              if v is not None and k != "error"}
    report.update(_sample_summary(samples))
    report["ok"] = True
    report["profile_chars"] = len(prof.chars())
    report["profile_samples"] = len(prof)
    report["next"] = ("look at the review image: every cell must show its "
                      "labelled character, clean and uncut; drop bad ones "
                      "with hand_remove (e.g. samples=[\"字#1\"]); then "
                      "hand_plan for what to write next, or handwrite("
                      "hand=profile)")
    data = _ok(report)
    content = [_text(data)]
    if args.get("preview", True) and samples:
        notes = {(f["char"], f["index"]): f.get("reason", "flagged")
                 for f in report.get("flagged", ())
                 if f.get("index") is not None and f.get("char")}
        page, _ = _review_image(prof, [(s["char"], s["index"])
                                       for s in samples], notes,
                                "added from {}".format(
                                    os.path.basename(image)))
        if page is not None:
            content.append(_image(page, REVIEW_SIDE, "PNG"))
    return content, data


def _hand_segment(args, ctx: Context):
    from handright.hand import segment
    image = _path(args["image"])
    if not os.path.isfile(image):
        raise ToolError("image not found: {}".format(image))
    work_dir = _path(args["work_dir"])
    kwargs = {}
    if args.get("expected_lines"):
        kwargs["expected_lines"] = int(args["expected_lines"])
    if args.get("rotate") is not None:
        kwargs["rotate"] = int(args["rotate"])
    session = segment.segment_image(image, work_dir=work_dir, **kwargs)
    contact = [os.path.join(work_dir, c) for c in session.get("contact")
               or ()]
    data = {
        "ok": True, "work_dir": work_dir,
        "session": os.path.join(work_dir, "session.json"),
        "boxes": session.get("boxes"),
        "lines": [{"id": ln["id"], "boxes": len(ln["boxes"])}
                  for ln in session.get("lines", ())],
        "contact": contact,
        "overlay": (os.path.join(work_dir, session["overlay"])
                    if session.get("overlay") else None),
        "warnings": session.get("warnings", []),
        "labels_template": session.get("labels_template"),
        "instructions": session.get("instructions"),
        "next": "read the contact sheet, transcribe each line (one char "
                "per box), then call hand_label",
    }
    content = [_text(data)]
    if args.get("preview", True) and contact:
        import PIL.Image
        with PIL.Image.open(contact[0]) as im:
            content.append(_image(im.convert("RGB"), REVIEW_SIDE, "PNG"))
    return content, data


def _hand_label(args, ctx: Context):
    from handright.hand import segment
    prof = _profile(args["profile"])
    labels = args["labels"]
    kwargs = {"habits": args.get("habits", True),
              "boundaries": args.get("boundaries") or "check"}
    if args.get("min_quality") is not None:
        kwargs["min_quality"] = float(args["min_quality"])
    report = dict(segment.apply_labels(prof, _path(args["work_dir"]),
                                       labels, **kwargs))
    samples = report.pop("samples", None) or []
    index_of = {}  # samples carry their file, not their index
    for ch in {s.get("char") for s in samples if s.get("char")}:
        for i, smp in enumerate(prof.samples(ch)):
            index_of[smp.file] = i
    added = [dict(s, index=index_of.get(s.get("file"))) for s in samples]
    report.update(_sample_summary(added))
    report.setdefault("ok", True)
    cuts = [m for m in report.get("suspect_boundaries") or ()
            if not m.get("fixed")]
    if cuts:
        report["next"] = (
            "look at the boundaries picture (each doubtful pair now, as "
            "proposed and in a reference font); if the proposals are "
            "right, call hand_label again with boundaries=\"fix\" (or add "
            "{\"move\": [" + ", ".join('\"{}\"'.format(m["move"])
                                       for m in cuts) + "]} to the labels); "
            "if the boxes were right, label them one by one under boxes")
    elif report.get("mismatched_lines"):
        report["next"] = ("fix the mismatched lines (merge/split boxes, "
                          "label boxes one by one, or force=true) and call "
                          "hand_label again; filed boxes are not added "
                          "twice")
    else:
        report["next"] = ("look at the review image; drop bad samples "
                          "with hand_remove; then handwrite(hand=profile)")
    data = _ok(report)
    content = [_text(data)]
    items = [(s["char"], s["index"]) for s in added
             if s.get("index") is not None]
    if args.get("preview", True) and items:
        page, _ = _review_image(prof, items, title="labelled samples")
        if page is not None:
            content.append(_image(page, REVIEW_SIDE, "PNG"))
    picture = (report.get("boundary_check") or {}).get("picture")
    if args.get("preview", True) and cuts and picture and os.path.isfile(
            picture):
        import PIL.Image
        with PIL.Image.open(picture) as im:
            content.append(_image(im.convert("RGB"), REVIEW_SIDE, "PNG"))
    return content, data


def _hand_review(args, ctx: Context):
    prof = _profile(args["profile"])
    chars = args.get("chars")
    data: Dict[str, Any] = {"ok": True, "profile": prof.path,
                            "chars": len(prof.chars()),
                            "samples": len(prof)}
    if args.get("synthesized"):
        from handright.hand import synth
        wanted = [c for c in dict.fromkeys(chars or "") if not c.isspace()]
        if not wanted:
            raise ToolError("synthesized review needs chars",
                            "pass the characters to check")
        per = synth.report(prof, wanted).get("chars") or {}
        groups = {"written": "", "synthesized": "", "fallback": ""}
        for ch in wanted:
            status = (per.get(ch) or {}).get("status") or "fallback"
            groups[status] = groups.get(status, "") + ch
        data["review"] = "synthesized"
        data.update(groups)
        if not groups["synthesized"]:
            data["note"] = (
                "nothing to show: written characters use the writer's own "
                "samples (hand_review without synthesized shows them), "
                "fallback ones the font (hand_synth_report says what to "
                "write to unlock them)")
            return [_text(data)], data
        image = synth.review_sheet(prof, list(groups["synthesized"]))
        data["how_to_read"] = ("one row per synthesized character: it, "
                               "assembled from the writer's components, "
                               "then the samples it was cut from (used "
                               "part in red)")
        return [_text(data), _image(image, REVIEW_SIDE, "PNG")], data
    data["review"] = "samples"
    pool = sorted(prof.chars()) if not chars else [
        c for c in dict.fromkeys(chars) if c in prof]
    items = [(c, i) for c in pool for i in range(len(prof.samples(c)))]
    max_quality = args.get("max_quality")
    if max_quality is not None:
        items = [(c, i) for c, i in items
                 if prof.samples(c)[i].quality <= float(max_quality)]
    if not items:
        data["note"] = ("the profile has no samples yet" if not len(prof)
                        else "no samples match")
        return [_text(data)], data
    from handright.hand import cli as hand_cli
    pages = hand_cli.review_sheets(prof, items, cell=int(args.get("cell")
                                                         or 96),
                                   cols=12, max_side=REVIEW_SIDE)
    page_no = min(max(int(args.get("page") or 1), 1), len(pages))
    data.update({"shown": len(items), "page": page_no,
                 "pages": len(pages),
                 "how_to_fix": "labels are 字#index; an orange frame marks "
                               "low quality; drop a bad sample with "
                               "hand_remove(samples=[\"字#index\"]) or "
                               "write it again on the next sheet"})
    return [_text(data), _image(pages[page_no - 1], REVIEW_SIDE, "PNG")], \
        data


_SAMPLE_RE = re.compile(r"^(?:U\+([0-9A-Fa-f]{4,6})|(.))(?:#(\d+))?$")


def _hand_remove(args, ctx: Context):
    prof = _profile(args["profile"])
    specs = []
    for text in args.get("samples") or ():
        m = _SAMPLE_RE.match(str(text).strip())
        if not m:
            raise ToolError("can not read sample {!r}".format(text),
                            "use 字, 字#2 or U+5B57#2 (see hand_review)")
        ch = chr(int(m.group(1), 16)) if m.group(1) else m.group(2)
        specs.append((ch, int(m.group(3)) if m.group(3) else None))
    source = args.get("source")
    if not specs and not source:
        raise ToolError("say what to remove", "pass samples=[\"字#1\"] or "
                        "source (e.g. a sheet id)")
    targets: Dict[str, set] = {}
    errors = []
    for ch, idx in specs:
        n = len(prof.samples(ch))
        if n == 0:
            errors.append("no samples of {!r}".format(ch))
        elif idx is None:
            if n > 1 and not args.get("all"):
                errors.append("{!r} has {} samples; pass {}#N (see "
                              "hand_review) or all=true".format(ch, n, ch))
            else:
                targets.setdefault(ch, set()).update(range(n))
        elif not 0 <= idx < n:
            errors.append("{!r} has no sample #{} (it has {})".format(
                ch, idx, n))
        else:
            targets.setdefault(ch, set()).add(idx)
    if errors:  # remove nothing unless every request is clear
        raise ToolError("; ".join(errors), "check the labels with "
                        "hand_review(chars=...)")
    if source:
        for ch in sorted(prof.chars()):
            for i, s in enumerate(prof.samples(ch)):
                if source in s.source:
                    targets.setdefault(ch, set()).add(i)
    removed = []
    for ch in sorted(targets):
        samples = prof.samples(ch)
        for i in sorted(targets[ch], reverse=True):
            removed.append("{}#{}".format(ch, i))
            prof.remove(ch, i, save=False)
    if removed:
        prof.save()
    data = {"ok": True, "removed": sorted(removed), "count": len(removed),
            "profile_chars": len(prof.chars()), "profile_samples": len(prof),
            "note": "later samples of a character move down one index"}
    return [_text(data)], data


def _hand_stats(args, ctx: Context):
    from handright.hand import cli as hand_cli
    prof = _profile(args["profile"])
    data: Dict[str, Any] = {"ok": True, "profile": prof.path,
                            "name": prof.name, "stats": prof.stats(),
                            "habits": hand_cli.habits_info(prof)}
    try:
        from handright.hand import plan
        data["coverage"] = plan.coverage(prof, args.get("target_text"))
    except ImportError as e:
        data["coverage_error"] = str(e)
    return [_text(data)], data


def _hand_habits(args, ctx: Context):
    from handright.hand import cli as hand_cli
    prof = _profile(args["profile"])
    data: Dict[str, Any] = {"ok": True, "profile": prof.path}
    source = args.get("source")
    if source and not args.get("clear"):
        raise ToolError("source needs clear=true",
                        "source names the photo whose habits to forget")
    if args.get("clear"):
        from handright.hand import segment
        before = hand_cli.habits_info(prof)
        gone = segment.forget_habits(prof, source)
        if source and not gone:
            raise ToolError("no learned habits come from {!r}".format(
                source), "learned from: {}".format(", ".join(
                    p["source"] for p in before.get("photos", ()))
                    or "nothing"))
        data["cleared"] = gone if gone or source else (
            ["learned habits"] if before.get("learned") else [])
    data.update(hand_cli.habits_info(
        prof, font_size=float(args.get("font_size") or 96)))
    return [_text(data)], data


def _hand_plan(args, ctx: Context):
    from handright.hand import plan
    prof = _profile(args["profile"])
    kwargs = {"batch": int(args.get("batch") or _sheet_capacity({}))}
    if args.get("max_rounds") is not None:
        kwargs["max_rounds"] = int(args["max_rounds"])
    data = dict(plan.make_plan(prof, args.get("target_text") or (),
                               **kwargs))
    data.pop("tips_zh" if args.get("lang") != "zh" else "tips", None)
    for rnd in data.get("rounds") or ():
        if isinstance(rnd, dict):  # "chars" says the same, shorter
            rnd.pop("items", None)
            if args.get("lang") == "zh":
                rnd.pop("why", None)
            else:
                rnd.pop("why_zh", None)
    data["next"] = ("hand_sheet(chars=\"auto\", target_text=...) prints "
                    "the first round")
    data = _ok(data)
    return [_text(data)], data


def _hand_synth_report(args, ctx: Context):
    from handright.hand import synth
    prof = _profile(args["profile"])
    report = synth.report(prof, args["chars"],
                          reference=args.get("reference_font"))
    per = report.get("chars") or {}
    groups: Dict[str, str] = {"written": "", "synthesized": "",
                              "fallback": ""}
    unlock: Dict[str, List[str]] = {}
    for ch, entry in per.items():
        status = entry.get("status")
        groups[status] = groups.get(status, "") + ch
        if status == "fallback":
            unlock[ch] = sorted({w for m in entry.get(
                "missing_components") or () for w in m.get("write", ())[:2]})
    data: Dict[str, Any] = {"ok": True, "totals": report.get("totals")}
    data.update(groups)
    data["write_to_unlock"] = unlock
    data["details"] = {ch: e for ch, e in per.items()
                       if e.get("status") != "written"}
    return [_text(data)], data


def hand_tools() -> List[Tool]:
    target = {"type": "string", "description":
              "Text the writer wants to produce; its characters come "
              "first."}
    preview = {"type": "boolean", "description":
               "Return the review image of the new samples (default "
               "true)."}
    return [
        Tool("hand_init", "Create a handwriting profile",
             "Create (or open) a personal handwriting profile directory "
             "that will hold the writer's own character samples.",
             {"profile": _PROFILE, "name": {"type": "string",
                                            "description": "Writer name."}},
             _hand_init, required=("profile",),
             modules=("handright.hand.profile",)),
        Tool("hand_sheet", "Make a printable sample sheet",
             "Generate printable sheets of writing cells for the writer to "
             "fill in by hand. chars=\"auto\" (default) picks the most "
             "useful characters (target_text first). Returns the PDF path "
             "and a preview.",
             {"profile": _PROFILE,
              "chars": {"type": "string", "description":
                        "Characters to write, or \"auto\"."},
              "target_text": target,
              "count": {"type": "integer", "minimum": 1, "description":
                        "With chars=auto: how many characters (default: "
                        "what one page holds, 64 on A4 with 20 mm "
                        "cells)."},
              "repeats": {"type": "integer", "minimum": 1, "description":
                          "Cells per character (default 1)."},
              "page": {"type": "string", "enum": ["A4", "A5", "B5",
                                                  "LETTER"]},
              "cell_mm": {"type": "number", "minimum": 8, "maximum": 40},
              "dpi": {"type": "integer", "minimum": 100, "maximum": 600,
                      "description": "Sheet resolution (default 300)."},
              "guides": {"type": "string", "enum": ["tianzige", "cross",
                                                    "none"]},
              "title": {"type": "string"},
              "output": {"type": "string", "description":
                         "PDF (or PNG) path. Default: "
                         "<profile>/sheets/sheet-<id>.pdf."},
              "preview": {"type": "boolean", "description":
                          "Return page 1 as an image (default true)."}},
             _hand_sheet, required=("profile",),
             modules=("handright.hand.sheet", "handright.hand.plan")),
        Tool("hand_ingest", "Read a filled-in sample sheet",
             "Cut the characters out of a photo or scan of a filled-in "
             "sample sheet and add them to the profile. Returns the added "
             "characters, flagged cells and a review image of the new "
             "samples to check (drop bad ones with hand_remove).",
             {"profile": _PROFILE,
              "image": {"type": "string", "description":
                        "Photo or scan of one sheet page."},
              "scan": {"type": "boolean", "description":
                       "The image is a straight flatbed scan."},
              "sheet_id": {"type": "string", "description":
                           "Only if the id markers are unreadable."},
              "manifest": {"type": "string", "description":
                           "Manifest JSON of a sheet made for another "
                           "profile."},
              "skip_flagged": {"type": "boolean", "description":
                               "Leave out cells that look wrong."},
              "debug_dir": {"type": "string", "description":
                            "Write diagnostic images here."},
              "preview": preview},
             _hand_ingest, required=("profile", "image"),
             modules=("handright.hand.ingest", "handright.hand.cli")),
        Tool("hand_segment", "Segment a photo of handwriting",
             "Find lines and characters in a photo of existing handwriting "
             "(notes, letters). Returns line ids with box counts and the "
             "numbered contact sheet as an image: compare each box with the "
             "character it should hold (a radical missing or extra means a "
             "wrong cut: fix it with merge/split/move in hand_label), "
             "transcribe it and call hand_label.",
             {"image": {"type": "string", "description": "Photo or scan."},
              "work_dir": {"type": "string", "description":
                           "Directory for the session files."},
              "expected_lines": {"type": "integer", "minimum": 1},
              "rotate": {"type": "integer", "enum": [0, 90, 180, 270],
                         "description": "Turn the photo clockwise by this "
                                        "much first (default: sideways or "
                                        "upside-down writing is detected "
                                        "and turned upright)."},
              "preview": {"type": "boolean", "description":
                          "Return the contact sheet image (default "
                          "true)."}},
             _hand_segment, required=("image", "work_dir"),
             modules=("handright.hand.segment",)),
        Tool("hand_label", "Label segmented characters",
             "File the boxes of a hand_segment session into the profile. "
             "labels: {\"lines\": {\"L1\": \"今天 天气 很 好，\"}} (one "
             "char per box in order; put a space between words: spaces "
             "take no box), optionally {\"boxes\": {\"L1-3\": \"天\"}}, "
             "{\"merge\": [[\"L3-4\", \"L3-5\"]]}, {\"split\": {\"L2-6\": "
             "2}} (or \"@x\" to cut at a work-image column), {\"move\": "
             "[\"L2-15>L2-16@x\"]} (the ink of L2-15 beyond column x goes "
             "to L2-16), \"force\": true. Each cut between labelled "
             "neighbours is checked against the chars' shapes: doubtful ones "
             "come back under suspect_boundaries (with the move that fixes "
             "them and a picture) and are not filed; boundaries=\"fix\" "
             "applies the moves. Lines of running text filed in full "
             "also teach the writer's spacing and layout habits (returned "
             "under habits; relabelling a photo re-measures it). Returns a "
             "review image of the new samples.",
             {"profile": _PROFILE,
              "work_dir": {"type": "string", "description":
                           "The hand_segment work_dir."},
              "labels": {"type": ["object", "string"], "description":
                         "Labels object (or JSON text)."},
              "min_quality": {"type": "number", "minimum": 0,
                              "maximum": 1},
              "habits": {"type": "boolean", "description":
                         "Learn spacing, size, baseline and line habits "
                         "from the labelled lines (default true)."},
              "boundaries": {"type": "string",
                             "enum": ["check", "fix", "off"],
                             "description": "Check the cuts between "
                             "labelled neighbours against their chars "
                             "(default check), also apply the proposed "
                             "fixes (fix), or not (off)."},
              "preview": preview},
             _hand_label, required=("profile", "work_dir", "labels"),
             modules=("handright.hand.segment", "handright.hand.cli")),
        Tool("hand_review", "Show the profile's samples",
             "Return a contact sheet image of the profile's samples "
             "(labelled 字#index with their quality, low quality framed "
             "orange) to check for bad crops, or with synthesized=true how "
             "missing characters are assembled from written components.",
             {"profile": _PROFILE,
              "chars": {"type": "string", "description":
                        "Only these characters (default: all)."},
              "max_quality": {"type": "number", "minimum": 0,
                              "maximum": 1, "description":
                              "Only samples with quality <= this."},
              "synthesized": {"type": "boolean", "description":
                              "Review how chars missing from the profile "
                              "are assembled from written components; "
                              "the result also says which of chars are "
                              "written / synthesized / fallback."},
              "cell": {"type": "integer", "minimum": 48, "maximum": 256},
              "page": {"type": "integer", "minimum": 1, "description":
                       "Review page for large profiles (default 1)."}},
             _hand_review, required=("profile",),
             modules=("handright.hand.profile", "handright.hand.cli"),
             read_only=True),
        Tool("hand_remove", "Remove bad samples",
             "Delete samples from the profile: samples=[\"字#2\", "
             "\"U+5B57#0\"] (labels as on hand_review), a plain \"字\" "
             "when it has one sample (or all=true), or every sample whose "
             "source contains source (e.g. a sheet id). Nothing is "
             "removed if any request is unclear.",
             {"profile": _PROFILE,
              "samples": {"type": "array", "items": {"type": "string"}},
              "all": {"type": "boolean", "description":
                      "A plain character removes all its samples."},
              "source": {"type": "string"}},
             _hand_remove, required=("profile",),
             modules=("handright.hand.profile",), destructive=True),
        Tool("hand_stats", "Profile statistics",
             "Writer statistics (stroke width, slant, size), the writing "
             "habits learned from labelled sentences and coverage of "
             "everyday text and of target_text.",
             {"profile": _PROFILE, "target_text": target},
             _hand_stats, required=("profile",),
             modules=("handright.hand.profile", "handright.hand.cli"),
             read_only=True),
        Tool("hand_habits", "Learned writing habits",
             "The writer's habits learned from photos of sentences "
             "labelled with hand_label: spacing of characters, words and "
             "lines, size variation, baseline wander, in numbers and in "
             "words, the photos they came from and the handwrite "
             "parameters they set at font_size. clear=true forgets them "
             "(only one photo's with source).",
             {"profile": _PROFILE,
              "font_size": {"type": "number", "minimum": 8, "description":
                            "Show the parameters implied at this font "
                            "size, px (default 96)."},
              "clear": {"type": "boolean", "description":
                        "Forget the learned habits."},
              "source": {"type": "string", "description":
                         "With clear: only those learned from this photo "
                         "(a source listed under photos)."}},
             _hand_habits, required=("profile",),
             modules=("handright.hand.cli", "handright.hand.segment"),
             destructive=True),
        Tool("hand_plan", "Plan the next sample sheets",
             "What the writer should write next, in rounds of one sheet "
             "each, prioritising target_text, then frequent characters "
             "and extra variants.",
             {"profile": _PROFILE, "target_text": target,
              "batch": {"type": "integer", "minimum": 1, "description":
                        "Characters per round (default: what one A4 "
                        "sheet holds, 64)."},
              "max_rounds": {"type": "integer", "minimum": 1},
              "lang": {"type": "string", "enum": ["en", "zh"],
                       "description": "Language of tips (default en)."}},
             _hand_plan, required=("profile",),
             modules=("handright.hand.plan",), read_only=True),
        Tool("hand_synth_report", "Which characters can be written",
             "For each character of chars: written (own samples), "
             "synthesized (assembled from components) or fallback (font), "
             "and which characters to write to unlock the fallbacks.",
             {"profile": _PROFILE,
              "chars": {"type": "string", "description": "Text to check."},
              "reference_font": {"type": "string", "description":
                                 "Font used to place components "
                                 "(default: the default font)."}},
             _hand_synth_report, required=("profile", "chars"),
             modules=("handright.hand.synth",), read_only=True),
    ]


_availability: Dict[str, Optional[str]] = {}


def _module_error(name: str) -> Optional[str]:
    if name not in _availability:
        import importlib
        try:
            importlib.import_module(name)
            _availability[name] = None
        except Exception as e:
            _availability[name] = "{}: {}".format(type(e).__name__, e)
    return _availability[name]


def _unavailable() -> Dict[str, str]:
    out = {}
    for tool in hand_tools():
        for module in tool.modules:
            error = _module_error(module)
            if error:
                out[tool.name] = error
                break
    return out


# -- server -------------------------------------------------------------------
class Server(object):
    """JSON-RPC dispatcher; :meth:`handle` maps one message to a reply.

    ``notify`` (optional) sends a message to the client while a request
    runs (progress notifications).
    """

    def __init__(self, notify: Optional[Callable[[Dict[str, Any]], None]]
                 = None) -> None:
        self.protocol_version = LATEST
        self.initialized = False
        self.notify = notify
        self._tools: Optional[Dict[str, Tool]] = None
        self._unavailable: Dict[str, str] = {}

    # tools are built lazily: their enums need fonts/papers/effects
    def tools(self) -> Dict[str, Tool]:
        if self._tools is None:
            tools = [handwrite_tool(), list_options_tool(),
                     fetch_font_tool()]
            self._unavailable = _unavailable()
            tools.extend(t for t in hand_tools()
                         if t.name not in self._unavailable)
            if self._unavailable:
                note = " Unavailable on this install: {}.".format("; ".join(
                    "{} ({})".format(k, v)
                    for k, v in self._unavailable.items()))
                tools[1].description += note
            self._tools = {t.name: t for t in tools}
        return self._tools

    def handle(self, message: Any) -> Optional[Any]:
        if isinstance(message, list):
            if not message:
                return _error(None, INVALID_REQUEST, "empty batch")
            replies = [r for r in (self.handle(m) for m in message)
                       if r is not None]
            return replies or None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(message.get("id") if isinstance(message, dict)
                          else None, INVALID_REQUEST,
                          "not a JSON-RPC 2.0 message")
        if "method" not in message:
            return None  # a response to us; we send no requests
        method = message["method"]
        msg_id = message.get("id")
        is_notification = "id" not in message
        params = message.get("params") or {}
        try:
            if not isinstance(method, str):
                raise RpcError(INVALID_REQUEST, "method must be a string")
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            result = self.dispatch(method, params, is_notification)
        except RpcError as e:
            if is_notification:
                return None
            return _error(msg_id, e.code, e.message, e.data)
        except Exception as e:  # pragma: no cover - defensive
            _log("internal error in {}: {}".format(
                method, traceback.format_exc()))
            if is_notification:
                return None
            return _error(msg_id, INTERNAL_ERROR, "internal error: "
                          "{}: {}".format(type(e).__name__, e))
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    def dispatch(self, method: str, params: Dict[str, Any],
                 is_notification: bool) -> Any:
        if method == "initialize":
            return self.initialize(params)
        if method.startswith("notifications/"):
            if method == "notifications/initialized":
                self.initialized = True
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [t.definition(self.protocol_version)
                              for t in self.tools().values()]}
        if method == "tools/call":
            return self.call_tool(params)
        if method in ("resources/list", "resources/templates/list"):
            key = "resources" if method == "resources/list" else \
                "resourceTemplates"
            return {key: []}
        if method == "prompts/list":
            return {"prompts": []}
        raise RpcError(METHOD_NOT_FOUND, "method not found: {}".format(
            method))

    def initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        from handright import __version__
        requested = params.get("protocolVersion")
        self.protocol_version = (requested if requested in PROTOCOL_VERSIONS
                                 else LATEST)
        info = {"name": "handright", "version": __version__}
        if self.protocol_version >= "2025-06-18":
            info["title"] = "Handright"
        return {"protocolVersion": self.protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": info,
                "instructions": INSTRUCTIONS}

    def call_tool(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise RpcError(INVALID_PARAMS, "tools/call needs a tool name")
        tool = self.tools().get(name)
        if tool is None:
            known = ", ".join(self.tools())
            reason = self._unavailable.get(name)
            raise RpcError(INVALID_PARAMS, "unknown tool: {}{}".format(
                name, " (unavailable: {})".format(reason) if reason
                else " (available: {})".format(known)))
        meta = params.get("_meta")
        token = meta.get("progressToken") if isinstance(meta, dict) \
            else None
        ctx = Context(self.notify, token)
        api = _api()
        try:
            args = validate(params.get("arguments"), tool.schema)
            with contextlib.redirect_stdout(sys.stderr):
                content, data = tool.handler(args, ctx)
        except RpcError:
            raise
        except ArgumentError as e:
            return self._tool_error(e, e.hint or "see the inputSchema of "
                                    "{} (tools/list)".format(name))
        except (ToolError, api.OptionError, api.SetupError) as e:
            return self._tool_error(e, getattr(e, "hint", None))
        except Exception as e:
            _log("tool {} failed: {}".format(name, traceback.format_exc()))
            return self._tool_error(e, api.hint_for(e))
        result: Dict[str, Any] = {"content": content, "isError": False}
        if self.protocol_version >= "2025-06-18" and isinstance(data, dict):
            result["structuredContent"] = json.loads(json.dumps(
                data, ensure_ascii=False, default=str))
        return result

    def _tool_error(self, exc: BaseException, hint: Optional[str]
                    ) -> Dict[str, Any]:
        data = {"ok": False, "error": str(exc) or type(exc).__name__,
                "type": type(exc).__name__}
        if hint:
            data["hint"] = hint
        result: Dict[str, Any] = {"content": [_text(data)], "isError": True}
        if self.protocol_version >= "2025-06-18":
            result["structuredContent"] = data
        return result


def _error(msg_id, code: int, message: str, data: Any = None
           ) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def serve(stdin=None, stdout=None) -> int:
    """Read JSON-RPC messages line by line until EOF."""
    stdin = stdin if stdin is not None else sys.stdin.buffer
    stdout = stdout if stdout is not None else sys.stdout.buffer

    def send(obj) -> None:
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"),
                          default=str)
        stdout.write(line.encode("utf-8") + b"\n")
        stdout.flush()

    server = Server(notify=send)
    _log("ready (protocol {})".format(", ".join(PROTOCOL_VERSIONS)))
    while True:
        raw = stdin.readline()
        if not raw:
            break
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError:
                send(_error(None, PARSE_ERROR, "invalid UTF-8"))
                continue
        raw = raw.strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except ValueError as e:
            send(_error(None, PARSE_ERROR, "parse error: {}".format(e)))
            continue
        reply = server.handle(message)
        if reply is not None:
            send(reply)
    return 0


def _protocol_stream():
    """A private copy of stdout for the protocol; file descriptor 1 then
    points at stderr, so prints of libraries, C code and worker processes
    land in the log instead of the JSON-RPC stream."""
    sys.stdout.flush()
    try:
        fd = os.dup(1)
        os.dup2(2, 1)
    except OSError:  # pragma: no cover - no real descriptors
        out = sys.stdout.buffer
        sys.stdout = sys.stderr
        return out
    sys.stdout = sys.stderr
    return os.fdopen(fd, "wb", buffering=0)


def main(argv=None) -> int:
    """Entry point of ``python -m handright mcp``."""
    out = _protocol_stream()
    try:
        return serve(sys.stdin.buffer, out)
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
