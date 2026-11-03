# coding: utf-8
"""The ``handright`` command line (also ``python -m handright``).

``render`` is the default subcommand, so all of these work::

    handright "床前明月光，疑是地上霜。" -o out/
    handright -f essay.txt -o out/ --pdf --paper manuscript-400
    echo 文本 | handright - -o out/ --effect scan --json

Agents: run ``handright schema`` once (every option, preset and Template
parameter as JSON), then render with ``--json`` to get one JSON object on
stdout (``"ok": true``, page paths, the seed to reproduce, warnings); logs
go to stderr. Errors print ``{"ok": false, "error", "hint"}`` with exit
code 2 for usage errors and 1 for runtime errors. ``--preview`` adds a
small JPEG of page 1 and a 100 % crop of the writing to look at.
``--json`` and ``-q`` may come before or after the command; a lone word
that looks like a command (``handright font``) is an error, not text
(``handright render font`` writes it). ``handright help [COMMAND]``.

Defaults are chosen for documents that must pass as real: ``--effect
auto`` is ``print-scan`` (printed paper, written in pen, flatbed-scanned;
none on a ``--background`` photo) and ``--format auto`` saves JPEG after a
JPEG capture. ``--effect none`` gives the clean digital page.
"""
import argparse
import contextlib
import json
import os
import re
import shlex
import sys
from typing import Any, Dict, List, Optional, Sequence

__all__ = ("main", "build_parser", "schema")

COMMANDS = ("render", "fonts", "papers", "styles", "inks", "pens", "effects",
            "schema", "doctor", "mcp", "gui", "hand")
_PDF_AUTO = "\x00auto"
_FORMATS = ("auto", "png", "jpg", "jpeg", "webp")

# render options routed to api.write() keywords when given with --set
_WRITE_KEYS = {"font": "font", "font_size": "font_size",
               "fallback_fonts": "fallback_fonts", "style": "style",
               "ink": "ink", "fill": "ink", "pen": "pen", "layout": "layout",
               "vertical": "vertical", "hand": "hand", "persona": "persona",
               "typo_rate": "typo_rate", "dpi": "dpi",
               "background": "background"}

EXAMPLES = """\
examples:
  handright "床前明月光，疑是地上霜。" -o out/       # scanned page (JPEG)
  handright -f essay.txt -o out/ --pdf --paper manuscript-400 --style neat
  echo 文本 | handright - -o out/ --effect phone --json --preview
  handright "你好" -o out/ --effect none          # clean digital page
  handright "你好" --set slant=0.1 --set grid_cell=[90,90] --paper grid
  handright "你好" -o out/ --hand ~/my-hand       # personal handwriting
  handright schema          # every option as JSON, for agents
  handright fonts           # installed Chinese fonts, best first
  handright hand --help     # learn the user's own handwriting
  handright doctor          # check the installation
"""


class UsageError(Exception):
    """Bad command line (exit code 2)."""

    def __init__(self, message: str, hint: Optional[str] = None) -> None:
        super().__init__(message)
        self.hint = hint


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise UsageError(message, "run '{} --help' for usage".format(
            self.prog))


# -- output helpers -----------------------------------------------------------
@contextlib.contextmanager
def _quiet_stdout():
    """Send stray output to stderr: stdout carries only our output (one
    JSON object, or the file paths). File descriptor 1 is pointed at
    stderr too, for C code and worker processes (``--jobs``)."""
    saved = devnull = None
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        pass
    try:
        saved = os.dup(1)
        try:
            os.fstat(2)
            os.dup2(2, 1)
        except OSError:  # no stderr either
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
    except OSError:  # no real descriptor 1
        if saved is not None:
            os.close(saved)
        saved = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if saved is not None:
            for stream in (sys.__stdout__, sys.stderr):  # still to stderr
                try:
                    stream.flush()
                except (AttributeError, OSError, ValueError):
                    pass
            os.dup2(saved, 1)
            os.close(saved)
        if devnull is not None:
            os.close(devnull)


def _write_stdout(text: str) -> None:
    sys.stdout.flush()
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8"))
        buffer.flush()
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def _emit_json(obj: Dict[str, Any], pretty: bool = False) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2 if pretty else None,
                      separators=None if pretty else (",", ":"),
                      default=str)
    _write_stdout(text + "\n")


def _log(args, message: str) -> None:
    if not getattr(args, "quiet", False):
        print(message, file=sys.stderr, flush=True)


def _ok(data: Dict[str, Any]) -> Dict[str, Any]:
    out = {"ok": True}
    out.update(data)
    return out


# -- argument helpers ---------------------------------------------------------
def _parse_value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def _key_values(items: Optional[Sequence[str]], flag: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or not key:
            raise UsageError("{} expects KEY=VALUE, got {!r}".format(
                flag, item), "e.g. {} slant=0.1".format(flag))
        out[key] = _parse_value(value.strip())
    return out


def _seed(text: str):
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        return text


def _decode(data: bytes, what: str) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UsageError("{} is neither UTF-8 nor GB18030 text".format(what),
                     "save it as UTF-8")


def _read_stdin() -> str:
    stream = getattr(sys.stdin, "buffer", None)
    if stream is not None:
        return _decode(stream.read(), "stdin")
    return sys.stdin.read()


def _read_text(args) -> str:
    words = list(args.text or ())
    if args.file and words:
        raise UsageError("give the text either as arguments or with -f, "
                         "not both")
    if args.file:
        if args.file == "-":
            return _read_stdin()
        try:
            with open(args.file, "rb") as f:
                return _decode(f.read(), args.file)
        except OSError as e:
            raise UsageError("can not read {}: {}".format(
                args.file, e.strerror or e)) from None
    if words == ["-"]:
        return _read_stdin()
    if not words:
        raise UsageError("no text to write",
                         "pass the text as an argument, -f FILE, or '-' to "
                         "read stdin")
    # a shell passes "a\nb" in double quotes as a backslash and an n:
    # an argument means a line break by it (files and stdin are verbatim)
    return " ".join(_read_stdin() if w == "-" else _unescape(w)
                    for w in words)


def _unescape(text: str) -> str:
    """``\\n`` and ``\\t`` typed in a TEXT argument as line break / tab
    (``\\\\n`` keeps a literal backslash-n)."""
    return re.sub(r"\\(\\|n|t)", lambda m: {"n": "\n", "t": "\t"}.get(
        m.group(1), "\\"), text)


def _fix_pdf_flag(argv: List[str]) -> List[str]:
    """``--pdf`` takes an optional path: keep a following word that is not
    a ``.pdf`` path as text instead of swallowing it."""
    out = []
    for i, token in enumerate(argv):
        if token == "--":
            out.extend(argv[i:])
            break
        if token == "--pdf":
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            if nxt is None or nxt.startswith("-") or \
                    not nxt.lower().endswith(".pdf"):
                out.append("--pdf=" + _PDF_AUTO)
                continue
        out.append(token)
    return out


# -- parser -------------------------------------------------------------------
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true",
                   help="print one JSON object to stdout (logs go to "
                        "stderr)")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="no progress or log messages on stderr")


def _add_render_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("text", nargs="*", metavar="TEXT",
                   help="text to write (several words are joined with "
                        "spaces; \\n in it breaks the line); '-' reads "
                        "stdin")
    p.add_argument("-o", "--out", default="handwriting",
                   help="output directory (page001.jpg...), file name or "
                        "pattern such as out/p{n:02d}.png; a .pdf name "
                        "writes only a PDF (default: handwriting/)")
    p.add_argument("-f", "--file", help="read the text from a UTF-8 file "
                   "('-' for stdin)")
    p.add_argument("--font", help="font file (.ttf/.otf/.ttc, a .ttc face "
                   "as path#index), installed family name or fetchable "
                   "key (default: best handwriting font found; "
                   "$HANDRIGHT_FONT wins)")
    p.add_argument("--font-size", type=int, metavar="PX",
                   help="font size in pixels (default: fits the paper)")
    p.add_argument("--fallback-font", action="append", metavar="FONT",
                   help="font for characters the main font lacks "
                        "(repeatable; default: chosen automatically)")
    p.add_argument("--paper", default="lined",
                   help="paper kind: none, blank, lined, lined-margin, "
                        "letter, grid, tianzige, mizige, manuscript-300/"
                        "400/500, dotted, english, cornell (default: "
                        "lined; 'handright papers' describes them)")
    p.add_argument("--size", default="A4",
                   help="A4, A5, B5, 16K, Letter, Legal or WxH in mm "
                        "(default: A4)")
    p.add_argument("--dpi", type=float, default=300,
                   help="resolution (default: 300; 150 is 4x faster)")
    p.add_argument("--orientation", choices=("portrait", "landscape"),
                   default="portrait")
    p.add_argument("--background", metavar="IMAGE",
                   help="your own page image instead of generated paper")
    p.add_argument("--paper-opt", action="append", metavar="KEY=VALUE",
                   help="extra paper option: edge=torn, fold=half, "
                        "color=cream, texture=0.5... (repeatable)")
    p.add_argument("--style", default="casual",
                   help="neat, casual, messy, rushed, default (default: "
                        "casual)")
    p.add_argument("--ink", default="blue-black",
                   help="ink name ('handright inks') or a colour such as "
                        "'#223355' (default: blue-black)")
    p.add_argument("--pen", default="ballpoint",
                   help="ballpoint, gel, fountain, pencil, font (default: "
                        "ballpoint)")
    p.add_argument("--effect", default="auto",
                   help="how the page reached the reader: auto (default: "
                        "print-scan, i.e. printed paper written in pen and "
                        "flatbed-scanned; none with --background), scan, "
                        "scan-app, phone, phone-wechat, photocopy, fax, "
                        "mfp-pdf... or none for a clean digital page "
                        "('handright effects')")
    p.add_argument("--effect-strength", type=float, default=1.0,
                   help="0 subtle .. 1 calibrated .. 2 heavy (default: 1)")
    p.add_argument("--effect-opt", action="append", metavar="KEY=VALUE",
                   help="override one effect parameter (repeatable)")
    p.add_argument("--augraphy", metavar="NAME[,NAME...]",
                   help="add Augraphy augmentations to the effect, e.g. "
                        "InkBleed,DirtyDrum (each in Augraphy's own phase; "
                        "needs the augraphy package); 'default' runs its "
                        "default pipeline, or use --effect augraphy")
    p.add_argument("--seed", type=_seed,
                   help="integer or string; the same seed and options give "
                        "the same pages (default: random, reported back)")
    p.add_argument("--layout", choices=("flow", "grid"),
                   help="flow or grid (default: from the paper)")
    p.add_argument("--vertical", action="store_true",
                   help="vertical right-to-left columns (竖排)")
    p.add_argument("--hand", metavar="DIR",
                   help="personal handwriting profile ('handright hand "
                        "init'); its glyphs are used first")
    p.add_argument("--persona", help="any name; gives the writer stable "
                   "personal quirks")
    p.add_argument("--typo-rate", type=float, default=0.0, metavar="P",
                   help="chance per character of a crossed-out slip, "
                        "0.005-0.02 looks natural (default: 0)")
    p.add_argument("--jobs", type=int, default=1, metavar="N",
                   help="render pages in N processes, 0 = all CPUs "
                        "(default: 1)")
    p.add_argument("--format", default="auto", choices=_FORMATS,
                   help="image format; auto (default) is jpg after a JPEG "
                        "capture (scan, phone...) and png otherwise")
    p.add_argument("--pdf", nargs="?", const=True, default=False,
                   metavar="PATH",
                   help="also write a PDF (default name: handwriting.pdf "
                        "next to the pages)")
    p.add_argument("--preview", action="store_true",
                   help="also write a small JPEG of page 1 and a 100%% "
                        "crop of the writing to a temp folder (paths in "
                        "the output) to look at the result")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   dest="set_",
                   help="any Template parameter, value parsed as JSON when "
                        "possible: --set slant=0.1 --set "
                        "grid_cell=[90,90] (repeatable; 'handright schema' "
                        "lists them)")
    _common(p)


def build_parser() -> argparse.ArgumentParser:
    from handright import __version__
    parser = _Parser(
        prog="handright",
        description="Turn text into realistic Chinese handwriting pages. "
                    "'render' is the default command: handright TEXT -o "
                    "DIR.",
        epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-V", "--version", action="version",
                        version="handright {}".format(__version__))
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("render", help="write text as handwriting (default)",
                       description="Write text as handwriting pages.",
                       epilog=EXAMPLES,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_render_options(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("fonts", help="list installed Chinese fonts or "
                       "download a free handwriting font")
    p.add_argument("--all", action="store_true",
                   help="include fonts without Chinese glyphs")
    p.add_argument("--fetch", metavar="NAME",
                   help="download a free font: lxgw-wenkai, ma-shan-zheng, "
                        "zhi-mang-xing, long-cang, liu-jian-mao-cao")
    p.add_argument("--force", action="store_true",
                   help="with --fetch: download again")
    p.add_argument("--refresh", action="store_true",
                   help="rescan font directories")
    _common(p)
    p.set_defaults(func=cmd_fonts)

    for name, helptext, func in (
            ("papers", "list paper kinds", cmd_papers),
            ("styles", "list handwriting styles", cmd_styles),
            ("inks", "list named inks", cmd_inks),
            ("pens", "list pens", cmd_pens),
            ("effects", "list scan/photo effect presets", cmd_effects)):
        p = sub.add_parser(name, help=helptext)
        _common(p)
        p.set_defaults(func=func)

    p = sub.add_parser("schema", help="every option, preset and Template "
                       "parameter as JSON (for agents)")
    _common(p)
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("doctor", help="check fonts, optional modules and "
                       "a test render")
    _common(p)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("mcp", help="run the MCP server on stdio "
                       "(claude mcp add handright -- python -m handright "
                       "mcp)")
    p.set_defaults(func=cmd_mcp, json=False, quiet=True)

    p = sub.add_parser("gui", help="open the local web interface")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0,
                   help="0 picks a free port")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open a browser window")
    _common(p)
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("hand", help="personal handwriting: init, sheet, "
                       "ingest, segment, label, plan... ('handright hand "
                       "--help')", add_help=False)
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_hand, json=False, quiet=False)
    return parser


# -- commands -----------------------------------------------------------------
def _progress(args):
    if getattr(args, "quiet", False) or not sys.stderr.isatty():
        return None

    def show(done: int, total: int) -> None:
        end = "\n" if done >= total else ""
        print("\rhandright: page {}/{}".format(done, total), end=end,
              file=sys.stderr, flush=True)
    return show


def render_kwargs(args) -> Dict[str, Any]:
    """api.write() keywords from parsed render arguments."""
    kwargs: Dict[str, Any] = {
        "font": args.font, "font_size": args.font_size,
        "fallback_fonts": args.fallback_font, "paper": args.paper,
        "size": args.size, "dpi": args.dpi, "orientation": args.orientation,
        "background": args.background, "style": args.style, "ink": args.ink,
        "pen": args.pen, "effect": args.effect,
        "effect_strength": args.effect_strength, "seed": args.seed,
        "layout": args.layout, "vertical": args.vertical, "hand": args.hand,
        "persona": args.persona, "typo_rate": args.typo_rate,
        "jobs": args.jobs,
    }
    paper_opts = _key_values(args.paper_opt, "--paper-opt")
    if paper_opts:
        kwargs["paper_options"] = paper_opts
    effect_opts = _key_values(args.effect_opt, "--effect-opt")
    augraphy = getattr(args, "augraphy", None)
    if augraphy:
        names = [n.strip() for n in augraphy.split(",") if n.strip()]
        effect_opts["augraphy"] = "default" if names == ["default"] \
            else names
    if effect_opts:
        kwargs["effect_options"] = effect_opts
    for key, value in _key_values(args.set_, "--set").items():
        if key in _WRITE_KEYS:
            kwargs[_WRITE_KEYS[key]] = value
        else:
            kwargs[key] = value
    return kwargs


def cmd_render(args) -> int:
    from handright import api
    text = _read_text(args)
    pdf = args.pdf
    if pdf == _PDF_AUTO:
        pdf = True
    kwargs = render_kwargs(args)
    progress = _progress(args)
    if progress is not None:
        kwargs["progress"] = progress
    fmt = "jpg" if args.format == "jpeg" else args.format
    with _quiet_stdout():
        result = api.write_files(text, out=args.out, fmt=fmt, pdf=pdf,
                                 preview=args.preview, **kwargs)
    if args.json:
        _emit_json(_ok(result))
    else:
        for path in result["pages"]:
            _write_stdout(path + "\n")
        if result["pdf"]:
            _write_stdout(result["pdf"] + "\n")
        if result.get("preview"):
            _log(args, "handright: preview {}, detail {}".format(
                result["preview"]["page"], result["preview"]["detail"]))
    for message in result["warnings"]:
        _log(args, "handright: warning: " + message)
    where = (os.path.dirname(result["pages"][0]) if result["pages"]
             else result["pdf"])
    _log(args, "handright: {} page(s) -> {} (seed {}, font {}, paper {}{}, "
               "{:.1f}s)".format(
                   result["page_count"], where, result["seed"],
                   result.get("font_name") or result["font"],
                   result["paper"],
                   ", effect " + result["effect"] if result["effect"]
                   else "", result["elapsed_s"]))
    return 0


def cmd_fonts(args) -> int:
    from handright import api, fontfinder
    if args.fetch:
        def progress(done: int, total: Optional[int]) -> None:
            if args.quiet or not sys.stderr.isatty():
                return
            mb = done / 1048576.0
            text = ("{:.1f}/{:.1f} MB".format(mb, total / 1048576.0)
                    if total else "{:.1f} MB".format(mb))
            print("\rhandright: downloading " + text, end="",
                  file=sys.stderr, flush=True)
        try:
            key = fontfinder._fetch_key(args.fetch)
        except Exception as e:
            raise api.OptionError(str(e), "fetchable fonts: {}".format(
                ", ".join(fontfinder.FETCHABLE))) from None
        path = fontfinder.fetch_font(key, force=args.force,
                                     progress=progress)
        if not args.quiet and sys.stderr.isatty():
            print(file=sys.stderr)
        api.options(refresh=True)
        if args.json:
            _emit_json(_ok({"fetched": key, "path": path,
                            "name": fontfinder.FETCHABLE[key]["name"]}))
        else:
            _write_stdout(path + "\n")
            _log(args, "handright: use it with --font {!r} (or set "
                       "HANDRIGHT_FONT)".format(path))
        return 0
    if args.refresh:
        fontfinder.find_fonts(refresh=True)
    if args.all:
        default = None
        try:
            d = fontfinder.default_font_info()
            default = (d.path, d.index)
        except Exception:
            pass
        fonts = [{"name": f.name, "style": f.style, "path": f.path,
                  "index": f.index, "use": api._font_use(f.name, f.style),
                  "cjk": f.cjk,
                  "handwriting": f.handwriting, "simplified": f.simplified,
                  "source": f.source,
                  "default": default == (f.path, f.index)}
                 for f in fontfinder.rank_fonts(fontfinder.find_fonts())]
        api._unique_uses(fonts)
    else:
        fonts = api.options(refresh=args.refresh)["fonts"]
    if args.json:
        _emit_json(_ok({"fonts": fonts,
                        "fetchable": api.options()["fetchable_fonts"]}))
        return 0
    if not fonts:
        print("no Chinese fonts found; run 'handright fonts --fetch "
              "lxgw-wenkai' or set HANDRIGHT_FONT", file=sys.stderr)
        return 1
    for f in fonts:
        mark = "*" if f.get("default") else " "
        tags = []
        if f.get("handwriting"):
            tags.append("handwriting")
        if f.get("simplified"):
            tags.append("简")
        name = "{} {}".format(f["name"], f["style"]).strip()
        path = f["path"] if not f["index"] else "{}#{}".format(f["path"],
                                                              f["index"])
        _write_stdout("{} {:<28} {:<18} {}\n".format(mark, name,
                                                     ",".join(tags), path))
    _log(args, "* = default font. Free handwriting fonts: handright fonts "
               "--fetch lxgw-wenkai")
    return 0


def _list(args, key: str, rows: List[Dict[str, Any]], extra=None) -> int:
    if args.json:
        data = {key: rows}
        data.update(extra or {})
        _emit_json(_ok(data))
        return 0
    for row in rows:
        name = row.get("name") or row.get("kind")
        desc = row.get("description") or ""
        zh = row.get("name_zh") or row.get("description_zh")
        line = "{:<16} {}".format(name, desc)
        if zh and row.get("name_zh"):
            line = "{:<16} {}  {}".format(name, zh, desc)
        _write_stdout(line.rstrip() + "\n")
    return 0


def cmd_papers(args) -> int:
    from handright import api
    rows = [dict(r, name=r.get("kind")) for r in api.options()["papers"]]
    return _list(args, "papers", rows, {"sizes": api.options()["sizes"]})


def cmd_styles(args) -> int:
    from handright import api
    return _list(args, "styles", api.options()["styles"])


def cmd_inks(args) -> int:
    from handright import api
    inks = api.options()["inks"]
    rows = [{"name": k, "rgb": v,
             "description": "#{:02x}{:02x}{:02x}".format(*v[:3])}
            for k, v in inks.items()]
    return _list(args, "inks", rows)


def cmd_pens(args) -> int:
    from handright import api
    return _list(args, "pens", api.options()["pens"])


def cmd_effects(args) -> int:
    from handright import api
    fx = api._effects_module()
    rows = [dict(e) for e in api._EFFECT_CHOICES] + \
        api._effect_presets(fx, details=args.json)
    extra = {}
    if args.json and hasattr(fx, "describe"):
        described = fx.describe()
        extra = {"parameters": described.get("params", {}),
                 "usage": described.get("usage"),
                 "strength": described.get("strength")}
    return _list(args, "effects", rows, extra)


def _action_info(action: argparse.Action) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "dest": action.dest if action.dest != "set_" else "set",
        "help": action.help,
    }
    if action.option_strings:
        info["flag"] = max(action.option_strings, key=len)
        if len(action.option_strings) > 1:
            info["aliases"] = [s for s in action.option_strings
                               if s != info["flag"]]
    else:
        info["positional"] = True
    if isinstance(action, (argparse._StoreTrueAction,
                           argparse._StoreFalseAction)):
        info["type"] = "flag"
    elif isinstance(action, argparse._AppendAction):
        info["type"] = "string"
        info["repeatable"] = True
    else:
        t = action.type
        info["type"] = {int: "integer", float: "number"}.get(
            t, "string" if t is None or t is str else getattr(
                t, "__name__", "string"))
        if t is _seed:
            info["type"] = "integer|string"
    if action.choices:
        info["choices"] = list(action.choices)
    if action.default not in (None, argparse.SUPPRESS) and not isinstance(
            action, (argparse._StoreTrueAction, argparse._AppendAction)):
        info["default"] = action.default
    if action.nargs is not None and action.nargs not in (0, None):
        info["nargs"] = action.nargs
    if action.dest == "pdf":
        info["type"] = "flag or path"
    return info


def _subparsers(parser: argparse.ArgumentParser
                ) -> Dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _command_helps(parser: argparse.ArgumentParser) -> Dict[str, str]:
    """``{command: one-line help}``."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return {c.dest: c.help for c in action._choices_actions}
    return {}


#: Typical agent tasks and the command for each (``handright schema``).
RECIPES = {
    "scanned handwritten page (default)":
        'handright "TEXT" -o out/ --json',
    "phone photo of the page": 'handright "TEXT" -o out/ --effect phone '
                               "--json",
    "sent over WeChat": 'handright "TEXT" -o out/ --effect phone-wechat '
                        "--json",
    "scanner-app homework (CamScanner look)":
        'handright "TEXT" -o out/ --effect scan-app --json',
    "one PDF of all pages": "handright -f essay.txt -o out/ --pdf --json "
                            "(or -o essay.pdf for the PDF alone)",
    "clean digital page, no scan": 'handright "TEXT" -o out/ --effect none '
                                   "--json",
    "Chinese essay paper (作文纸)": "handright -f essay.txt -o out/ --paper "
                                  "manuscript-400 --style neat --json",
    "look at the result": "add --preview: preview.page (page 1, small) and "
                          "preview.detail (100 % crop) are image paths",
    "reproduce exactly": "pass the reported seed back with --seed",
    "user's own handwriting": "handright hand init DIR; handright hand "
                              "sheet DIR --chars auto -o sheet.pdf; (user "
                              "prints, writes, photographs) handright hand "
                              "ingest DIR photo.jpg; then render with "
                              "--hand DIR",
    "handwriting from an existing photo": "handright hand segment "
                                          "photo.jpg --work-dir seg; look "
                                          "at seg/contact.png; handright "
                                          "hand label DIR --session seg "
                                          "--line L1=TEXT",
}


def _hand_commands() -> Dict[str, Any]:
    """``{command: {help, usage}}`` of ``handright hand``."""
    try:
        parser = _hand_cli().build_parser(prog="handright hand")
    except Exception as e:  # pragma: no cover - optional modules missing
        return {"error": "{}: {}".format(type(e).__name__, e)}
    out = {}
    for name, sub in _subparsers(parser).items():
        usage = " ".join(sub.format_usage().split())
        out[name] = {"help": sub.description,
                     "usage": usage.replace("usage: ", "", 1)}
    return out


def schema() -> Dict[str, Any]:
    """Machine-readable description of the CLI and the rendering options."""
    from handright import __version__, api
    parser = build_parser()
    subs = _subparsers(parser)
    commands: Dict[str, Any] = {}
    helps = _command_helps(parser)
    for name, p in subs.items():
        commands[name] = {
            "help": helps.get(name),
            "options": [_action_info(a) for a in p._actions
                        if not isinstance(a, argparse._HelpAction)
                        and a.dest != "rest"],
        }
    render_options = commands["render"]["options"]
    commands["render"]["options"] = "see render_options"
    commands["hand"] = {"help": helps.get("hand"),
                        "commands": _hand_commands(),
                        "note": "every hand command takes --json"}
    opts = api.options()
    fonts = opts["fonts"]
    return {
        "name": "handright",
        "version": __version__,
        "summary": "Text to realistic Chinese handwriting pages (paper, "
                   "pen, scan/photo); learns a user's own handwriting.",
        "usage": [
            'handright "TEXT" -o out/ --json',
            "handright -f essay.txt -o out/ --pdf --json",
            "echo TEXT | handright - -o out/ --effect phone --json",
        ],
        "defaults": dict(api.DEFAULTS),
        "default_choices": {
            "effect": "auto = print-scan: a printed template written on "
                      "in pen and flatbed-scanned, since real handwritten "
                      "documents arrive as captures; none with "
                      "--background (already a photo/scan). Use "
                      "--effect none for a clean digital page.",
            "format": "auto = jpg after a JPEG capture (scan, phone, "
                      "scan-app...), png otherwise (none, fax, *-bw)",
        },
        "recipes": RECIPES,
        "default_command": "render",
        "global_flags": "--json and -q go before or after the command; "
                        "a lone command-like word (font, help...) is not "
                        "rendered: use 'handright render WORD'",
        "commands": commands,
        "render_options": render_options,
        "output": {
            "ok": "true on success",
            "pages": "absolute paths of the page images",
            "pdf": "absolute PDF path or null",
            "page_count": "number of pages",
            "format": "image format written (jpg/png...)",
            "seed": "pass back with --seed to reproduce exactly",
            "font": "font file used (font_name: its family)",
            "effect": "capture applied (print-scan by default) or null",
            "warnings": "e.g. characters drawn with a fallback font, or "
                        "not in the --hand profile",
            "hand_coverage": "with --hand: own_share (from the user's "
                             "glyphs), font_chars (drawn with the font)",
            "preview": "with --preview: page, detail (image paths)",
            "settings": "every resolved option",
            "timing": "seconds per stage",
            "error": "on failure (ok false): message; hint: how to fix",
        },
        "exit_codes": {"0": "success", "1": "runtime error",
                       "2": "usage error (bad option or value)"},
        "presets": {
            "papers": [p["kind"] for p in opts["papers"]],
            "sizes": opts["sizes"],
            "styles": opts["styles"],
            "inks": opts["inks"],
            "pens": opts["pens"],
            "effects": opts["effects"],
            "fetchable_fonts": opts["fetchable_fonts"],
        },
        "fonts": [{"use": f.get("use") or f["name"], "style": f["style"],
                   "handwriting": f["handwriting"],
                   "default": f["default"]} for f in fonts[:20]],
        "fonts_total": len(fonts),
        "fonts_more": "handright fonts --json lists all, with paths",
        "default_font": opts["default_font"],
        "template_parameters": opts["template_parameters"],
        "set_syntax": "--set KEY=VALUE for any template parameter; VALUE "
                      "is JSON when it parses (0.1, true, [90,90], null), "
                      "else a string",
        "python": "from handright import api; api.write_files(text, "
                  "out='out/', paper='lined', preview=True)",
        "mcp": "claude mcp add handright -- {} -m handright mcp".format(
            sys.executable or "python"),
        "environment": {
            "HANDRIGHT_FONT": "font file or family used by default",
            "HANDRIGHT_FONT_DIRS": "extra font directories",
            "HANDRIGHT_DATA_DIR": "where fetched fonts are stored",
            "HANDRIGHT_CACHE_DIR": "font scan cache",
            "HANDRIGHT_OUTPUT_DIR": "MCP server: base folder for pages",
        },
    }


def cmd_schema(args) -> int:
    _emit_json(schema(), pretty=not args.json)
    return 0


def cmd_doctor(args) -> int:
    from handright import api
    with _quiet_stdout():
        report = api.doctor()
    if args.json:
        _emit_json(report)
        return 0 if report["ok"] else 1
    v = report["versions"]
    lines = ["handright {}  (Python {}, Pillow {}, numpy {})".format(
        v.get("handright"), v.get("python"), v.get("Pillow"), v.get("numpy")),
        "augraphy  {}".format(v.get("augraphy") or "not installed (optional:"
                              " only the augraphy effect uses it)"),
        "opencv    {}".format(v.get("cv2") or "MISSING")]
    font = report["default_font"]
    if font.get("found"):
        lines.append("font      {} ({}){}".format(
            font["name"], font["path"],
            "" if font.get("handwriting") else "  [not handwriting]"))
    else:
        lines.append("font      NONE: {}".format(font.get("error", "")))
    bad = [k for k, m in report["modules"].items() if not m["ok"]]
    lines.append("modules   {}".format(
        "all ok" if not bad else "unavailable: " + ", ".join(bad)))
    render = report["render_test"]
    lines.append("render    {}".format(
        "ok ({}s)".format(render.get("elapsed_s")) if render.get("ok")
        else "FAILED " + str(render.get("error", ""))))
    for s in report["suggestions"]:
        lines.append("-> " + s)
    _write_stdout("\n".join(lines) + "\n")
    return 0 if report["ok"] else 1


def cmd_mcp(args) -> int:
    from handright import mcp_server
    return mcp_server.main()


def cmd_gui(args) -> int:
    from handright import api
    try:
        from handright import gui
    except ImportError as e:
        raise api.SetupError("the GUI is not available in this install "
                             "({})".format(e),
                             "use the command line or the MCP server")
    argv = ["--host", args.host, "--port", str(args.port)]
    if args.no_browser:
        argv.append("--no-browser")
    if hasattr(gui, "main"):
        return int(gui.main(argv) or 0)
    if hasattr(gui, "serve"):
        gui.serve(host=args.host, port=args.port,
                  open_browser=not args.no_browser)
        return 0
    raise api.SetupError("handright.gui has no main() or serve()")


def _hand_cli():
    from handright.hand import cli as hand_cli
    return hand_cli


def cmd_hand(args) -> int:
    return _run_hand(list(args.rest or ()), "--json" in (args.rest or ()))


def _hand_prog() -> str:
    """How the user ran us, so suggested commands work as typed."""
    name = os.path.basename(sys.argv[0] if sys.argv else "")
    if name.lower() in ("handright", "handright.exe", "handright-script.py"):
        return "handright hand"
    python = sys.executable or "python"
    if os.name != "nt":
        python = shlex.quote(python)
    return "{} -m handright hand".format(python)


def _run_hand(argv: List[str], json_mode: bool = False) -> int:
    """``handright hand ...``: the commands of :mod:`handright.hand.cli`."""
    from handright import api
    try:
        hand_cli = _hand_cli()
    except ImportError as e:
        raise api.SetupError(
            "the personal handwriting commands are unavailable "
            "(handright.hand.cli: {})".format(e),
            "use the Python API in handright.hand, or the MCP hand_* "
            "tools") from None
    prog = _hand_prog()
    parser = hand_cli.build_parser(prog=prog)
    if not [a for a in argv if a != "--json"]:  # no command given
        if json_mode:
            commands = {name: sub.description for name, sub in
                        _subparsers(parser).items()}
            _emit_json({"ok": False, "command": "hand",
                        "error": "missing command",
                        "hint": "run '{} COMMAND --json'; start with "
                                "'{} init DIR'".format(prog, prog),
                        "commands": commands, "exit_code": 2})
        else:
            parser.print_help(sys.stderr)
        return 2
    saved = getattr(hand_cli, "_ARGV", None)
    if hasattr(hand_cli, "_ARGV"):  # its usage errors answer in JSON too
        hand_cli._ARGV = list(argv)
    try:
        try:
            args = parser.parse_args(argv)
        except SystemExit as e:  # --help, or a usage error it printed
            return e.code if isinstance(e.code, int) else (
                0 if e.code is None else 2)
        return int(hand_cli.run(args) or 0)
    finally:
        if hasattr(hand_cli, "_ARGV"):
            hand_cli._ARGV = saved


# -- entry point --------------------------------------------------------------
def _wants_json(argv: Sequence[str]) -> bool:
    for token in argv:
        if token == "--":
            return False
        if token == "--json":
            return True
    return False


def _fail(json_mode: bool, exc: BaseException, code: int,
          hint: Optional[str] = None) -> int:
    message = str(exc) or type(exc).__name__
    if hint is None:
        from handright import api
        hint = api.hint_for(exc)
    if json_mode:
        _emit_json({"ok": False, "error": message, "hint": hint,
                    "type": type(exc).__name__, "exit_code": code})
    else:
        print("handright: error: {}".format(message), file=sys.stderr)
        if hint:
            print("handright: hint: {}".format(hint), file=sys.stderr)
    return code


_GLOBAL_FLAGS = ("--json", "-q", "--quiet")
_TOP_FLAGS = ("-h", "--help", "-V", "--version")


def _help(topic: Sequence[str], json_mode: bool) -> int:
    """``handright help [COMMAND]``."""
    parser = build_parser()
    subs = _subparsers(parser)
    name = topic[0] if topic else None
    if json_mode:
        _emit_json(_ok({
            "commands": _command_helps(parser), "default_command": "render",
            "hint": "'handright schema' prints every option as JSON; "
                    "'handright COMMAND --help' explains one command"}))
        return 0
    if name == "hand":
        return _run_hand(["--help"])
    if name in subs:
        subs[name].print_help()
    else:
        parser.print_help()
    return 0


def _check_command_typo(words: Sequence[str]) -> None:
    """A lone word like ``font`` or ``help`` is a guessed command, not
    the text to write."""
    if len(words) != 1 or not re.match(r"^[A-Za-z][A-Za-z-]*$", words[0]):
        return
    import difflib
    word = words[0]
    close = difflib.get_close_matches(word.lower(), COMMANDS + ("help",),
                                      n=1, cutoff=0.75)
    if close:
        raise UsageError(
            "{!r} is not a command (did you mean '{}'?)".format(
                word, close[0]),
            "commands: {}; to write the word itself use 'handright render "
            "{}'".format(", ".join(COMMANDS), word))


def _unrecognized(parser: argparse.ArgumentParser, command: str,
                  extra: Sequence[str]) -> UsageError:
    import difflib
    sub = _subparsers(parser).get(command)
    flags = [s for a in (sub._actions if sub else ())
             for s in a.option_strings if s.startswith("--")]
    message = "unrecognized arguments: {}".format(" ".join(extra))
    for token in extra:
        if token.startswith("-"):
            close = difflib.get_close_matches(token.split("=", 1)[0], flags,
                                              n=1, cutoff=0.6)
            if close:
                message += " (did you mean {}?)".format(close[0])
            break
    hint = "run 'handright {} --help' for its options".format(command)
    if command == "render":
        hint += " ('handright schema' lists them as JSON)"
    return UsageError(message, hint)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    json_mode = _wants_json(argv)
    try:
        from handright import api
    except Exception as e:  # pragma: no cover - broken install
        return _fail(json_mode, e, 1, "reinstall handright")
    try:
        if not argv:
            build_parser().print_help(sys.stderr)
            return _fail(False, UsageError("no text to write"), 2,
                         'try: handright "你好" -o out/')
        # global flags may come first: handright --json fonts
        n = 0
        while n < len(argv) and argv[n] in _GLOBAL_FLAGS:
            n += 1
        flags, head = argv[:n], (argv[n] if n < len(argv) else None)
        if head == "hand":
            return _run_hand(argv[n + 1:] + [f for f in flags
                                             if f == "--json"], json_mode)
        if head == "help":
            return _help(argv[n + 1:], json_mode)
        implicit = head not in COMMANDS and head not in _TOP_FLAGS
        if implicit:
            argv.insert(0, "render")
        elif head in COMMANDS:  # the flags go after the command
            argv = [head] + (flags if head != "mcp" else []) + argv[n + 1:]
        if argv[0] == "render":
            argv = _fix_pdf_flag(argv)
        parser = build_parser()
        try:
            args, extra = parser.parse_known_args(argv)
        except SystemExit as e:  # --help / --version
            return int(e.code or 0) if not isinstance(e.code, str) else 2
        if extra:
            raise _unrecognized(parser, argv[0], extra)
        if getattr(args, "func", None) is None:
            parser.print_help(sys.stderr)
            return 2
        if implicit and not args.file:
            _check_command_typo(args.text or ())
        return int(args.func(args) or 0)
    except UsageError as e:
        return _fail(json_mode, e, 2, e.hint)
    except api.OptionError as e:
        return _fail(json_mode, e, 2)
    except KeyboardInterrupt:
        print("handright: interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        try:
            sys.stdout = open(os.devnull, "w")
        except OSError:
            pass
        return 1
    except Exception as e:
        return _fail(json_mode, e, 1)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
