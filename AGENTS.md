# AGENTS.md

Guide for coding agents (Claude Code, Codex, ...) working on this repository. For *using* Handright as a tool, see [`skills/handright/SKILL.md`](skills/handright/SKILL.md) and [`llms.txt`](llms.txt).

Handright turns text into Chinese handwriting pages meant to pass as real documents: generated stationery, glyphs redrawn with a pen model, then a capture model (flatbed scan, scanner app, phone photo, photocopy, fax). It can also learn a user's own handwriting from photos. This is a continuation of the archived Gsllchb/Handright (BSD-3); the 8.x API (`Template`, `handwrite`) must keep working.

## Layout

```
handright/
  __init__.py      public API: handwrite, Template, Feature, write, write_files, options, doctor, exceptions
  _core.py         handwrite(): resolve templates -> layout -> render (+ effect)
  _template.py     Template: field table (_FIELDS), validation, style resolution, pickling
  styles.py        style presets (neat/casual/messy/rushed/default) for every *_sigma and internal knob
  _text.py         normalisation and tokenisation (CJK, words, spaces, \f page breaks, U+200B word marks)
  _layout.py       pages, lines, grid cells, kinsoku, sign-off lines, writer state (speed, tilt, drift)
  _writer.py       document-level writer habits shared by all lines and glyphs
  _glyph.py        per-glyph geometric perturbation (component jitter, warp)
  _analysis.py     glyph analysis: distance fields, skeletons, pseudo-strokes, font calibration (disk cache)
  _fonts.py        picklable font references, rasterisation, glyph caches, style metrics
  _render.py       draws placed glyphs with the pen model and composites ink on paper
  _ink.py          ink colours and coverage-correct Beer-Lambert compositing
  _marks.py        procedural pen marks: punctuation, dashes, strike-outs, carets
  _rng.py          seeding: SHA-256 of the seed -> numpy SeedSequence streams
  _exceptions.py   Error, LayoutError, BackgroundTooLargeError (8.x), MissingGlyphWarning
  paper.py         generated stationery (13 kinds), geometry, Template kwargs per sheet
  effects.py       capture models (Effect, presets, describe), native numpy/OpenCV
  io.py            save images and multi-page PDFs
  api.py           write()/write_files()/options()/doctor(): validation, defaults, WriteResult
  cli.py           `handright` command line (render is the default subcommand), schema
  mcp_server.py    MCP server over stdio, no dependencies (tools: handwrite, list_options, fetch_font, hand_*)
  fontfinder.py    find/rank installed CJK fonts, fetch OFL fonts
  gui/             `handright gui`: stdlib HTTP server on loopback (server.py) + index.html
  hand/            personal handwriting
    profile.py     HandProfile: profile directory (profile.json + glyphs/*.png)
    sheet.py       printable sample sheets with ArUco-style id markers
    ingest.py      cut filled-in sheets from photos/scans into samples
    segment.py     find lines/characters in photos of free handwriting; labelling
    habits.py      spacing/size/baseline/line habits measured from transcribed sentences
    plan.py        what to write next (target text, frequency, variants, synthesis)
    synth.py       assemble unwritten characters from written components
    cli.py         `handright hand ...` / `python -m handright.hand ...`
    data/          cjk-decomp subset (Apache-2.0), character frequency list
docs/
  dev/realism-spec.md   the design spec for the v9 engine: read the relevant section before changing behaviour
  tutorial.md, migration-9.md, release_notes.md, images/
examples/gallery.py     regenerates docs/images with the test font
tests/                  pytest suite; tests/fonts holds the only font in the repo
```

## Running tests

From the repository root:

```console
.venv/bin/python -m pytest -q -p no:cacheprovider                 # full suite
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_api.py tests/test_cli.py
```

The full suite (about 1240 tests) takes several minutes; run the files you touched first, then the whole suite before you finish. It must stay green.

CI (`.github/workflows/test.yml`) also runs a minimum-versions job: Python 3.9 with `pillow==9.1.0` and `numpy==1.22.4`. Reproduce it locally when you touch imaging or numpy code:

```console
python3.9 -m venv .venv39
.venv39/bin/pip install "pillow==9.1.0" "numpy==1.22.4" -e ".[test]"
.venv39/bin/python -m pytest -q -p no:cacheprovider tests/test_xxx.py
```

Check images you produce by looking at them, not only by asserting on numbers. `python examples/gallery.py OUT_DIR` renders the README images; write scratch output outside the repository.

## Conventions

- Every module starts with `# coding: utf-8`; type hints on public functions; lines of about 80 columns; short docstrings in the style of the surrounding code.
- Python 3.9 syntax only: no `match`, no `X | Y` in annotations evaluated at runtime, no parenthesised context managers.
- Pillow 9.1 and NumPy 1.22 must work. Guard Pillow >= 10 APIs, e.g. `ImageFont.load_default(size)` (catch `TypeError`) and text `anchor=` on bitmap fonts. `Image.Resampling` exists from 9.1.
- Determinism: every random draw comes from `handright._rng` (`seed_entropy`, `generator`) keyed by stream and purpose; never use the global `random` or `numpy.random` state. The same seed and options must give identical pages in any process and with any `jobs`.
- `Template`: the first 18 fields keep their 8.x position and meaning; new fields are keyword-only and are added to `_FIELDS` with a short doc string (it feeds `Template.parameters()` and `handright schema`).
- Agent-facing surfaces (`api.write`, CLI `--json`, MCP tools) validate input up front and return errors with a `hint` the caller can act on. Keep the CLI, MCP schema and `api.DEFAULTS` in sync when you add an option.
- Realism changes follow `docs/dev/realism-spec.md` (single owner per statistic, variance budget, magnitudes). Update the spec when behaviour deliberately departs from it.
- If `ruff` is installed (it is not a project dependency), run `ruff check` on the files you change and add no new findings.
- User-facing changes go in `docs/release_notes.md`; docs and examples must match the code.
- Do not commit, push or tag unless the user asks.

## Privacy: never commit private samples

Real people's handwriting is private. Keep any local samples, photos or profiles in a gitignored folder (`.local-samples/` is ignored for that) and never copy them, their crops, profiles or anything derived from them into the repository, tests, docs, images or issue text. Tests build synthetic handwriting instead: `tests/test_hand_e2e.py` writes sample sheets with the test font mirrored left-right and photographs them programmatically. README images come only from `examples/gallery.py` with the test font.
