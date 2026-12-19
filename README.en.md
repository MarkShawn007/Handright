# Handright Unified · 9.0.0.dev1

[![tests](https://github.com/MarkShawn007/Handright/actions/workflows/test.yml/badge.svg?branch=integration%2Funified-handright)](https://github.com/MarkShawn007/Handright/actions/workflows/test.yml?query=branch%3Aintegration%2Funified-handright)

Turn text into a page of Chinese handwriting on printed ruled paper, essay grids or letter paper, then simulate a flatbed scan, a photocopy or a phone photo of it.

[中文](README.md) ·
[Tutorial (Chinese)](docs/tutorial.md) ·
[Upgrading from 8.x (Chinese)](docs/migration-9.md) ·
[Release notes](docs/release_notes.md) ·
[Examples](examples/)

<p>
<a href="docs/images/hero_page.jpg"><img src="docs/images/hero_page.jpg" width="46%" alt="A ruled page: 再别康桥 written in ballpoint on printed paper, flatbed-scanned"></a>
<a href="docs/images/hero_crop.jpg"><img src="docs/images/hero_crop.jpg" width="52%" alt="A detail of the same page at 100%"></a>
</p>

<sub>Left: a ruled page, 再别康桥 written in ballpoint on printed paper, flatbed-scanned (click for the full page); right: a detail at 100%. The gallery uses [`examples/gallery.py`](examples/gallery.py) and a separately fetched test font; the text is Xu Zhimo's 再别康桥 (public domain). No real person's handwriting is used.</sub>

> Development branch based on [shoal-rat v9](https://github.com/shoal-rat/Handright/tree/v9), continuing [Chenghui Li’s original](https://github.com/Gsllchb/Handright) with tiaod’s stroke controls and 14790897’s strike and PDF options. See the [comparison](docs/verification/comparison.jpg), [test report](docs/TEST_REPORT.md) and [integration notes](docs/BRANCH_INTEGRATION.md).

## What changed in 9.0

Handright 8.x pasted a font's glyphs onto a background with a little random jitter. 9.0 aims at a whole page that looks really handwritten, and models every step: the paper, the pen, the writer's habits and how the sheet was finally scanned or photographed.

![The same text and font: 8.x vs 9.0](docs/images/before_after.jpg)

| | 8.x (upstream) | 9.0 (this repository) |
|---|---|---|
| Strokes | the font's glyphs pasted with jitter | **redrawn with a pen** (ballpoint, gel, fountain pen, pencil): pressure, stroke starts and ends, skips; ink composited like real pigment |
| Writing habits | random offsets, size and angle | **one writer**: speeds up and gets sloppier over a long text, lines drift, spacing has habits, a character has several forms, the odd slip is crossed out |
| Paper | bring your own background image | **13 kinds**: ruled notebook, Chinese essay paper, 田字格, 米字格, squared, letter paper, dotted, English staves, Cornell notes; texture, printed rules, torn edges, folds |
| How it reached the reader | — | **18 effect presets** (including clean and Augraphy): flatbed scan, scanner app, phone photo (flash, night, sent through a chat app), photocopy, fax, aged paper; optional Augraphy |
| Your own handwriting | — | **a personal profile**: fill in a practice sheet or photograph existing handwriting; characters you never wrote are built from components you did write |
| How to use it | Python API | one Python call, a CLI (`--json`), **an MCP server for Claude Code and other agents**, a local web UI |
| Compatibility | — | The first 18 Template arguments retain their 8.2 positions; see the [migration guide](docs/migration-9.md) for the old look |

The same sheet, three ways it can reach its reader:

![Left: pen on paper; middle: printed, written on and scanned; right: a phone photo](docs/images/pipeline.jpg)

The full list of changes is in the [release notes](docs/release_notes.md).

## Install

Python 3.9 or newer.

```console
python -m pip install "handright-unified @ git+https://github.com/MarkShawn007/Handright.git@integration/unified-handright"
```

Or clone the repository and `pip install -e .`. Dependencies: Pillow, NumPy, OpenCV, scikit-image and Augraphy (Augraphy is only loaded when an effect asks for it). Optional: `pip install jieba` for better word boundaries (word spacing).

> Use a fresh environment. The distribution is `handright-unified`; the module and CLI are `handright`. Installing `handright` or `handrightbeta` alongside this distribution would overwrite the same module.

Handright ships no fonts. By default it uses the most handwriting-like Chinese font installed (on macOS, for example HanziPen SC 翩翩体 or Hannotate SC 手札体). Without one, download a free font:

```console
handright doctor                          # check fonts and dependencies, render once
handright fonts                           # installed Chinese fonts, best first
handright fonts --fetch lxgw-wenkai       # download LXGW WenKai (SIL OFL 1.1)
```

`HANDRIGHT_FONT` sets the default font.

## Quick start

**Python**

```python
from handright import write

text = "轻轻的我走了，\n正如我轻轻的来；\n我轻轻的招手，\n作别西天的云彩。"
result = write(text, seed=1928)            # ruled paper + ballpoint + printed and scanned
result.save("out/", pdf=True)              # out/page001.jpg and out/handwriting.pdf
print(result.seed, result.warnings)        # the same seed gives the same pages again

write(text, paper="manuscript-400", style="neat", effect="phone").save("out/phone/")
```

**Command line**

```console
handright "轻轻的我走了，正如我轻轻的来。" -o out/                     # scanned JPEG pages
handright "轻轻的我走了，正如我轻轻的来。" -o out/ --paper letter --effect phone
handright "轻轻的我走了" -o out/ --effect none                         # clean digital page
handright -f essay.txt -o out/ --paper manuscript-400 --style neat --pdf   # from a file
```

**Claude Code (MCP)**

```console
claude mcp add handright -- /path/to/python -m handright mcp
```

Use the absolute path of the Python that has Handright installed. Then ask Claude, for example, to "write 再别康桥 on essay paper, photographed with a phone"; the tool returns the image paths, the seed and a preview of page 1.

## Examples

From this branch's checkout, run `python scripts/fetch_test_font.py` first. This verifies the pinned LXGW WenKai font and OFL license in `tests/fonts/`. Then run `python examples/compare_versions.py out` for a fixed-seed sample.

The first 18 Template arguments retain their 8.x order. Pass `perturb_stretch_sigma`, `perturb_thickness_sigma`, `stroke_width` and `strikethrough_probability` by keyword (CLI `--set`, MCP `template`). `handwrite(..., export_pdf=True)` returns a rewound BytesIO. Add `save_to_file=True, file_path="out/pages.pdf"` to save directly.

| script | what it shows |
|---|---|
| [`quickstart.py`](examples/quickstart.py) | one `write()` call: a scan, a phone photo and a clean page |
| [`papers_and_effects.py`](examples/papers_and_effects.py) | 13 paper types and 17 effect presets (including clean, excluding Augraphy) |
| [`personal_hand.py`](examples/personal_hand.py) | a personal profile from a "stand-in writer", then 再别康桥 in that hand, with a report of which characters came from samples and which were built |
| [`template_8x.py`](examples/template_8x.py) | 8.x `Template` + `handwrite()` running unchanged, and how to get the 8.x look back |
| [`gallery.py`](examples/gallery.py) | every image in this README |

## Papers

`paper=` (CLI `--paper`). `size` is A4, A5, B5, 16K, Letter, Legal or `148x210` (mm).

<p>
<img src="docs/images/paper_manuscript.jpg" width="32%" alt="Essay paper, scanner app">
<img src="docs/images/paper_tianzige.jpg" width="32%" alt="田字格, printed and scanned">
<img src="docs/images/paper_letter_phone.jpg" width="32%" alt="Letter paper, phone photo">
</p>

<sub>Left: 400-cell essay paper, scanner app · middle: 田字格, printed and scanned · right: letter paper, phone photo.</sub>

| paper | description |
|---|---|
| `lined` | default; blue-grey rules 8 mm apart on A4, No./Date header |
| `lined-margin` | ruled notebook with a red margin line |
| `letter` | red rules and frame, page number footer |
| `grid` | 8 mm green squares, one character per square |
| `tianzige` / `mizige` | 14 mm red cells with dashed guides |
| `manuscript-300` / `-400` / `-500` | Chinese essay paper: 20 columns of green cells, counters, name fields |
| `dotted` | 5 mm grey dots |
| `english` | four-line staves |
| `cornell` | cue column, notes area, summary box |
| `blank` | copy paper, nothing printed |
| `none` | plain white, no texture |

`paper_options` (CLI `--paper-opt KEY=VALUE`): `edge` (`torn`, `perforated`, `punched`), `fold` (`half`, `tri`), `color` (`cream`, `recycled`, …), `texture`, `line_pitch_mm`, `cell_mm` and more. `background=` takes your own photo of a blank sheet and writes on it.

## Styles, pens and inks

![neat vs rushed: the end of a long text](docs/images/styles.jpg)

<sub>The last lines after writing the poem twice: `neat` (top) stays even; `rushed` (bottom) has sped up, with larger, slanting characters and uneven spacing.</sub>

| style | description |
|---|---|
| `neat` | careful, like homework handed in |
| `casual` | everyday notes (`write()` default) |
| `messy` | hurried and uneven |
| `rushed` | faster still, sloppier as the text goes on |
| `default` | `Template`'s default: casual variation, no slips |

| pen | description |
|---|---|
| `ballpoint` | 0.30 mm ballpoint, occasional skips and blobs (default) |
| `gel` | 0.35 mm gel pen, dark and even |
| `fountain` | 0.38 mm fountain pen, varying stroke width |
| `pencil` | 0.45 mm pencil, grainy |
| `font` | the font's own outlines, not redrawn (the 8.x look) |

`ink=`: `blue-black` (default), `black-gel`, `black-ballpoint`, `blue-ballpoint`, `royal-blue`, `red-pen`, `red-ballpoint`, `green-pen`, `pencil`, or a colour such as `"#223355"`.

Also useful: `typo_rate=0.01` (a 1% chance per character of a crossed-out slip), `persona="Wang"` (the same name always gives the same personal quirks), `vertical=True` (vertical columns), `font=[font1, font2]` (mixed per character).

## Capture effects

`effect=` (CLI `--effect`) decides how the page reached its reader; `effect_strength` from 0 (subtle) through 1 (calibrated, default) to 2 (heavy); `effect_options` overrides single parameters (`{"light": "lamp"}`, `{"age": 0.4}`).

![The same page captured six ways](docs/images/effects.jpg)

| effect | description |
|---|---|
| `auto` | default: `print-scan` on generated paper, nothing on your own `background` photo |
| `print-scan` | printed ruled paper, written by hand, colour flatbed scan |
| `scan` / `scan-gray` / `scan-bw` | flatbed scan: colour / greyscale / black and white |
| `adf` | multifunction printer, sheet feeder |
| `mfp-pdf` | office scan-to-PDF look, 200 dpi greyscale |
| `scan-app` / `-gray` / `-bw` | a phone scanner app's "enhance" |
| `phone` | phone photo: perspective, a slightly bowed sheet, a desk, uneven light, sometimes a hand's shadow |
| `phone-flash` / `phone-night` | with flash / under a desk lamp at night |
| `phone-wechat` | a phone photo sent through a chat app (downscaled and re-compressed) |
| `photocopy` | a photocopy, then scanned |
| `fax` | fax |
| `aged` | yellowed old paper |
| `augraphy` | [Augraphy](https://github.com/sparkfish/augraphy)'s default pipeline (optional; `effect_options={"augraphy": ["InkBleed", ...]}` or `--augraphy InkBleed` adds single Augraphy steps on top of any effect) |
| `none` | no capture: the clean digital page |

The built-in NumPy/OpenCV effects are reproducible with a fixed seed in the same environment. The third-party Augraphy pipeline may vary. With `fmt="auto"` (default) `scan-bw`, `fax` and `none` are saved as PNG and the rest as JPEG at the device's own quality, never re-compressed. `pdf=True` (CLI `--pdf`) also writes a multi-page PDF at the paper's real size.

## Your own handwriting

Give Handright some characters you wrote and it writes with them. Characters you never wrote are assembled from components you did write (氵 cut from 消, 皮 from 被, together 波); only what cannot be built falls back to a font, and the result says which characters those were.

![A stand-in writer: written samples, characters built from components, and the same characters in the original font](docs/images/hand_demo.jpg)

<sub>To avoid using anyone's real handwriting, this image uses the test font as a "stand-in writer" with 300 common characters as samples. The second row shows characters it never wrote, built from components (a selection), each over the characters its parts were cut from; the third shows the same characters in the original font for comparison. [Sample generation](examples/personal_hand.py) · [Comparison image](examples/gallery.py).</sub>

Two ways to collect samples, freely combined:

```console
# 1. practice sheets: print, write, photograph
handright hand init ~/my-hand
handright hand sheet ~/my-hand --chars auto -o sheet.pdf
handright hand ingest ~/my-hand photo.jpg        # then look at the review image, remove bad samples
handright hand plan ~/my-hand --target essay.txt # what to write next

# 2. photos of handwriting you already have (notes, letters)
handright hand segment notes.jpg --work-dir seg  # check every box in seg/contact.png
handright hand label ~/my-hand --session seg --line "L1=轻轻的 我 走了，正如 我 轻轻的 来；"
handright hand habits ~/my-hand                  # spacing habits learned from sentences

# write in your hand
handright -f essay.txt -o out/ --hand ~/my-hand
```

Segmented photos need a check by a person or an agent: a box whose character lacks a radical (假 showing only 叚, so it looks like 段) or has half of its neighbour is a bad cut; fix it with `segment-edit` before labelling. Labelling also checks the boundary between neighbouring characters. When labelling sentences, put spaces between words and Handright learns your character spacing, word spacing, size variation and line spacing as well. `hand_coverage` in the result says how many characters came from your samples, which were built and which still used a font. Step-by-step guide: [tutorial](docs/tutorial.md#个人笔迹) (Chinese).

## For AI agents

- **MCP tools**: `handwrite`, `list_options`, `fetch_font`, and for personal handwriting `hand_init`, `hand_sheet`, `hand_ingest`, `hand_segment`, `hand_label`, `hand_review`, `hand_remove`, `hand_stats`, `hand_habits`, `hand_plan`, `hand_synth_report`.
- **CLI**: `handright schema` prints every option and preset as JSON; `--json` on a render prints exactly one JSON object, and `--preview` adds the paths of a page-1 thumbnail and a 100% crop.
- **Docs**: a Claude Code skill in [`skills/handright/SKILL.md`](skills/handright/SKILL.md), a guide for coding agents in [`AGENTS.md`](AGENTS.md), an overview for LLMs in [`llms.txt`](llms.txt).
- **Local web UI**: `handright gui` (listens on localhost only).

## Privacy

- Handright runs locally and uploads nothing; the only network use is downloading open-licensed fonts (`handright fonts --fetch` or the MCP tool `fetch_font`).
- A personal profile is a set of images of your own characters. It stays in the local folder you choose (for example `~/my-hand`); don't commit it to a public repository.
- When an AI agent (Claude Code and others) checks or labels your samples, the contact sheets and previews it looks at are sent to that agent's model provider; to keep your handwriting on your machine, review and label it yourself.
- The images, tests and docs in this repository are generated from the test font, public-domain poems and original sample text, with no real person's handwriting or personal data.

## Acceptable use

Please don't use it to impersonate someone's handwriting or to forge signatures, certificates, official documents, homework or exam papers.

## Limitations

- Glyphs come from a font or your samples; without a suitable Chinese font nothing can be written, and repeats of a character are still alike up close.
- Strokes are redrawn along the glyph with a pen model, not real pen trajectories, so joined-up cursive is limited.
- Synthesis fills only part of the gap: with a 300-character profile, about 40–50% of common unseen characters can be built; a few builds come out wrong (a component cut badly), and what can't be built falls back to a font and is listed.
- Segmenting photos (`hand segment`) needs a check: touching characters can be cut wrongly.
- Crossed-out slips are still being improved; a scribble-out can look like an ink blot. Some Augraphy steps are not yet byte-for-byte reproducible.
- This is image-level simulation, not real paper and ink: close inspection or image forensics can tell.
- Speed: a few seconds per A4 page at 300 dpi; `dpi=150` is about twice as fast, `jobs=0` uses every CPU core.
- Tuned for horizontal Simplified Chinese; vertical writing, Traditional punctuation (`punctuation_locale="zh-TW"`) and English work too.
- On grid papers (田字格, essay paper) the size follows the character height; a wide font can touch the cell lines, `grid_fill=0.7` writes smaller.

## License

BSD 3-Clause, see [LICENSE.txt](LICENSE.txt). Copyright © 2017–2023 Chenghui Li (Gsllchb), © 2026 shoal-rat.

Third-party components and data are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): Augraphy (MIT), OpenCV (Apache-2.0), scikit-image (BSD-3), Pillow, NumPy, character frequency data (rwstats, CC0; Unihan, Unicode License), component decomposition data from amake/cjk-decomp (Apache-2.0) and the label glyphs printed on the papers from Noto Serif SC (SIL OFL 1.1). No font files are bundled; fonts downloaded with `fonts --fetch` keep their SIL OFL 1.1 license.
