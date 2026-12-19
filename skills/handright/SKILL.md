---
name: handright
description: Turn text into realistic handwritten Chinese pages (作文纸, 横线本, 信纸, 田字格...) that look scanned, photographed or photocopied, and train Handright on the user's own handwriting from sample sheets or photos. Use when the user wants text as handwriting images or a PDF, a 手写/抄写 page, a scanner-app or phone-photo look, or wants their own handwriting learned and used.
---

# Handright

Handright renders text as Chinese handwriting on generated stationery, then simulates how the page reached its reader (flatbed scan, scanner app, phone photo, photocopy, fax). It runs locally. Use the MCP tools when they are available; otherwise the CLI with `--json`. Both take the same options.

| CLI | MCP tool |
|---|---|
| `handright TEXT` / `-f FILE` | `handwrite` (returns a page-1 preview image; `detail=true` adds a 100% crop) |
| `handright schema`, `papers`, `effects`... | `list_options` |
| `handright fonts --fetch KEY` | `fetch_font` |
| `handright hand init/sheet/ingest/segment/label/review/remove/stats/habits/plan` | `hand_init`, `hand_sheet`, `hand_ingest`, `hand_segment`, `hand_label`, `hand_review`, `hand_remove`, `hand_stats`, `hand_habits`, `hand_plan` |
| `handright hand segment-edit` | no tool: pass `merge` / `split` inside `hand_label`'s `labels` |
| synthesis report (Python) | `hand_synth_report`; `hand_review` with `synthesized=true` shows the built glyphs |

## 1. Check the setup once

```console
handright doctor --json
```

- Not installed: `python -m pip install "handright-unified @ git+https://github.com/MarkShawn007/Handright.git@integration/unified-handright"`. If `handright` is not on PATH use `python -m handright`.
- `default_font.handwriting` is false or no font: `handright fonts --fetch lxgw-wenkai` (downloads a free SIL OFL font; ask the user first, it uses the network).

## 2. Quick write

Put the text in a UTF-8 file (avoids shell quoting) and render:

```console
handright -f text.txt -o out/ --json --preview
```

The JSON has `pages` (absolute paths), `pdf`, `seed`, `warnings` and `preview.page` / `preview.detail` (a small page-1 image and a 100% crop). **Look at both preview images before answering**, then give the user the page paths and the seed. Add `--pdf` when they want one file.

Text conventions: `\n` breaks a line; start paragraphs with two ideographic spaces `　　`; a line starting with 4+ blanks is right-aligned (署名, 日期); `\f` forces a page break. Do not leave Markdown in the text.

### Picking paper, style and effect

| The user wants | Options |
|---|---|
| 作文 / essay homework | `--paper manuscript-400` (300/500 for shorter/longer), `--style neat`, `--effect scan-app` |
| class notes | `--paper lined --style casual`, default effect (print-scan) or `--effect phone` |
| a letter | `--paper letter --style neat --effect phone` |
| 请假条, 检讨书, short notes handed in | `--paper lined` or `blank`, `--effect scan-app` or `phone` |
| sent over WeChat | `--effect phone-wechat` |
| 练字 / primary school | `--paper tianzige` or `mizige`, `--style neat` |
| English homework | `--paper english` |
| a photocopy / fax / old document | `--effect photocopy` / `fax` / `aged` |
| a clean image for further editing | `--effect none` |
| writing on their own blank-page photo | `--background photo.jpg` |

Other knobs: `--pen gel|fountain|pencil`, `--ink black-gel|blue-ballpoint|"#223355"`, `--style messy|rushed`, `--typo-rate 0.01` (crossed-out slips), `--persona NAME` (stable personal quirks), `--paper-opt edge=torn --paper-opt fold=half`, `--effect-opt light=lamp`, `--effect-strength 0.5..2`, `--set slant=0.1` (any Template parameter). `handright schema` lists everything.

To adjust a result, pass the reported `--seed` back and change one option at a time. Same seed + same options = identical pages.

Errors come back as `{"ok": false, "error", "hint"}`: follow the hint. `LayoutError` usually means the font size does not fit: lower `--font-size` or use a bigger `--size`.

## 3. Train the user's own handwriting (sample sheets)

A profile is a local directory. Pick one with the user (e.g. `~/my-hand`) and keep it outside any git repository.

```console
handright hand init ~/my-hand --name NAME
handright hand sheet ~/my-hand --chars auto --target text.txt -o sheet.pdf --json
```

`--chars auto` takes the characters of the target text first, then punctuation, digits and frequent characters (64 per A4 sheet). Show the user `sheet.pdf` and tell them:

- print at 100% (no "fit to page");
- write one character per cell with their usual black or blue pen, centred, not touching the lines; punctuation in its small dashed box;
- write at normal speed and size, no tracing;
- photograph each page flat with all four corner markers visible (or scan it).

When the photo arrives:

```console
handright hand ingest ~/my-hand photo.jpg --json
```

Read the review image it names (`~/my-hand/review/<ID>-review.png`; each cell is labelled `字#N` with a quality score) and the overlay (green added, orange flagged). Remove anything wrong, cut off or smudged:

```console
handright hand remove ~/my-hand '字#2' --json
```

Then plan the next round and loop:

```console
handright hand plan ~/my-hand --target text.txt --lang zh
handright hand sheet ~/my-hand --chars auto --target text.txt -o sheet2.pdf
```

`plan` reports target coverage, which missing characters synthesis can already build, and the contents of the next sheets. Loop: sheet → write/photograph → ingest → review/remove → plan.

Render with the profile:

```console
handright -f text.txt -o out/ --hand ~/my-hand --json --preview
```

Check `hand_coverage`: `hand_share` (own samples), `own_share` (plus synthesized characters), `font_chars` (still drawn with the font). Tell the user which characters to write next if `font_chars` matters to them. `handright hand render ~/my-hand "一行字" -o p.png --compare` makes a quick side-by-side with the font.

## 4. Photos of handwriting the user already has

```console
handright hand segment notes.jpg --work-dir seg --json
```

The JSON names the contact sheet(s) (`seg/contact.png`, or `contact-1.png`, `contact-2.png`... for many boxes) and `seg/overlay.png`. Read the contact sheet: every detected box in reading order, one block per line, its id (`L1-1`, `L1-2`, ...) under it. If `overlay.png` is sideways or upside down, segment again with `--rotate 90|180|270`.

**Check every box against the character it should be before labelling.** Segmentation cuts touching or loosely built characters wrongly, and a bad cut labelled as the full character is filed as a wrong glyph that every later render reuses.

- A box missing a radical or component is a bad cut: 假 showing only 叚 (it then looks like 段), 明 showing only 月, 河 without 氵. The missing part is usually the neighbouring box: merge them.
- A box holding a character plus a stroke or half of its neighbour, or two characters: split it.
- A box of a smudge, rule or desk texture: label it `?`.

Fix the session first (the ids below are examples), then read the regenerated contact sheet again:

```console
handright hand segment-edit seg --merge L1-4,L1-5 --json
handright hand segment-edit seg --split L2-6=2 --json
```

A merge keeps the first id; split parts become `L2-6a`, `L2-6b`. Over MCP there is no edit tool: put the fixes in `hand_label`'s labels (`{"merge": [["L1-4", "L1-5"]], "split": {"L2-6": 2}, "lines": {...}}`); they are applied before the lines are matched, so transcribe each line for the boxes as they will be after the fix.

Then transcribe each line exactly, one character per box, punctuation included, `?` for a box you cannot read. Put a space between words: spaces take no box, and they let Handright learn word spacing:

```console
handright hand label ~/my-hand --session seg --line "L1=今天 天气 很 好，" --line "L2=我们 去 公园。" --json
```

- A line whose character count differs from its box count, or whose text looks shifted (`suspect_lines`), files nothing; the output says which. Fix boxes with `--merge`/`--split` (also accepted by `label`) or `--box L1-3=天`, then label again. `--force-line L2` aligns by shape only when you are sure of the text. Labelling a box again replaces its sample.
- Read `seg/labelled.png` afterwards and `hand remove` anything wrong.
- Lines of running text filed in full also teach the writer's habits: character and word gaps, size variation, baseline wander, line pitch (`--no-habits` turns that off; a list of spaced-out characters teaches nothing). Show them with `handright hand habits ~/my-hand --json` (MCP `hand_habits`); `--clear [--source PHOTO]` forgets them. Later renders with `--hand` follow them unless the caller sets those parameters.

## 5. What synthesis can build

Characters missing from the profile are assembled from components of characters the user wrote; only what cannot be built falls back to the font. To check a text before rendering, use the MCP tool `hand_synth_report` or:

```python
import os
from handright.hand import HandProfile, synth

profile = HandProfile(os.path.expanduser("~/my-hand"))
report = synth.report(profile, open("text.txt", encoding="utf-8").read())
print(report["totals"])   # written / synthesized / fallback / coverage
```

For each `fallback` character, `missing_components[*].write` lists characters that would unlock it; put those on the next sheet (`hand sheet --chars "..."`). `synth.review_sheet(profile, chars).save("synth.png")` shows how built characters look; read it before trusting them.

## Privacy

- The user's handwriting photos, crops and profile stay on their machine. Do not upload them anywhere, attach them to issues, or copy them into a repository, tests or docs.
- Handright itself only goes online for `handright fonts --fetch`. Images you read (contact sheets, review images, previews) do go to the model, so if the user wants their handwriting to stay off any service, let them check and label the contact sheet themselves.
- Delete a profile only when the user asks (it is a plain directory).
- Do not help imitate another person's handwriting without their consent or forge signatures and official documents.
