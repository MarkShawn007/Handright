# Handright v9 realism spec

**Goal:** a page of Chinese handwriting made from a TTF font that passes as a real handwritten document. It should pass at normal viewing distance (a full A4 page at 40–50 cm, or a full-page phone view) and hold up when zoomed to 100–200 %.

**Constraints:** numpy and Pillow only. Layout and every random decision run in the main process. Pages render through a user-supplied `mapper`, and the result must be bit-identical for the same seed whatever the pool size is.

**Baseline code this spec targets:** commit `cd0ddd8`, which contains `_layout.py`, `_render.py`, `_glyph.py`, `_fonts.py`, `_rng.py`, `_template.py` and `styles.py`. Legacy kwargs keep their names. When v9 changes what a legacy kwarg means, this spec says so.

---

## 0. Engine-wide rules

### 0.1 Units and conventions

| Symbol | Meaning |
|---|---|
| `h` | The font's median CJK ink height in page px, measured once per font (RC2). It is the default relative unit for every new length kwarg (written "×h"). |
| `fs` | Font size in px. The legacy `*_sigma` kwargs in `styles.py` remain multiples of `fs`. |
| `w_pen` | Pen line width in output px: `pen_width` (mm) × `dpi` / 25.4. |
| `em` | The analysis em, `E_a` = 256 px. Every constant internal to strokes is stored in em units, so it does not depend on output size. |
| mm | Paper, scanner and phone physics are specified in mm and converted through `dpi` (a new kwarg, default 300; 1 mm = 11.81 px). |
| angles | New angle kwargs are in degrees and end in `_deg`. Legacy radian kwargs (`line_tilt_sigma`, `char_rotation_sigma`, `perturb_theta_sigma`) stay in radians. |
| sign | Image y points down. An "uphill" angle is positive when the right end is higher. |
| presets | `neat` / `casual` / `messy`. `default` = `casual` with the 8.x spacing. Each parameter table lists values in the order neat / casual / messy. |

### 0.2 Run order

```
MAIN PROCESS
  text → normalize (full-width punctuation, LY9) → tokenize
       → Writer profile (LY1) → speed/fatigue v_t (LY2)
       → layout pass (LY3–LY14, corrections FX5 token transforms)
       → PageDraft[GlyphRecord]: font, char, anchor, global affine (scale, aspect,
         rot, x-shear, y-shear), virtual-square box, v_t, perturb_mult, density,
         flags, overlay polylines (punctuation, dashes, strikes, carets)
WORKER (mapper), per page
  paper substrate + ruling (PA1, PA2) → per glyph: inverse map (GT1) → glyph
  shader: coverage c + depth q (RC3, IC1, IC3, IC4) → page C/Q accumulate (IC2)
  → overlays via polyline renderer (IC5) → show-through (PP2)
  → Beer–Lambert to linear RGB (IC2) → capture model (FX1–FX4) → sRGB → PNG/JPEG/PDF
```

### 0.3 Single ownership and the variance budget

Every quantity has exactly one owner. Today the layout jitter, the renderer jitter and the warp all add on top of each other, which roughly doubles the total spread.

| Quantity | Owner | Must not also be drawn by |
|---|---|---|
| Glyph scale, aspect, rotation, x-slant, y-shear (rise) | layout LY3/LY4, stored in the record | renderer (`_render._draw` loses its own per-glyph rotation and slant draws) |
| Vertical glyph position | LY5 baseline | LY3 (no "latent y") |
| Horizontal advance and gap | LY7 | renderer |
| Per-stroke/component motion, elastic field, allograph field | renderer GT2–GT7 | layout |
| Per-glyph ink density | layout record (IC3 doc/glyph terms) | renderer, which draws only the per-branch and along-stroke terms |

**Budget.** Each preset defines target statistics, measured at the preset's starting speed. Each source is given a share of the variance and gets `sd_i = target · sqrt(share_i)`. A kwarg the user sets explicitly bypasses this normalization for its own share. A unit test measures the statistics on the layout records of a 3000-character text and asserts each is within ±15 % of target.

| Target statistic | neat | casual | messy |
|---|---|---|---|
| Glyph size CV (complexity scaling excluded) | 3 % | 4.5 % | 6 % |
| Glyph rotation sd | 0.8° | 1.2° | 2.0° |
| Vertical residual about the smooth line | 0.025 h | 0.035 h | 0.05 h |
| Inter-character gap CV | 0.25 | 0.35 | 0.50 |
| Line tilt sd on blank paper (within a page) | 0.2° | 0.3° | 0.5° |
| Repeat similarity, median NCC (PP3) | 0.85–0.92 | 0.78–0.88 | 0.70–0.82 |

### 0.4 RNG

Extend `_rng` with new streams:

- `WRITER_STREAM=2`
- `CHAR_HABIT_STREAM=3`, keyed by `(ord(char), font_index)`
- `PAPER_STREAM=4`
- `DEVICE_STREAM=5`
- `CORRECTION_STREAM=6`

Per-glyph render draws come from `generator(entropy, RENDER_STREAM, page, glyph_index)`, so a glyph's appearance does not depend on what was drawn before it. Never use `hash(str)`, which is salted per process. Add a test that renders the same seed with `map` and with `Pool(8).map` and compares the output byte for byte.

### 0.5 Implementation facts (verified on Pillow 13.0.0 / numpy 2.5.4 in `.venv`)

- On mode `'F'`, `GaussianBlur`, `BoxBlur` and `UnsharpMask` raise *"image has wrong mode"*. `MaxFilter`, `MinFilter`, `resize` (all filters), `AFFINE`, `PERSPECTIVE` and `MESH` all work on `'F'`.
- Blur masks in [0,1] through `'L'`: multiply by 255, or by 159 for depth clipped at 1.6.
- Blur subtle float fields (paper, illumination) by BOX-downscaling and then BICUBIC-upscaling on `'F'` (about 15 ms for A4), or with a numpy separable convolution. Going through `'L'` would band sub-level texture.
- Use float32 everywhere. The current `_glyph.py` builds float64 grids, which is about 2× slower. Store RGB as planar channels: `exp` over three 2-D arrays is about 2× faster than over an (H,W,3) array.
- Use `rng.standard_normal(size, dtype=np.float32)`.
- `PIL.features.check('raqm')` is False, so OpenType alternates are unavailable unless the system has fribidi/raqm.

### 0.6 Performance budget

- At most 10 ms per glyph occurrence at h ≈ 70–100 px, which is about 8 s per 800-character page per core.
- Per-glyph analysis runs once per unique (font, char), ever, thanks to the disk cache.
- The scanner effect costs at most 1 s per page; the phone effect at most 1.5 s per page at 12 MP.

---

## 1. rasterize-cache

### RC1 — Glyph analysis cache (fixed resolution, disk-backed)

**Tell fixed:** Warping an alpha mask softens edges on every resample. Nothing downstream (pen width, strokes, pressure, joints) knows the glyph's structure. Today each size is rasterized again.

**Algorithm** (once per unique (font, char), at a fixed resolution):

1. **Rasterize.** Render the char at 2·E_a = 512 px em into an `'L'` image. Record the ink bbox and the anchor (pen position and baseline) in em units. If the cmap claims the glyph but `A.sum()==0` (e.g. 謝 renders empty in the test font), treat it as missing and walk the fallback font chain.
2. **Binarize.** `inside = A ≥ 128`, followed by a 3×3 majority filter (the sum of the 9 shifted slices is ≥ 5) to remove staircase spurs.
3. **Exact banded EDT, vectorized.**
   - Row pass: `last = np.maximum.accumulate(where(~inside, idx, -1e6), axis=1)`, `nxt` = the reversed `minimum.accumulate`, `f = min(idx-last, nxt-idx)` clipped to R+1, and `f2 = f*f`.
   - Column pass: `best=f2`; then for dy in 1..R: `best[dy:]=min(best[dy:], f2[:-dy]+dy²)` and `best[:-dy]=min(best[:-dy], f2[dy:]+dy²)`.
   - `EDT=sqrt(best)`, with R = ceil(1.5·max half-width + 8), about 40 at 512.
   - Run it on `inside` to get EDT_in and on `~inside` to get EDT_out. Each run takes about 4–5 ms at 512².
4. **SDF.** `S512 = where(inside, EDT_in-0.5, 0.5-EDT_out)`. On boundary pixels add `(A/255-0.5)` for sub-pixel accuracy. Box-downsample by 2 to E_a and halve the values. Store as float16 in analysis px.
5. **Skeleton.** Run vectorized Zhang–Suen thinning on `inside` at 512. The 8 neighbours are shifted slices of the padded array; `B` = neighbour count and `A` = number of 0→1 transitions around the ring. Use two sub-iterations and loop until nothing changes (6–12 passes). The result is guaranteed to be connected. Do **not** use a local-maximum "ridge" heuristic: it leaves gaps, and the gaps turn into broken strokes.
6. **Skeleton graph.**
   - Endpoints are crossing number = 1. Junctions are crossing number ≥ 3; do **not** use neighbour count ≥ 3, which gave about 150 false junction px on 人.
   - Cluster junction pixels within 1.0·sw into nodes, where sw = 2·median(EDT_in on the skeleton).
   - Prune spurs: remove endpoints k = ceil(0.7·sw) times, then regrow k times constrained to the original skeleton.
7. **Half-width map `hw`.** Take EDT_in on the skeleton and propagate it to every pixel in the band by multi-source label propagation: repeated 4-neighbour shifts carrying (value, distance), constrained to the mask dilated by R, for about sw iterations. Also store `d_sk` = the banded EDT of ~skeleton. Endpoints are extended outward along their tangent by 0.5·hw, clipped to inside, before `d_sk` is computed. This keeps stroke ends from retracting when RC3 thins strokes.
8. **Extras cached with the glyph:**
   - ink bbox
   - 8-band left/right ink profiles
   - ink area
   - complexity `c` = skeleton length / E_a
   - sw
   - connected-component labels (the existing run-length union-find)
   - component adjacency graph: two components are adjacent when their masks, dilated by 0.6·sw, overlap; the contact point is the centroid of the overlap
   - tips, each classed **pointed** (box-mean of `inside` over a radius of 1.2·sw is < 0.22, and the width is decreasing over the last 1.5·sw) or **blunt**
   - junction map `J` (disks of radius hw at nodes of degree ≥ 3)
   - holes (background components that do not touch the bbox border)
   - structure-tensor orientation of `S`
9. **Storage.** One `npz` per `(sha1(font bytes), face index, char, ANALYSIS_VERSION)` in `cache_dir`. Workers keep a local LRU (the existing `_LRU`). Render time never rasterizes again; the inverse map (GT1) scales E_a to the target size.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `cache_dir` | path / None / False | None → `$HANDRIGHT_CACHE_DIR` or `~/.cache/handright/v9`; False = memory only | same | same |

**Cost:** 20–60 ms per unique glyph unoptimized; zero per occurrence. A 500-unique-character document takes up to about 30 s the first time and loads from disk afterwards.

**Overdo risk:** A band R smaller than the maximum thickening clips edges flat. `hw` errors at junctions leave notches of up to 0.5 px. `ANALYSIS_VERSION` must be bumped on any change to the cache format.

### RC2 — Font calibration profile

**Tell fixed:** Effects get stacked on top of what the font already does, so they double: the font's built-in 左低右高 rise plus added rise, its built-in size-versus-complexity curve plus added curve, its narrow radicals plus added narrowing, and its heavy weight. When fonts are mixed, the page looks like two writers.

**Algorithm.** Once per font, analyze a reference set: the 100 most frequent CJK chars present in the font, plus `0123456789`, `abdghpxy` and `，。、：；？！“”`. Measure:

- `h` = median CJK ink height; `ink_bottom_ref` and `ink_center_ref` = median CJK ink bottom and centre relative to the baseline.
- `w_font` = median sw (the test font gives 0.032–0.045 em).
- `phi_font` = the font's built-in rise: the coherence-weighted median orientation of inside pixels whose structure-tensor angle is within ±20° of horizontal. The test font's 横 already rise 2.3–3.6°.
- `k_font` = OLS slope of log(ink bbox diagonal) on log(c). The test font gives 0.19.
- `size_cv`; `c_med`; `width_modulation` = IQR(hw)/median(hw).
- Latin x-height and digit height relative to h; the punctuation ink sizes.

Fonts that are mixed must pass a compatibility check after normalization: stroke width within 15 %, `phi_font` within 4°, aspect within 8 %. A font that fails is down-weighted to the fallback role and a warning is printed. Warn as well when `width_modulation > 0.6` (a brush font) is combined with `pen="ballpoint"`. The profile is cached as JSON in `cache_dir`.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `calibrate_font` | bool | True | True | True |

**Cost:** about 110 cached analyses plus statistics, at most about 3 s per font the first time.

**Overdo risk:** Reference glyphs that render empty must be excluded. Very cursive fonts produce noisy angle statistics, so clamp `phi_font` to [−2°, 8°].

### RC3 — Pen re-inking from the SDF (constant physical pen width)

**Tell fixed:**
- Handwriting fonts are often 1.5–2× heavier than a 0.3–0.4 mm pen at realistic size, and their weight changes with glyph scale and with font mixing.
- Designed 顿笔 knobs and brush terminals look nothing like a ballpoint.
- Warping an alpha mask blurs edges.
- It also covers the upstream request for "thinner strokes without shrinking the font".

**Algorithm** (render time; GT1 supplies source coordinates in analysis px for each output pixel centre):

1. Bilinearly sample `S`, `hw` and `d_sk`. `s_g` = the glyph's linear scale from analysis px to output px, i.e. sqrt(|det|) of the global affine × analysis-to-page factor. Set `S_o = s_g·S`, `hw_o = s_g·hw`, `d_o = s_g·d_sk`.
2. `hw_pen = 0.5·w_pen`; `rho = clip(hw_pen / (s_g·hw_med), 0.6, 1.4)`. In `pen_mode="auto"`, if |rho − 1| ≤ 0.2, set rho = 1: keep the font's weight but still use the SDF path.
3. Local target half-width: `hw_t = rho·s_g·hw_med · (hw_o/(s_g·hw_med))^gamma · W(x)`. `W` is the product of the width modulators (IC3 pressure and taper, IC4 corner bulge, IC7 wobble). Floor: `hw_t ≥ max(0.6 px, 0.55·hw_pen)`, so hairlines never vanish.
4. Shape:
   - `S_font = S_o − (hw_o − hw_t)` is a ratio-preserving offset: every part goes to its own target width and keeps the designed contour.
   - `S_tube = hw_t − d_o` is a monoline tube around the extended skeleton: round caps, no knobs, no retraction at the ends.
   - `S_new = (1−m)·S_font + m·S_tube + stroke_width_px + IC6/IC7 terms`, with `m = monoline_mix`, forced to at least 0.7 when rho < 0.8.
5. Coverage: `c = clip(0.5 + S_new/edge_softness, 0, 1)`. Evaluate it at **output pixel centres**: the SDF gives analytic coverage, so no supersampling canvas is needed and there are 4× fewer pixels. When `h < 48 px`, sample on an ss=2 canvas and box-downsample. With `antialias=False`, use `c = S_new > 0`.
6. Cap: a glyph above the document's 85th complexity percentile may not be thickened beyond 1.15×, or its counters fill in.

| kwarg | unit | neat | casual | messy | notes |
|---|---|---|---|---|---|
| `pen` | str | `"ballpoint"` | `"ballpoint"` | `"ballpoint"` | also `gel`, `fountain`, `pencil`, `font` (keep the font's look) |
| `pen_width` | mm | None → per pen: ballpoint 0.30, gel 0.35, fountain 0.38, pencil 0.45 | same | same | 0.30 mm = 3.5 px at 300 dpi |
| `pen_mode` | str | `"auto"` | `"auto"` | `"auto"` | `"font"` / `"pen"` |
| `width_contrast` (gamma) | ratio | ballpoint 0.5 · gel 0.5 · fountain 0.8 · pencil 0.6 | same | same | values below 0.4 are monoline and erase the font's character |
| `monoline_mix` | 0–1 | ballpoint 0.5 · gel 0.4 · fountain 0.0 · pencil 0.5 | same | same | |
| `edge_softness` | output px | ballpoint 1.0 · gel 1.1 · fountain 1.3 · pencil 1.5 | same | same | |
| `stroke_width` (legacy) | px | 0 | 0 | 0 | additive SDF offset applied after the pen |
| `dpi` | dpi | 300 | 300 | 300 | |

**Cost:** about +1–2 ms per glyph (3 fields sampled instead of 1, plus about 10 elementwise ops). Sampling at output resolution recovers most of that.

**Overdo risk:**
- gamma < 0.4 makes everything monoline and fattens hairlines (+19 to +68 % area in a test).
- Thinning a heavy font below 0.6× its native width destroys counters and turns.
- A target width under 1.2 px aliases, which is why the floor exists.
- `pen` and font must be compatible (RC2 warning).

---

## 2. segmentation

### SG1 — Pseudo-stroke segmentation (skeleton graph to strokes, with component fallback)

**Tell fixed:** Connected components are far too coarse: 戴 = 4 CCs, 我 = 4, 十/人/一 = 1 each. Every repeat therefore keeps the font's exact internal geometry, the biggest "it's a font" tell when zoomed in. Segmentation is also what GT3–GT5, GT8, GT9, IC3 and IC4 depend on.

**Algorithm** (cached together with RC1, at E_a, reusing the RC1 skeleton graph):

a. **Branches.** Remove a disk of radius 0.75·sw around each node and label the remaining skeleton pieces (8-connected run-length union-find). For each branch record its length, the hw at each endpoint, and the end tangents (PCA of the last 1.5·sw of skeleton px at each end).

b. **Merge** greedily, best pair first.
   - Degree-2 nodes always merge, so a 横折 stays one stroke.
   - At degree ≥ 3 nodes, join two branch ends whose outgoing tangents are within 25° of collinear and whose branches are both at least 1.5·sw long (the through-stroke of 十 or 丰). Each end merges at most once.
   - Tag each node **X** (two through-pairs), **T** (one through-pair plus a terminating branch) or **Y** (anything else).

c. **Fold** branches shorter than 0.8·sw into the neighbour with the longest shared boundary.

d. **Pixel labels.** Every pixel with A > 0.02 gets a label by geodesic propagation from the skeleton labels: repeated 4-neighbour shifts constrained to the dilated mask, about sw iterations. Pixels inside a junction disk are flagged and listed for every stroke at that node.

e. **Stroke table** as a numpy structured array (pickle-friendly). Fields:
   - `anchor`: the pen-down end. Take the thicker endpoint if |hw_p − hw_q| > 0.2·median, otherwise the endpoint with the smaller y + 0.4x.
   - `end`, unit axis `e`, normal `n`, length `L` (em), `cls`, `order`, `component`, `group`, `free_end` flags, `hw_med`, turn points.

f. **Classes**, from the axis angle φ (degrees, y down), L, and the turning along the merged skeleton:

   | class | rule |
   |---|---|
   | 点 | L < 0.12 |
   | 横 | \|φ\| < 20 |
   | 竖 | \|φ − 90\| < 15 |
   | 撇 | 100–160 |
   | 捺 | 25–70 |
   | 提 | −60 to −15 |
   | 折 | any turn > 60° along the skeleton; the turn position separates 横折 from 竖折 |
   | 弯钩 / 卧钩 | a curved body that ends in a turn > 70° within 1·sw, with a tail < 0.15 em |

   Hooks are soft sub-segments (skin weights only, no hard split).

g. **Writing-order heuristic.** Order components or radicals first, using GT5's left/right and top/bottom split. Inside a component apply, in this order: 先横后竖 at X nodes; 撇 before 捺; outside before inside; the bottom 横 that closes an enclosure last; a top-right dot last (戈 犬 武). Break remaining ties by `y_anchor + 0.5·x_anchor`.

h. **Fallback to connected components** (today's behaviour, with GT2 coupling) when there are more than 40 branches, when sw > 0.08 em, or, if the stroke database is present, when the merged stroke count exceeds 1.5× the true count.

i. **Optional stroke database (P2).** Use Make Me a Hanzi medians and stroke order (about 9.5k chars). The data is under the Arphic Public License, so it is never bundled; it ships as an optional download after a check of license compatibility with BSD-3. Align each median to the glyph by bbox match, then 3 iterations of least-squares affine against the skeleton. Assign pixels to the nearest median by label propagation with a direction check. This gives true order and direction. Use the skeleton pipeline when the char is missing or the alignment residual exceeds 0.04 em.

j. **Deferred to v2:** thin-neck cuts (a font's own 连笔 hairlines) and hard hook splits, only after validation on at least 3 fonts.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `stroke_model` | str | `"auto"` (skeleton, falling back to components) | `"auto"` | `"auto"` |

Other values: `"components"`, `"skeleton"`, `"database"`.

**Cost:** 20–60 ms per unique glyph unoptimized, 5–15 ms optimized; zero per occurrence.

**Overdo risk:** Over-segmentation, for example on serif spurs, makes strokes "explode" apart; GT3 caps the motion and GT8 guards against it. A wrong order poisons ligatures, which is why GT9 is restricted to safe templates.

### SG2 — Render groups and skin weights

**Tell fixed:** Moving pieces of one connected shape independently opens cracks at joints (the upstream "holes when rotating strokes" complaint). Rigid components get no internal variation at all.

**Algorithm** (cached):

1. **Groups.** Strokes that meet at an X node go into different render groups, so they really cross and the overlap darkens (IC2/IC4). T-joints stay soft inside one group unless GT4 detaches them. Separate components are separate groups.
2. **X-node capsules.** For each through-stroke k at an X node, fit a line (quadratic if the stroke is curved) to its skeleton within 1.5·sw of the node. Inside the node region, `S_k = min(S_font, hw_k − dist_to_centerline_k)`. Each group then carries exactly its own stroke through the crossing: no leftover stubs of the other stroke, and acute crossings (文 义 又) work.
3. **Weights.** Render each stroke's label as an `'L'` image, apply `GaussianBlur(sigma_w = 0.6·sw)` (about 0.2 ms each), and normalize. Store only the per-pixel top-2 labels (uint8 `k1`, `k2`) and `w1` (float16), about 4 bytes per px.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| none (internal: `sigma_w = 0.6·sw`) | | | | |

**Cost:** K small blurs per unique glyph, cached.

**Overdo risk:** A sigma that is too large gives rubbery, bent joints; one that is too small brings back creases.

---

## 3. glyph-transform

### GT1 — One composed inverse map per render group

**Tell fixed:** This is infrastructure: resampling repeatedly blurs, and float64 grids are slow.

**Algorithm.** The forward order, from source to page, is:

1. skin (per-stroke transforms, GT3)
2. structural remap (GT5)
3. allograph field plus elastic field (GT7, GT6)
4. global affine from the layout record (scale, aspect, rotation, x-shear slant, y-shear rise)
5. page anchor

For each output pixel centre inside the group's transformed bbox, invert in reverse order:

1. Apply the exact inverse of the affine.
2. Remove the smooth field `u = u_allo + u_el` by fixed-point iteration: `x = y − u(y − u(y))`.
3. Invert the remap exactly with `np.interp` on the tabulated monotone maps.
4. Invert the skin with `x_{n+1} = y − d(x_n)`, 2 iterations, sampling (k1, k2, w1) nearest-neighbour.
5. Scale to analysis px and bilinearly sample `S`, `hw`, `d_sk`, plus `g`, `D_end` and `J` for IC3/IC4.

**Guards:** compute det J on an 8×8 coarse grid. If it falls outside [0.75, 1.33], halve the stroke parameters and retry, at most twice. Use float32 coordinates and crop to each group's bbox.

**Union inside a glyph:** coverage `C_g = 1 − Π(1 − c_k)`, depth `Q_g = Σ c_k·ρ_k` (IC2).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| none | | | | |

**Cost:** about 1–3 ms per occurrence at h ≈ 80 px.

**Overdo risk:** The fixed-point iteration diverges if |∇u| ≥ 1. The strain caps in GT6 and GT7 keep it at or below 0.12.

### GT2 — Coupled component jitter (P0 stand-in until SG1)

**Tell fixed:** The current `_render._draw` jitters components fully independently. That opens the corners of 口 and 日 and rotates whole radicals as rigid blocks, the strongest zoomed-in tell of this engine.

**Algorithm.** For each component c:

- `f_c = clip((A_ref/A_c)^0.25, 0.6, 2.5)`, where `A_ref` is the median component area of the glyph.
- Draw its own (translate, rotation, scale) with translate sd `perturb_xy·f_c`, rotation sd `perturb_theta·f_c` clipped to [0.5°, 8°], and scale sd 3 %.
- Each adjacency group (RC1 graph) gets one shared draw. Final = 0.75·group + 0.25·own.
- Rotation and scale pivot on the group's contact point. Isolated dots pivot on their own centroid.
- 35 % of the variance comes from the `CHAR_HABIT` stream, so it is the same in every occurrence of that character; 65 % is drawn per occurrence.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `perturb_x_sigma`, `perturb_y_sigma` (legacy) | ×fs | 0.005 | 0.007 | 0.013 |
| `perturb_theta_sigma` (legacy) | rad | 0.014 (0.8°) | 0.021 (1.2°) | 0.035 (2°) |

These are smaller than the 8.x values (1/64–1/24 fs) because the components are now coupled and other variation sources exist.

**Cost:** negligible.

**Overdo risk:** Without the coupling, 口 falls apart into sticks. Rotating a large radical by more than about 1° reads as a broken character.

### GT3 — Per-stroke kinematic perturbation through soft skinning (needs SG1/SG2)

**Tell fixed:** The font's stroke angles, lengths and perfect straightness repeat in every occurrence. In real writing, long strokes are aimed (small angular error) while dots, hooks and flicks are ballistic (large error).

**Algorithm.** For each stroke k, every parameter is habit (35 % of variance, from `CHAR_HABIT`) plus occurrence (65 %):

- **Rotation θ about the pen-down anchor `a_k`** (not the centroid).

  | class | sd | notes |
  |---|---|---|
  | 横 | residual sd `stroke_angle_sigma_deg` | no per-stroke rise bias; rise is the glyph y-shear (LY3); the last 横 of a stack keeps the font's flatter angle |
  | 竖 | 0.8° | about the top anchor |
  | 撇/捺 | 2.0° | |
  | 提 | 3° | |
  | 点 | 8°, cap 12° | |
  | hook | N(0, 8°) about the hook root | length N(1, 0.15) |

  Scale every sd by clip(sqrt(0.35/L), 0.5, 2). Cap strokes with L > 0.5 em at 2.5° / 3° / 3.5° (neat / casual / messy).
- **Along-axis length** about the anchor: `A = R(θ)·(I + (s_L−1)·e·eᵀ)`. Width never changes because nothing scales across the axis. `s_L ~ N(1 − 0.06·v, σ_L)`, clamped to [0.85, 1.15]. 撇/捺 use σ_L ×1.3; 点 uses 0.15.
- **Length-order guard.** For parallel strokes whose font length ratio r > 1.08, the perturbed ratio must stay ≥ 1 + 0.5(r−1) (土/士, 未/末); otherwise resample.
- **Translation**, AR(1) along the writing order: `t_k = 0.5·t_{k−1} + sqrt(0.75)·N(0, σ_t)`. 点 ×1.5.
- **Bow:** `b_k(x) = n_k·β·L·4t(1−t)` with `t = clip(((x−a_k)·e)/L, 0, 1)` and `β ~ N(0, σ_β)`, plus a +0.004 upward bias for 横 with L > 0.5 em. For 撇/捺, scale the existing sagitta by N(1, 0.15), clamped to [0.75, 1.3], instead of adding a random bow.
- **Free ends** (not at a node) get an extra ±0.01 em along the axis.
- **Guards:** parallel 横 in one group keep at least 0.6·sw of gap (shrink θ). Relative rotation between soft-joined strokes is clamped to 4° if L > 0.3 em, otherwise 6°.
- **Displacement** (applied through the SG2 weights): `u(x) = w1·d_k1(x) + (1−w1)·d_k2(x)`, with `d_k(x) = T_k(x) − x + b_k(x)`. It is evaluated vectorized by fancy-indexing per-stroke parameter arrays (`A (K,2,2)`, `a`, `t`, `β`, `e`, `n`, `L`) with the label maps.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `stroke_angle_sigma_deg` (横 residual) | deg | 0.6 | 0.9 | 1.3 |
| `stroke_length_sigma` | ratio | 0.04 | 0.06 | 0.08 |
| `stroke_shift_sigma` | em | 0.010 | 0.016 | 0.024 |
| `stroke_bow_sigma` | ratio of L | 0.006 | 0.008 | 0.010 |
| `habit_share` | 0–1 | 0.35 | 0.35 | 0.35 |

**Cost:** a few RNG draws per stroke plus about 0.3 ms inside the GT1 pass.

**Overdo risk:**
- Rotating about the centroid reads as jitter.
- Independent rotation of parallel 横 in 三/目/言 fans them out.
- Too much curvature on 撇 gives a banana shape.
- σ_L above 0.1 swaps length-coded identities such as 土/士.

#### 8.3 controls on connected strokes

The opt-in `perturb_stretch_sigma` composes an axial scale around the
component centre with GT2, using its coverage-weighted principal direction
and the GT3 length bounds. `perturb_thickness_sigma` varies the added
radius in output pixels before pen shading. The random increment is
limited to a quarter em and 8 px, with a floor at the original outline
for nonnegative `stroke_width`. Both default to zero and consume no
draws when off. Connected strokes can include several pen movements.

### GT4 — Joint behaviour: 出头, contact, gaps, open enclosures

**Tell fixed:** In a font every T-joint touches exactly and every 口/日/国 is perfectly closed. Repeats of a real character differ most visibly at their joints.

**Algorithm.** These are edits to the GT3 parameter table, so there is no extra raster pass.

- **T node:** move the joint end of the terminating stroke along its own axis, pivoting about its *opposite* end. When the joint is at the anchor, scale about the free end instead.
- Draw the edit e from a mixture:
  - overshoot, p 0.6: `|N(0.35·sw, 0.012 em)|`, capped at 0.04 em
  - contact, p 0.4 − p_gap: `N(0, 0.15·sw)`
  - gap, p = `joint_gap_p`: `−U(0.3, 1.0)·sw`, capped at −0.025 em
- **Enclosures** (holes from RC1), in order of real frequency:
  - top-left 出头, where the 横折 starts 0.3–1.0 sw left of or above the left 竖: p 0.35
  - right 竖 or 折 runs below the bottom 横 by 0.01–0.03 em: p 0.3
  - bottom 横 runs past the right 竖 by 0.01–0.03 em: p 0.2
  - open corner with a gap of 0.01–0.025 em: p `enclosure_open_p`, at most one per glyph
- The edits come from the char habit, with occurrence flips at p 0.25, so a writer's 口 is consistently open or consistently overshooting.
- Disabled for strokes with L < 0.15 em, for glyphs above the document's 85th complexity percentile, and for every character on the GT8 confusable list.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `joint_gap_p` | prob | 0.04 | 0.10 | 0.18 |
| `enclosure_open_p` | prob | 0.03 | 0.12 | 0.22 |

**Cost:** negligible.

**Overdo risk:** Text looks broken, like a damaged scan. Edits can turn one character into another: 田 into 由/甲, 己 into 已, 日 into 曰. GT8 is required whenever GT4 is on.

### GT5 — Structural remap (间架: radical-to-body proportion and component gap)

**Tell fixed:** A font fixes the radical-to-body ratio and the gap between components. In real writing these change on every occurrence (的, 时, 你), and a global affine cannot change them.

**Algorithm.**

1. Cache the column profile `Px = Σ_y M` and the row profile `Py`, each smoothed with a box of 0.04 em.
2. **Left/right split:** the widest run where `Px < 0.25·max(Px)`, lying within [0.25, 0.70] of the ink width, with run width g ≥ 0.02 em. **Top/bottom split:** the same on `Py` within [0.25, 0.75].
3. **Skip** when an enclosure hole spans more than 60 % of the ink width (国 同 区), or when the ink in the valley columns lies only in the bottom 25 % (辶 廴 走 wraps).
4. **Per occurrence,** build piecewise-constant slopes (left part scaled by r_L, gap by r_g, right part by the remainder so that the total width scales by r_tot). Smooth the slope array with a box of width max(g, 0.06 em), integrate with `np.cumsum`, and renormalize the endpoints. This gives a smooth monotone x-map, so diagonals crossing the valley do not kink. Invert it exactly with `np.interp`.
5. **Radical lift:** an extra translation dy_R and vertical scale s_R for the radical-group strokes, applied through the skin.
6. The final gap must stay ≥ 0.5·sw, and the total width change is capped at ±6 %.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `radical_ratio_sigma` (occurrence; the writer habit N(1, 0.04) and char habit N(1, 0.03) are drawn in LY1) | ratio | 0.03 | 0.035 | 0.045 |
| `component_gap_sigma` (the writer habit N(1, 0.15) is drawn in LY1) | ratio | 0.15 | 0.18 | 0.22 |

Internal: dy_R ~ N(−0.006, 0.008) em; s_R ~ N(0.99, 0.025); upper-part scale N(1, 0.035); clamps r_L ∈ [0.85, 1.12] and r_g ∈ [0.6, 1.5]. The occurrence mean is 1.0. Only the writer habit may carry a bias; handwriting fonts already have narrow radicals.

**Cost:** about 0.1 ms per unique glyph for profiles, about 0.2 ms per occurrence.

**Overdo risk:** False valleys in 川 or 小 cause only mild changes. Gaps below 0.5 make components collide.

### GT6 — Elastic warp (low-frequency, strain-bounded)

**Tell fixed:** Per-stroke moves alone stay a little rigid. The current `displacement()` interpolates with smoothstep, which has zero slope at the nodes and 1.5× the mean slope mid-cell. That concentrates strain in bands and shows as periodic pinching and swelling of stroke width: the rubber look.

**Algorithm.**

1. Per glyph occurrence, draw a 4×4 standard-normal grid for each of dx and dy. The grid spans the glyph bbox plus margin, about 3 nodes per em and never more than 5.
2. Upsample with `Image.fromarray(grid,'F').resize(size, BICUBIC)` (about 0.1 ms). Normalize each field to unit std and multiply by A.
3. One field per glyph, shared by every group, so there are no seams.
4. Guards: if `A·nodes_per_em > 0.03 em`, or max|det J − 1| > 0.10 on the coarse grid, rescale A for that glyph.
5. Elastic should be at most 20 % of the total displacement variance.
6. Optional tremor (`shaky` style only): a displacement along each stroke normal of A_t·Σ of 2–3 sines (4–7 cycles per em), weighted by the skin.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `warp_sigma` (legacy) | ×fs | 0.004 | 0.007 | 0.010 |
| `tremor` | ×h | 0 | 0 | 0 (shaky preset: 0.002) |

**Cost:** about 0.3–0.6 ms per glyph.

**Overdo risk:** More than 5 nodes per em, or A > 0.02 em, gives jelly or a funhouse-mirror look and visibly changes stroke thickness.

### GT7 — Character-habit allographs and repetition control

**Tell fixed:** Identical repeated glyphs, at normal distance and zoomed in. An affine plus independent noise keeps proportions and topology. Pure randomness is also wrong: a real writer has 2–3 stable personal forms of 的, not a cloud of random ones.

**Algorithm.**

- **Allographs.** On first use of char c, draw K allographs from `CHAR_HABIT(ord(c), font)`. Each allograph is, for dx and for dy, a sum of 4 terms `sin(π·i·u + φ)·sin(π·j·v + ψ)` with i, j ∈ {1, 2} over the ink-bbox grid (u, v ∈ [0, 1]).
  - Subtract the least-squares affine part (mean plus linear fit), so the field is purely non-affine and does not duplicate the global affine.
  - Scale to RMS `allograph_strength·h` and cap max|∇d| at 0.12.
  - Each allograph also stores the stroke habit offsets of GT3/GT2.
- **Choosing an allograph:** Zipf weights [0.65, 0.25, 0.10]. Each instance = allograph plus instance noise from GT2/GT3/GT6.
- **Repetition control.** When the same char recurs within 6 glyphs, compare the stroke-level z-scores (rotation and length) of its 3 longest strokes. If the mean |dz| is below 0.6, resample the stroke level only, never the global affine. For 叠字 (谢谢 天天), keep the same allograph: the second copy gets speed v + 0.1 and size ×0.96.
- **Repeat mark** (`々` or a procedural small `〃`, drawn by IC5): only when `repeat_mark_p > 0`, and never in grid layout or in the essay/homework/letter documents.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `allograph_count` | int | 2 | 3 | 3 |
| `allograph_strength` | ×h RMS | 0.03 | 0.04 | 0.05 |
| `repeat_mark_p` | prob | 0 | 0 | 0 (`document="notes"`: 0.08) |

**Cost:** allographs are built once per char per document; about 0.3 ms per glyph for 8 sine products over the canvas.

**Overdo risk:** More than about 0.07 h distorts radicals, and Chinese readers notice a malformed character instantly. Too many allographs make the writer look inconsistent.

### GT8 — Legibility and topology guard

**Tell fixed:** Perturbations that change a character's identity, or that fill its counters, read as broken rendering.

**Algorithm.** After GT3–GT7, check on the glyph canvas (coverage > 0.5, at analysis resolution):

- the hole count (Euler number) is unchanged, unless GT4 opened a corner on purpose
- each hole's area is at least 60 % of the font's
- the connected-component count has not grown beyond intended gaps
- parallel strokes do not touch

On failure, halve every stroke and joint parameter for that glyph and retry, at most twice. Then fall back to the GT2 component level.

**Confusable freeze list** (no length or joint edits; stroke rotation sd ×0.5): 田由甲申电 己已巳 日曰 土士 未末 人入八 干千于 天夫 刀力 戊戌戍成 大太犬 王玉主 午牛 白自 贝见 免兔 汩汨 冶治. It ships as a data file the user can extend.

**Legibility check before release:** 戴 餐 赢 鬱 at the messy preset with v = 1.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `legibility_guard` | bool | True | True | True |

**Cost:** about 0.3 ms per glyph (labelling on a coarse grid). It runs only when SG1 strokes are active.

**Overdo risk:** A guard that is too strict removes all structural variation. Keep the thresholds as stated.

### GT9 — 牵丝 hairlines, lift-off tails, dot-to-tick (safe templates only)

**Tell fixed:** Fast writing leaves hairline connections and directional tails between strokes, and dots turn into ticks. A clean pen lift between every stroke reads as print-neat.

**Algorithm.** Work in destination coordinates, using the transformed endpoints. Draw each mark with the IC5 polyline renderer: a quadratic Bezier sampled as 12 points, width tapering 0.55 → 0.35·w_pen, density 0.55–0.75.

Allowed templates only, unless the stroke database supplies true order:

- (a) stacked 点/提 in 氵 冫 讠, top to bottom
- (b) a 横 end to the start of a 撇 or 竖 below-left, within 0.25 em
- (c) two stacked horizontal components of similar width (二 三 王): from the right end of the upper one, down-left to the left end of the lower one, at most 0.7 em
- (d) redrawing a native font ligature recorded by SG1 (v2)

Other marks:

- **Tails:** 10–25 % of the curve at p = 1.5·p_lig.
- **Dot-to-tick:** for 点-class strokes, at p `tick_p`, drop the dot's label and draw a tapered segment 0.06–0.10 em long, oriented toward the next stroke's start ±15°. Skip when the dot's ink aspect is above 2.0 (it is already a tick).

Link or no-link is decided per (char, stroke pair) from the char habit, with occurrence flips at p 0.2. No links between characters.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `ligature_p` | prob per eligible pair | 0 | 0.08 | 0.15 |
| `tick_p` | prob per dot | 0.05 | 0.25 | 0.45 |

**Cost:** about 0.3 ms per drawn link.

**Overdo risk:** A link in the wrong stroke order is instantly visible to a Chinese reader. Too many links turn 楷 into pseudo-行书. A dark hairline reads as an extra stroke.

---

## 4. ink-compositing

### IC1 — Glyph shader: coverage and depth

**Tell fixed:** This is infrastructure that unifies the ink effects in one place, so none of them repaints the alpha separately.

**Algorithm.** For each output pixel of a group:

- Coverage `c` comes from RC3, with the IC3/IC4/IC7 width terms already in `S_new`.
- The density multiplier `ρ = ρ_doc · ρ_glyph · ρ_branch · ρ_along · ρ_press · ρ_speed · ρ_junction · ρ_skip · ρ_start`, clipped to [0.3, 1.6].
- Emit `c` and `q = c·ρ`, combined within the glyph by GT1's union rule.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| none | | | | |

**Cost:** about 10 elementwise ops per pixel.

**Overdo risk:** none in itself.

### IC2 — Page accumulation and coverage-correct Beer–Lambert compositing

**Tell fixed:**
- Pure #000 or flat-colour ink "pasted on top".
- Printed rules and paper grain vanish under the ink.
- Crossings do not darken.
- One flat hue at every density (real dye ink is paler and bluer where thin and deep navy where it pools).
- Blending in sRGB makes AA edges look thin.

**Algorithm.**

1. **Page layers** (float16, output resolution): coverage `C ← C + a − C·a` (union, screen), and depth `Q ← Q + q` (additive across glyphs, strikeouts and overlays).
2. **Optical depth:** `d = Q / max(C, 1e-4)`. Overlap law per pen: dye (fountain, rollerball) stays linear; otherwise `d_sat = Tmax·(1 − exp(−d/Tmax))`.
3. **Absorption** in linear light: `k_c = −ln(clip(lin(C_ink_c)/lin(W_ref_c), 1e-3, 1))`, with `W_ref = (245,245,243)`. `C_ink` is the colour at the centre of a normal 3–4 px stroke at d = 1. Per document, `k *= 1 + N(0, 0.03)`.
4. **Transmittance, coverage-correct:** `T_c = (1 − C) + C·exp(−k_c·d_sat·(1 − g·(1 − H)))`, where `H` is the PA1 paper-tooth map and `g` the grain coupling. A single stroke's AA edge mixes linearly (a 50 % edge gives 0.5 + 0.5·e^−k, not e^−k/2); full overlaps add depth. Quantize `d_eff` to 12 bits and look it up in a 4096-entry LUT per channel.
5. **Composite:** `out_lin = paper_lin · T_rule · T_show · T_ink` (planar float32). Stay linear through the effects; encode to sRGB only before the tone curve and JPEG.
6. **Outputs:**
   - `"rgb"`, as above.
   - `"rgba"` (transparent), linear with W = 1: `a = 1 − min_c T_c`; `rgb_c = clip(1 − (1 − T_c)/max(a, 1e-4), 0, 1)`; then encode. This is exact when placed over white.
   - `"multiply"`: opaque RGB = T, for compositing in multiply mode.
   - Print-pure (`antialias=False`) and 1-bit backgrounds: ink where `C ≥ 0.5`. Pencil uses Floyd–Steinberg instead (`convert('1')`).

| kwarg | unit | neat | casual | messy | notes |
|---|---|---|---|---|---|
| `ink` / `fill` | colour or preset name | `"blue-black"` | same | same | presets (sRGB at d=1): blue ballpoint (32,50,130), black ballpoint (40,38,55), black gel (24,24,30), blue-black (34,44,84), royal blue 纯蓝 (30,60,165), red (190,30,40) |
| `ink_saturation` (Tmax) | depth | by pen: ballpoint 1.6, gel 1.15, fountain None (linear), pencil 1.4 | same | same | |
| `grain_coupling` g | 0–1 | ballpoint 0.2, gel 0.1, fountain 0.08, pencil (see IC8) | same | same | |
| `output` | str | `"rgb"` | same | same | `rgba`, `multiply` |

**Cost:** two float16 page layers (about 17 MB each for A4 at 300 dpi) and about 0.2–0.4 s per page for LUTs and exp in row chunks. Accumulation costs the same as today.

**Overdo risk:**
- Putting AA coverage into the exponent makes every stroke about 1 px bolder.
- An over-saturated `k` looks digital blue.
- Additive overlaps on gel look wrong; gel saturates.
- Mixing sRGB and linear values gives muddy hues.

### IC3 — Ink density hierarchy and along-stroke pressure (one variance budget)

**Tell fixed:** A page with one flat ink tone is the main "printed" tell once glyph shapes vary. So is uniform weight from one end of a stroke to the other, with no 顿笔 press, no lift taper, and no darker downstrokes.

**Algorithm.**

- **Document (layout record).** `ρ_doc = exp(m_n)`, where m_n is an AR(1) over glyphs with φ 0.995 and stationary sd 0.05, carried across pages.
  - Warm-up: ρ ramps 0.8 → 1 over the first 10 glyphs of the document, and at p 0.3 at a page start.
  - Session jump (LY2 session boundaries): N(0, 0.05).
- **Per glyph (record).** Lognormal with sd `ink_depth_sigma`. The speed term `ρ_speed = 1 − 0.1·(v − v0)`.
- **Per branch (renderer).** Lognormal sd per pen. Branches are SG1 strokes, or RC1 skeleton branches until SG1 exists, or components as the fallback.
- **Branch ends.** For each endpoint, take the inward direction v over the first 0.08 em: **START** if `v·(1, 1.5) > 0`, else **END**. This is right for 横 竖 撇 点 捺 and wrong for 提, which is acceptable.
- **Arc length `g`.** Distance along the skeleton from each START: vectorized relaxation over the skeleton pixels, then propagated to stroke pixels with the RC1 labels. `D_end` is the same distance measured from END tips. Without a skeleton, fall back to projection onto the component's principal axis.
- **Profile:**
  - `ρ_press = 1 + A_s·σ_s·exp(−g/(0.05h)) + A_e·σ_e·exp(−D_end/(0.07h))`
  - start style σ_s: +1 press / −1 flying (density only) / 0
  - end style σ_e: −1 taper / +1 pause / 0
  - style probabilities: neat press 0.35, flying 0.20; messy press 0.15, flying 0.45; interpolate on v
- **Width taper.** Only END tips of branches longer than 0.25 h: `W *= max(0.55, smoothstep(0, 0.07h, D_end))` at p `taper_p` for blunt tips. Pointed font tips (RC1) always keep their taper. Branch ends that run into junctions never taper.
- **Direction:** `ρ *= 1 + 0.06·cos(angle(travel, (0.3, 1)))`, so downstrokes are heavier.
- **Along-stroke noise:** `ρ_along = 1 + a_s·noise1d(g/(0.4h))`, cosine-interpolated random knots.
- **Pressure to width:** `W *= 1 + k_w·(p − 1)`; pressure to density: `ρ *= clip(1 + k_d·(p − 1), 0.2, 1.6)`.

| kwarg | unit | ballpoint | gel | fountain | pencil |
|---|---|---|---|---|---|
| `ink_depth_sigma` (legacy, per glyph log-sd), neat ×0.8 / casual ×1 / messy ×1.3 | log-sd | 0.04 | 0.025 | 0.05 | 0.06 |
| `branch_density_sigma` (internal per pen) | log-sd | 0.06 | 0.03 | 0.08 | 0.08 |
| `along_density_sigma` a_s (internal) | ratio | 0.07 | 0.03 | 0.10 | 0.12 |
| width / density gains k_w / k_d (internal) | ratio | 0.25 / 0.8 | 0.35 / 0.25 | 0.5 / 0.3 | 0.35 / 1.0 |

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `ink_drift_sigma` | log-sd | 0.05 | 0.05 | 0.05 |
| `pressure_strength` (A_s / A_e) | ratio | 0.20 / 0.25 | 0.20 / 0.25 | 0.20 / 0.25 |
| `taper_p` (blunt END tips) | prob | 0.25 | 0.45 | 0.65 |

**Cost:** under 0.5 ms per glyph at render time. The arc length is cached.

**Overdo risk:**
- The per-glyph, per-branch and along-stroke terms combined must stay at or below a total log-sd of about 0.12; above that the page looks like failing inkjet.
- A needle-thin stroke *start* is a glaring tell, so only END tips taper.
- A width taper below 0.55 aliases.

### IC4 — Crossing darkening, corner pooling, rare blobs

**Tell fixed:** Crossings inside one component (十 井 木) are a single coverage and never darken the way real double passes do. 折 corners show no pooling. A real ballpoint page also has an occasional dark blob.

**Algorithm.**

- **Crossings:** at skeleton nodes of degree ≥ 3 (X/T from SG1), the overlap disc is where two branch tubes `hw_t − dist_to_centerline` intersect. Add depth `q += crossing_darken·c` inside it. The IC2 overlap law then saturates gel naturally.
- **Corners:** where the skeleton turns more than 55° within 0.06 em, `ρ *= 1 + c_J` within 1.2·hw, and `W *= 1 + 0.3·c_J`.
- **Blobs:** per component, p `blob_rate`, ×2 for the first stroke after a long lift (line start, after punctuation).
  - Location: END tip 45 %, START 40 %, corner 15 %.
  - Shape: an ellipse with semi-axes a = U(1.1, 1.8)·hw_pen and b = U(0.8, 1.1)·a, along the travel direction, offset 0.3·hw_pen to one side. Merge it by smooth union in `S`: `smax(u, v) = max(u, v) + relu(k − |u − v|)²/(4k)` with k = 1 px. Inside, `ρ *= U(1.4, 1.8)`.
  - At p 0.3, add a short tail 1–2·hw_pen long at ρ 1.3.

| kwarg | unit | ballpoint | gel | fountain | pencil |
|---|---|---|---|---|---|
| `crossing_darken` | depth | 0.35 | 0.15 | 0.6 | 0.3 |
| corner c_J (internal) | ratio | 0.12 | 0.05 | 0.25 | 0.2 |
| `blob_rate` (per component; `pen_quality` good ×0.4 / cheap ×3) | prob | 0.004 | 0.003 | 0 | 0 |

These do not vary by preset.

**Cost:** under 0.3 ms per glyph; the junction geometry is cached.

**Overdo risk:** At 0.015 per component, blobs come to about 25 per page, which reads as splatter or a font defect. A crossing gain that is too high gives black dots at every crossing.

### IC5 — Polyline pen renderer (procedural marks)

**Tell fixed:** Font punctuation, strikes drawn with `ImageDraw` (not antialiased, stair-stepped at 1–3 px), dashes made of two glyphs, and ligatures: none of them match the glyph edges or the ink model.

**Algorithm.**

- Input: points P (N,2) in page px, a half-width per vertex, a density per vertex.
- For each segment, inside its own bbox slice (+ hw + 2 px):
  - `t = clip(((X−ax)·dx + (Y−ay)·dy)/|d|², 0, 1)`
  - `dist = hypot(X − ax − t·dx, Y − ay − t·dy)`
  - `S_seg = lerp(hw_a, hw_b, t) − dist`
  - fold into the canvas with `np.maximum` (one stroke does not darken itself)
- Coverage uses the same ramp as RC3. Round caps come for free. Output `c` and `q` into IC2 like a glyph.
- Process in chunks when there are more than 2e6 pixel-segment pairs.
- Used by: LY9 punctuation, ——/……, FX5 strikes, scribbles, carets, tape edges, GT9 links and ticks, GT7 repeat marks, P2 annotations (underline, circle).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| none | | | | |

**Cost:** about 0.3 ms per punctuation tile and 2–6 ms per scribble.

**Overdo risk:** A mark wider than the pen is physically impossible. Keep widths at 0.9–1.15·w_pen except for the hairlines.

### IC6 — Ballpoint faint starts, skips and retrace (rare by default)

**Tell fixed:** Perfectly continuous ink. Inkless or faint starts and skips are classic ballpoint morphology.

**Algorithm.**

- **Faint start**, START tips only, p by `pen_quality`: over g0 = U(0.15, 0.5) mm, ρ ramps from U(0.35, 0.6) up to 1. Inside the ramp, speckle with `ρ = max(ρ, 0.6·smoothstep(q85 − 0.2, q85 + 0.2, H_page))`.
- **Skips:** expected count per 100 characters. Pick random branches that are straight (chord/length > 0.9), longer than 0.25 h, and away from tips by 1.5·w_pen. Multiply ρ by U(0.15, 0.5) over a span of 0.04–0.08 h along g, with 1 px soft ends. Never on dots. Seeded per glyph instance, so identical characters skip differently.
- **Retrace:** at p 0.4 after a skip or faint start, render the branch again offset by 0.3–0.8·w_pen perpendicular, rotated 1–2°, at ρ 0.9, summed into Q.
- Gel uses the ballpoint rates ×0.2 with no speckle. Fountain has a hard start (0.6 → 1 over 1 mm) after a long pause only.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `pen_quality` | str | `"normal"` | `"normal"` | `"normal"` |
| faint-start p (good / normal / cheap) | prob per START | 0.01 / 0.03 / 0.10 | same | same |
| `skip_rate` | per 100 chars | 0 | 0.5 | 1.0 |

`skip_rate` is ×2 for the rushed style and ×3 for cheap pens.

**Cost:** under 0.2 ms per glyph.

**Overdo risk:** Frequent gaps look like a broken font or a bad scan. The same skip in every copy of a character exposes the generator.

### IC7 — Page-locked edge texture: width wobble, roughness, wet-ink feathering

**Tell fixed:** Vector-smooth, constant-width edges at 100 % zoom. Wet ink on absorbent 作文纸 needs fibrous edges. Edge noise generated in glyph space repeats on identical characters.

**Algorithm.**

1. **Fiber tile**, built once per process from `PAPER_STREAM`: a 1024² float32 tile at output resolution. Combine an FFT annulus of noise with periods of 3–10 px and about 4000 Pillow fiber lines 8–30 px long, 60 % of them within ±25° of the machine direction, blurred with `GaussianBlur(0.6)` on `'L'`. Normalize. Each page gets a random offset and a random 90° turn or flip.
2. Sample the tile at **page** coordinates.
3. **Width wobble** (ballpoint and pencil): `hw_t *= 1 + 0.05·noise1d(arc/2 mm)`.
4. **Roughness:** `S_new += r·clip(F, −2.5, 2.5)`.
5. **Feathering** (fountain or rollerball, only when paper absorbency ≥ 1.5): `S_new += f·relu(F − 1.2)·smoothstep(−(f + 1.5), −(f + 0.5), S_new)`. Fountain bleed: `edge_softness += 0.25·absorbency`.

| kwarg | unit | ballpoint | gel | rollerball | fountain | pencil |
|---|---|---|---|---|---|---|
| `edge_roughness` r | output px | 0.10 | 0.06 | 0.2 | 0.25 | 0.5 |
| feathering f (internal) | output px | 0 | 0 | 0.6 | 0.6 (cheap paper 1.2) | 0 |

These do not vary by preset.

**Cost:** about 0.3 s per process for the tile; about 0.3 ms per glyph for the lookup.

**Overdo risk:** r above 0.5 px looks like a fax. Feathering on ballpoint or gel is wrong, because those inks sit on top of the paper. Real scans have *soft* edges, not rough ones, so FX1's MTF matters more than roughness.

### IC8 — Pencil as a first-class medium

**Tell fixed:** Pencil drawn as grey ink. Real graphite breaks up locked to the paper grain, darkens and fills in under pressure, has soft edges, and the tip blunts as you write. Pencil is common in 小学 homework.

**Algorithm.**

- Use the paper tooth `H` from PA1, sampled at page coordinates: `H = normalize(0.6·H_a (periods 2–4 px, stretched 1.3× horizontally) + 0.4·H_b (periods 5–12 px))`.
- Deposition: `cov = smoothstep(θ − 0.7, θ + 0.7, H + 0.8·(p − 1)/0.2)` with `θ = Φ⁻¹(1 − f0)`; `ρ *= 0.4 + 0.6·cov`.
- Tmax 1.4. `edge_softness` 1.5 and `edge_roughness` 0.45.
- **Wear** (wood pencil): `m = 1 + 0.35·chars_since_sharpen/N_s`, with N_s ~ U(300, 800); width ×m and ρ ×1/sqrt(m). Once m > 1.2, reset with p 0.3 at a paragraph break. A mechanical pencil keeps m = 1.
- Smear: FX6. 1-bit output: Floyd–Steinberg dithering.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `pencil_grade` | str | `"HB"` (f0 0.65; 2H 0.5, 2B 0.78) | same | same |
| `pencil_type` | str | `"mechanical"` | same | same |

Colours: HB (100,100,106), 2B (72,72,78).

**Cost:** about 0.4 ms per glyph.

**Overdo risk:** Per-pixel white noise reads as salt-and-pepper. Too low an f0 makes HB on grainy paper unreadable.

### IC9 — Fountain pen and rollerball wet-ink model

**Tell fixed:** Fountain-pen output that looks identical to ballpoint. Many Chinese students write 作文 with a 钢笔 (round EF/F nib).

**Algorithm.**

- **Stroke direction** from the structure tensor of the *warped original* `S` (gradient products smoothed with a 3–5 px box), or from the skeleton tangent. Never use `S_new`, which would be circular.
- **Nib:** `W *= 1 + c_nib·(|sin(θ_t − θ_nib)| − 0.64)`; 0.64 is the mean of |sin|, so the average width is unchanged.
- **Shading:** `ρ *= 1 + S_c·(arc_to_END/L)^1.5`, with S_c varied ±30 % per branch.
- **Edge halo:** `ρ *= 1 + E·exp(−relu(S_new)/0.5 px)`.
- Overlaps follow the additive dye law (IC2).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `nib` | str | `"round"` (c_nib 0.08) | same | same |
| `nib_angle_deg` | deg | 30 | 30 | 30 |
| shading S_c (internal) | ratio | 0.15 (shading ink 0.3) | same | same |
| halo E (internal, 300 dpi) | ratio | fountain 0.08, rollerball 0.05, gel 0.02 | same | same |

Other nibs: `"stub"` (0.4) and `"meigong"` 美工笔 (0.8, angle 12°), only when chosen explicitly.

**Cost:** about 0.5 ms per glyph.

**Overdo risk:** A high c_nib on a non-calligraphic font gives odd thick diagonals. A halo above 0.15 at 300 dpi reads as an outline.

**Rejected or deferred (do not implement for v9):**
- Ballpoint burr striations: sub-pixel at 300 dpi. Revisit only as an opt-in single centre groove at ≥ 600 dpi.
- Pressure grooves and indented writing, previous-sheet impressions, fingerprints, ink cracking at creases, crumples in flatbed scans, coffee rings.

---

## 5. layout

### LY1 — Writer profile (one per document)

**Tell fixed:** Each page, or each module, behaves like a different person. Real writers have stable habits.

**Algorithm.** A picklable `Writer` NamedTuple, drawn once from `generator(entropy, WRITER_STREAM)` or from the `writer` seed, and shipped to the workers. Its fields:

- `slant_deg` ~ N(1.5, 1.5), clipped to [−3, 6]: x-shear, the lean of verticals.
- `rise_target_deg` ~ N(5, 1.5), clipped to [2, 8]. The applied value is `rise_extra = clip(rise_target − phi_font, −2, 4)`.
- `rot0_deg` ~ N(0, 0.8).
- `aspect` ~ N(0.97, 0.05), clipped to [0.88, 1.06].
- `char_gap` g0 ~ U(range per preset) (LY7).
- `tilt_deg` (blank paper, uphill) ~ N(+0.4, 0.6).
- `arc` c_w ~ N(0, 0.04)·h.
- Margin habit: steady p 0.5; creep right +U(0.005, 0.015) h per line, p 0.35; creep left −0.008 h per line, p 0.15.
- Radical habit N(1, 0.04); gap habit N(1, 0.15).
- Punctuation shape means: 。 radius ~ N(0.11, 0.015)·h clipped to [0.08, 0.15]; 。 aspect N(0.92, 0.06); counter-clockwise with p 0.8; comma tail length ~ U(0.15, 0.22)·h.
- `size_rel` (ink height relative to the rule pitch) ~ U(0.60, 0.72); grid fill (LY10).
- `rule_lift` ~ U(0.03, 0.10)·h.
- Correction style; handedness (right p 0.9).
- Speed-mapping slopes, each ×U(0.8, 1.2).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `writer` | int / str / Writer / None | None (derived from `seed`) | same | same |

Passing the same `writer` with different text seeds gives the same person.

**Cost:** negligible.

**Overdo risk:** Draws that are too wide make every document look like a different extreme. Keep the clips.

### LY2 — Speed/fatigue state v (drives every knob coherently)

**Tell fixed:**
- Knobs that vary independently give uncanny mixtures, such as wild positions with crisp serifs.
- No neat-to-messy fatigue.
- The legacy `t = chars/total` makes a 50-character note as messy at its end as the end of a 5000-character essay.

**Algorithm.**

- Per glyph: `v_t = v0 + Δ·P(n) + AR(1)(ρ 0.95, sd 0.04) + events`, with `P(n) = 1 − exp(−n_eff/N)`.
- Resets multiply P by: paragraph ×0.93, page ×0.9, writing session ×0.6. Each reset ramps in over 8 glyphs. Sessions are paragraph breaks with p 0.15 when the text is longer than 1500 characters; they also redraw the ink jump (IC3) and the tempo state.
- Events: the last 120 characters +0.1, ramped linearly (casual and messy only); repeat second copy +0.1; line end +0.05 over the last 3 advances (LY8).
- Frequency fluency (P1): +0.06 for the 100 most frequent characters, −0.06 for characters outside the 3000 most frequent.
- **Modulation** of every preset knob, with `Δv = v_t − v0`:
  - metric sigmas (stroke, elastic, baseline OU, glyph rotation, size) ×(1 + 1.5·Δv)
  - topology probabilities (gap, open corner, ligature, tick, taper, skip) ×(1 + 3·Δv^1.5), capped at 2× the preset value
  - size ×(1 + 0.3·Δv); x-scale ×(1 − 0.4·Δv); slant +3°·Δv; gap +0.15h·Δv; density −0.1·Δv; correction rate ×(1 + 4·Δv)

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `speed` (v0) | 0–1 | 0.05 | 0.30 | 0.55 |
| `fatigue` (Δ = v1 − v0; changed meaning, legacy 0 → off) | 0–0.2 | 0.07 | 0.12 | 0.13 |
| `fatigue_length` N | chars | 4000 | 1500 | 700 |

An optional `rushed` preset uses v0 0.72, Δ 0.18, N 500.

**Cost:** negligible.

**Overdo risk:** Δ above 0.2 looks like two writers on one page. Resets that are too abrupt cause visible jumps, hence the ramps.

### LY3 — Correlated glyph state: the global affine of each glyph

**Tell fixed:** Independent per-character dice (the 8.x model) read as "every glyph randomized separately". Real variation is smooth and correlated, with slow drift and clause-level swings. Fonts also have perfectly horizontal 横, while real 横 rise to the right.

**Algorithm.**

- **Slow state** z_slow = [size, gap, rot, sloppy]: AR(1) per char with ρ 0.97, correlation size–gap +0.3 and size–sloppy +0.3 (`eps = rng.standard_normal((n, 4)) @ chol.T`). ×0.7 at a paragraph start; redrawn with 50 % carry at a page start.
- **Fast state** for size and gap, per clause (split at punctuation, plus random cuts with mean length 6 characters): ρ 0.5 to the previous clause.
- **White noise** per char.
- **Variance shares:**

  | quantity | slow | fast | white |
  |---|---|---|---|
  | size | 0.45 | 0.15 | 0.40 |
  | rotation | 0.35 | – | 0.65 |
  | gap | 0.30 | 0.30 | 0.40 |

  Scaled to the §0.3 targets.
- **Glyph record:**
  - `scale = s_base · s_complexity (LY4) · (1 + size_noise) · speed term`
  - `x_scale ×= aspect_w · wide-glyph factor · squeeze (LY8)`
  - `rot = rot0 + rot_noise + 0.6·local baseline slope (LY5)`
  - `x_shear = tan(slant_w + N(0, slant_sigma))`
  - `y_shear = tan(rise_extra + N(0, rise_sigma_deg))`: horizontals stay parallel and verticals stay vertical
  - `perturb_mult = exp(0.25·z_sloppy)`
- **Pivot:** (ink-centre x, centre y of the virtual square) on every paper type. The square's bottom sits on the rule (ruled paper) or on the baseline curve (blank paper); grid uses LY10.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `size_sigma` (total CV) | ratio | 0.03 | 0.045 | 0.06 |
| `font_size_sigma` (legacy: white share, px) | px | budget | budget | budget |
| `rotation_sigma_deg` (total; legacy `char_rotation_sigma` sets the white share in rad) | deg | 0.8 | 1.2 | 2.0 |
| `slant` (legacy shear) | tan | None → writer | None | None |
| `slant_sigma` (legacy) | tan | 0.012 | 0.017 | 0.026 |
| `rise_deg` | deg | None → writer target | None | None |
| `rise_sigma_deg` | deg | 0.8 | 1.0 | 1.3 |
| `aspect` | ratio | None → writer | None | None |
| `tempo_correlation` | ρ slow | 0.97 | 0.97 | 0.97 |

**Cost:** about 2 µs per glyph.

**Overdo risk:**
- ρ above 0.99 gives visible waves of big then small text.
- Rise on top of the font's own rise produces italic-looking text; it must be applied as a residual.
- Per-character slant pulsing makes vertical strokes wobble.

### LY4 — Complexity-aware size (residual against the font)

**Tell fixed:** A font fills the same box for 一/口/人 as for 戴/囊. Real writers make simple characters smaller and complex ones slightly larger. Many handwriting fonts already do this (test font slope 0.19: 口 0.50 em, 楼 0.92 em), and doubling the effect looks like mixed font sizes.

**Algorithm.**

- `gamma_eff = clip(complexity_gamma − k_font, 0, 0.15)`.
- `s_c = clip((c/c_med)^gamma_eff, 0.80, 1.08)`.
- Flat glyphs (ink aspect > 3: 一 二 丨): long axis ×0.88, total floor 0.78.
- Wide glyphs (aspect > 1.15): x ×(1.15/aspect)^0.3.
- Grid layout: gamma ×0.6.
- Punctuation, Latin and digits are excluded.
- Feed `s_c` into LY7's advance.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `complexity_gamma` (target curve) | exponent | 0.18 | 0.22 | 0.26 |

**Cost:** free; `c` is cached.

**Overdo risk:** An effective gamma above 0.15 looks like mixed font sizes. Shrinking 一 too far turns it into a dash.

### LY5 — Baseline model: line tilt, bow, hand shifts, per-character OU

**Tell fixed:** Ruler-straight parallel lines, identical pitch, and per-character "bouncing" white noise. This is the biggest tell at normal viewing distance.

**Algorithm.**

- **Blank paper.** Per line i: `θ_i = tilt_doc + trend·i_page + d_i`, with d_i AR(1) (ρ 0.85, sd `line_tilt_sigma`) and trend ~ N(0, 0.04°) per line per page.
  - Bow: `c_i·u²` with `c_i = c_w + N(0, line_bow·h)` and `u = (x − x0)/line_len`, plus 2–3 incommensurate sines (λ ~ U(4, 14)·h) with total sd 0.02 h.
  - 0–2 hand-shift breakpoints per line, spaced U(8, 14)·h apart. Each adds a step N(0, 0.015h), a slope change N(0, 0.3°) and a pause of +U(0, 0.05)·h in the advance.
  - Per char: OU with κ 0.25 (70 % of the residual budget) plus white noise (30 %), applied to the virtual-square centre.
- **Ruled paper.** Put the font-level `ink_bottom_ref` (not each glyph's own ink) at `rule_y − rule_lift`. Per-line offset N(0, 0.02h), tilt sd 0.1°, OU sd 0.01 h. About 5 % of glyphs may touch the rule. Descenders are clamped above the next rule.
- **Grid paper:** row tilt is 0; see LY10.
- **Collision guard** (blank paper): sample 8 x positions; if the clearance between line i's highest ink and line i−1's lowest ink is under 0.12 h, pull θ_i back toward parallel.
- **Pitch** (blank paper only): AR(1) with ρ 0.6 and sd `line_pitch_sigma`.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `line_tilt_deg` (doc mean, uphill) | deg | None → writer | None | None |
| `line_tilt_sigma` (legacy, per-line AR sd) | rad | 0.0035 | 0.0052 | 0.0087 |
| `line_bow` | ×h | 0.02 | 0.03 | 0.04 |
| `baseline_drift_sigma` (legacy: OU stationary sd) | ×fs | 0.018 | 0.025 | 0.036 |
| `line_spacing_sigma` (legacy: per-char white sd) | ×fs | 0.012 | 0.016 | 0.023 |
| `line_pitch_sigma` | ×h | 0.02 | 0.03 | 0.04 |
| `rule_lift` | ×h | None → writer | None | None |

**Cost:** about 3 µs per glyph.

**Overdo risk:** Tilt above about 1.5° on blank paper makes lines collide. Visible crossing of the rule on ruled paper reads as a bug. A sine bow above 0.05 h looks synthetic.

### LY6 — Left-margin creep and ragged right

**Tell fixed:** A ruler-straight left edge (typeset look). A justified right edge, or a randomly ragged one with no human pattern.

**Algorithm.**

- `m_i = clamp(c·i_page, −0.3h, 0.6h) + e_i`, where c is the writer's creep habit and e_i is AR(1) with ρ 0.6 and sd `left_margin_sigma`.
- Reset e_i at p 0.06 per line and at every page start; the trend is halved on a new page.
- With a printed margin rule: `m_i ≥ rule_x + U(0.03, 0.08)·h` per document, with only 0.02 h of sd per line (writers hug the red line).
- Disabled in grid layout. Paragraph indents inherit m_i.
- Right edge: `R_i = R + N(0, right_edge_sigma·h)`, used only as the willingness boundary in LY8.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `left_margin_sigma` (legacy) | ×fs | 0.034 | 0.047 | 0.06 |
| `margin_creep` | ×h per line | None → writer | None | None |
| `right_edge_sigma` | ×h | 0.10 | 0.15 | 0.20 |

**Cost:** negligible.

**Overdo risk:** Uncapped creep slants the whole text block. Note that `m_i = ρ·m_{i−1} + c` saturates at c/(1−ρ) and never actually creeps, which is why the trend is linear in the line index.

### LY7 — Advances: partial cell equalization and class-pair gap table

**Tell fixed:** Fixed em advances look typeset, and full-em punctuation looks typeset. Pure ink-width advances make narrow characters (川 刂) collide and turn Chinese into proportional Latin.

**Algorithm.**

- Transform the cached 8-band ink profiles through the glyph's 2×2 layout matrix to get `ink_w'`.
- `w_eff = ink_w' + (1 − tightness)·(w_nom − ink_w')`, with `w_nom = 0.95·h·scale`.
- `advance = w_eff + gap + rhythm terms (LY3 gap state, LY5 pauses)`.
- Gap table, in h:

  | pair | gap (×h) |
  |---|---|
  | CJK → CJK | `char_gap` g0 (writer) |
  | CJK → ，。、 | 0.02 |
  | ，。、 → CJK | 0.18 |
  | ：；？！ → CJK | 0.25 |
  | CJK ↔ Latin/digit | 0.12 |
  | Latin word space | 0.35 ± 0.08 |
  | letter → letter | font advance ×0.95 |
  | digit → digit | font advance ×0.9 |
  | closing quote → CJK, CJK → opening quote | 0.10 |

- Clearance between neighbours, checked with the band profiles: at least −0.01 h for CJK and −0.03 h for Latin.
- A full-width space = w_nom + g0.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `tightness` (changed meaning: 0 = full cells, 1 = ink to ink) | 0–1 | 0.40 | 0.50 | 0.65 |
| `char_gap` | ×h | None → writer U(0.12, 0.20) | U(0.10, 0.18) | U(0.07, 0.15) |
| `gap_cv` (legacy `word_spacing_sigma` sets the white share) | ratio | 0.25 | 0.35 | 0.50 |
| `word_spacing` (legacy) | px | 0 | 0 | 0 |

`word_spacing` is added to the gap.

**Cost:** negligible.

**Overdo risk:** Tightness near 1 looks Western and proportional. Negative gaps make characters overlap.

### LY8 — Line ends: kinsoku, hanging punctuation, widow-aware squeeze

**Tell fixed:** Characters keep the same size right up to the edge; lines break mechanically; a comma can start a line. Real writers let punctuation hang into the margin and squeeze the last 1–2 characters mainly to avoid a widow.

**Algorithm.** When the next token would end beyond `R_i − slack`, with slack ~ U(0, 0.6)·h:

- (a) **Closing punctuation** (，。、；：？！”’）》 or a pair such as 。”) hangs: advance 0.3 h, scale 0.85, up to min(0.6·right margin, paper edge − 0.15 h, edge of a printed box). If it cannot hang, carry the previous CJK character to the next line with it.
- (b) **Squeeze** with p `squeeze_p` when the paragraph has at most 2 characters left or the next token is forbidden at line start; otherwise with p `squeeze_p_other`.
  - First take up to 70 % of the last 3 gaps.
  - Then compress the last 1–2 glyphs (weights 0.35/0.65): `sx ≥ 0.82` and `sy = 1 − 0.4(1 − sx)`. Squeezed glyphs rise 0.015 h and rotate +0.7° uphill.
- (c) Otherwise **break**.
- Opening quotes and brackets never end a line. Latin words are atomic: squeeze only if the overflow is under 0.2 of the word width, and hyphen-split only words longer than 60 % of the line.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `hang_punctuation` | bool | True | True | True |
| `squeeze_p` (widow or kinsoku case) | prob | 0.7 | 0.7 | 0.7 |
| `squeeze_p_other` | prob | 0.05 | 0.08 | 0.12 |
| `start_chars` / `end_chars` (legacy) | str | unchanged defaults | | |

**Cost:** at most O(8) per line.

**Overdo risk:** Squeezing every line end becomes a pattern of its own. A scale below 0.8 looks like a different font size.

### LY9 — Punctuation: locale anchors, procedural marks, multi-cell dashes

**Tell fixed:** Font punctuation recurs about every 8 characters. It is too large, too perfect (a closed circle for 。), and placed inconsistently. ——/…… made from two glyphs leave a gap in the middle. Half-width ASCII punctuation between CJK characters renders as Latin.

**Algorithm.**

1. **Normalize:** between CJK neighbours, convert `,.;:?!()` to full-width; leave them alone inside Latin and digit runs. For zh-TW, convert “” to 「」.
2. **Anchors** as fractions of the slot (the vertical frame is the virtual square). For zh-CN horizontal text:

   | mark | anchor | size |
   |---|---|---|
   | ，。、． | (0.25, 0.82) | |
   | ；： | (0.30, 0.55) | colon dots at 0.35 and 0.75 of h |
   | ？！ | (0.35, 0.50) | height [0.70, 0.85] h |
   | “‘ | (0.72, 0.15) | |
   | ”’ | (0.28, 0.15) | |
   | 《（【 | x 0.65 | height 0.95 h |
   | 》）】 | x 0.35 | height 0.95 h |

   zh-TW centres ，。、 at (0.5, 0.5). Anchor jitter 0.03 h. Align by the cached ink centre.
3. **Procedural marks** (IC5, using the writer means from LY1):
   - 。 is an elliptical arc with radius r_w·N(1, 0.10), aspect from the writer, starting at the top, sweeping U(300°, 380°) with the radius shrinking 10 %, 24 points. Diameter clamped to [0.20, 0.30]·h.
   - ， is a dab 1.4·w_pen long, then a curved tail of length L_w·N(1, 0.1) heading 200–235° clockwise from +x (down-left), width tapering 1.0 → 0.35. Height clamped to [0.25, 0.35]·h.
   - 、 runs from upper-left to lower-right at 35–50° below horizontal, widening 0.8 → 1.1·w_pen. Length [0.22, 0.30]·h.
   - ：； dots are dashes 0.02–0.04·h long at random angles, diameter at least 1.2·w_pen; the lower part of ； is a small ，.
   - “” are pairs of ticks 0.08–0.10·h long.
   - ！？《》（） keep the font glyph, size-clamped, with 1.5× instance noise.
4. **Shared-slot pairs** (advance 0.55 h): 。” ，” ！” ？” ：“ ”。 ”，.
5. **—— and ……**
   - —— is one polyline 1.8–2.0 slots long at the square's mid-height. Width w_pen×U(0.9, 1.1), slope N(0, 0.8°), wobble 0.008 h, a little thicker over the first 0.05 h.
   - …… is 6 dots (3 dots at p 0.2 in messy) across 2 slots. Each dot has diameter max(1.2·w_pen, 0.05h) and is a tiny dash; spacing jitter 0.025 h; at p 0.4 the dots split 3+3 with a wider gap in the middle.
   - Both are atomic for line breaking and never split.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `punctuation_locale` | str | `"zh-CN"` | same | same |
| `procedural_punctuation` | bool | True | True | True |
| `punctuation_size_sigma` (instance) | ratio | 0.08 | 0.10 | 0.13 |
| `fullwidth_punctuation` | bool | True | True | True |

Instance angle sd is 8°.

**Cost:** about 0.3 ms per mark.

**Overdo risk:**
- An opening quote in the wrong corner is an instant cultural tell.
- A comma tail pointing anywhere but down-left looks foreign.
- Drawing every mark's size independently loses writer consistency, which is why the shape means sit in LY1.
- A 。 that is too round or too large looks fake again.

### LY10 — Grid-paper placement (作文纸, 田字格, 米字格)

**Tell fixed:**
- Characters perfectly centred and the same size in every cell.
- Punctuation at the start of a row.
- An ellipsis split across rows.
- Digits taking a whole cell each.

**Algorithm.**

- **Size:** base scale so the font's h = fill·cell, then × complexity (gamma ×0.6) × LY3 state. Clamp the transformed ink bbox to 0.95 cell.
- **Align** the ink centre to the cell centre plus offsets: document bias x ~ N(−0.01, 0.02) cell, y ~ N(+0.015, 0.02) cell (slightly low); row OU ρ 0.7, sd 0.025 cell; per char N(0, grid_offset_sigma).
- Rotation sd 1.0° plus the writer's rot0 and rise.
- **Punctuation** goes in its own cell, lower-left quadrant (by locale). At a row start: at p 0.6 it hangs outside the right border, 0.15 cell past it; at p 0.4 it shares the last cell (that character shifted −0.12 cell and scaled ×0.92, the mark at the lower right).
- ——/…… take 2 cells; if only 1 cell remains, end the row and leave it empty.
- Digits and Latin go 2 per cell at scale 0.6, centred at 0.27 and 0.73 of the cell.
- Paragraph indent is exactly 2 empty cells; a paragraph's trailing cells stay empty. The title row is centred ±0–2 cells.
- Cell centres come from PA2.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `layout` (existing) | str | `"grid"` when the paper is a grid | | |
| `grid_cell` (existing) | px | from paper | | |
| `grid_fill` | ratio | None → writer U(0.70, 0.80) 作文纸 / U(0.78, 0.88) 田字格 | same | same |
| `grid_offset_sigma` | ×cell | 0.021 | 0.03 | 0.042 |

**Cost:** negligible.

**Overdo risk:** Offsets above about 0.06 cell look sloppy rather than human, since grid writers are fairly precise. A fill above 0.9 touches the lines. Sizing by the ink's long side would make 一 fill the cell, which is why the base is h.

### LY11 — Ruled-paper fit and physical scale

**Tell fixed:** The wrong relative scale of characters, strokes and rules gives a fake away at once. With "font size 100" on A4 at 300 dpi, characters are 8.5 mm tall, much too big.

**Algorithm.** When `font_size` is None and the paper defines a pitch, set the ink height h = writer `size_rel` × pitch (0.60–0.72) and derive `font_size = h / (h_font/fs)`. On blank paper, the default ink height is 5.5 mm (casual).

Stationery defaults:

| paper | pitch / cell | character ink height |
|---|---|---|
| 作业本 lined, 16K/B5 184×260 mm | 8.5 mm | 0.60–0.72 of the pitch |
| A4 lined | 8 mm | same |
| 作文纸 | 8 mm cells, 3 mm row gap, 20×20 | fill 0.70–0.80 |
| 田字格 / 米字格 | 12–16 mm | fill 0.78–0.88 |

Warn when h > 9 mm on lined or blank paper. Sample on an ss=2 canvas when h < 48 px (RC3).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `size_from_ruling` | bool | True | True | True |
| `char_height_mm` (blank paper) | mm | 5.0 | 5.5 | 6.0 |

**Cost:** negligible.

**Overdo risk:** A user-set font size overrides all of this; the warning is enough.

### LY12 — Paragraph and page structure, document formats

**Tell fixed:** Exact indents, constant pitch, mechanical page ends. The missing letter and essay conventions are a stronger whole-page tell than any texture.

**Algorithm.**

- Flow indent = 2 slots (2·(w_nom + g0)) + N(0, 0.08h); at p 0.08 use 1.5 or 2.5 slots.
- No blank line between paragraphs by default. On blank paper add extra pitch N(0.08, 0.04)·h.
- Widow fit: if at most 1 line would spill onto a new page, at p 0.3 squeeze it into the bottom margin (pitch ×0.88, scale ×0.95), only where that area is writable.
- Top margin jitter N(0, 0.15h) on blank paper. On ruled paper, start on the 2nd rule at p 0.2.
- A form feed forces a page break and applies the LY2 page reset.
- **P2 formats** via `document`:
  - `letter`: 称呼 flush left with a colon; body indented; 此致 indented 2 characters and 敬礼 flush left on the next line; name and date right-aligned with an imprecise right edge, N(0, 0.3h).
  - `essay`: title centred in row 1, name row.
  - `homework`: question numbers 1. (2) ① with hanging indent; header fields.
  - `notes`: allows ditto marks and session ink changes.
  - Annotations (underline, wavy underline, circle, box) via light markup, drawn with IC5.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `paragraph_indent` (legacy) | px | None → 2 slots | same | same |
| `paragraph_spacing` (legacy) | px | 0 | 0 | 0 |
| `document` | str | None | None | None |

**Cost:** negligible.

**Overdo risk:** Never write into the printed area of 作文纸 footers or headers.

### LY13 — Mixed script: digits and Latin

**Tell fixed:** Handwriting fonts ship oversized or misaligned Latin and digits, and they sit upright like the CJK. Dates, list numbers and math homework then look typeset.

**Algorithm.**

- Rescale per font from RC2: digit height 0.62–0.70·h and Latin x-height 0.45–0.50·h, bottoms on `ink_bottom_ref` − 0.02 h.
- Extra slant N(latin_slant_deg, 4°).
- Per-component jitter at casual sd.
- CJK ↔ digit gap 0.12 h; tight inside numbers (2023年, 第3题).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `latin_slant_deg` | deg | 6 | 8 | 10 |
| `digit_height` | ×h | 0.66 | 0.66 | 0.66 |

**Cost:** negligible.

**Overdo risk:** Slanted Latin with upright CJK beyond 12° of difference looks like two writers.

### LY14 — Font mixing by character identity, plus fallback normalization

**Tell fixed:** Mixing fonts per occurrence looks like two writers alternating. A fallback glyph for a missing character stands out as print.

**Algorithm.**

- The primary font for each char is chosen from `CHAR_HABIT`: it is used at p `font_primary_p`, with occasional alternates drawn only from fonts that pass the RC2 compatibility check.
- Normalize every font, fallbacks included: scale to a common h; RC3 equalizes stroke width; the rise and size curve are applied as residuals per font; density is matched per font ink area.
- P2: a compatible 行楷 font, if present, may serve the 100 most frequent characters, with p rising with v.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `font_mix` | str | `"per_char"` | same | same |
| `font_primary_p` | prob | 0.9 | 0.85 | 0.8 |
| `fallback_fonts` (existing) | fonts | | | |

`font_mix="per_occurrence"` keeps the 8.x behaviour.

**Cost:** negligible.

**Overdo risk:** Incompatible fonts produce a ransom-note look; the check must gate them.

### LY15 — Vertical writing (竖排) refinements (P2; the engine already has `vertical`)

**Tell fixed:** Plumb columns, horizontal punctuation positions, upright Latin.

**Algorithm.** A transposed flow that reuses LY5 (column lean sd 0.4°, column offset AR(1) ρ 0.7 sd 0.04 h, one hand-shift per column), LY8 (crowding at the column bottom, hang up to 0.3 h) and kinsoku.

- Punctuation by locale: zh-CN puts ，。 at the upper right (0.75, 0.25).
- Quotes: use ﹁﹂﹃﹄ when the font has them; otherwise draw corner brackets with IC5.
- Brackets: （） rotated 90°.
- Latin words rotate as a run; 1–2 digits sit upright in one cell (tate-chu-yoko).

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `vertical` (existing) | bool | False | False | False |

**Cost:** negligible.

**Overdo risk:** A punctuation mark in the wrong quadrant; columns converging.

---

## 6. page-post

### PP1 — Document-level coherence and per-page seeding

**Tell fixed:** Pages that look like different paper, pens or scanners, or the reverse: identical noise tiles on every page. Real multi-page scans share one device signature; glass dust stays at the same image coordinates while skew changes per page.

**Algorithm.**

- **Session dict**, drawn once in the main process from `DEVICE_STREAM` and picklable:
  - paper preset and base colour; pen and ink
  - device: scanner tone branch, CIS delta, gain profiles, lid colour, JPEG q, glass dust list in image coordinates, ADF streak columns
  - or, for a phone: desk, light direction, colour temperature, ISP parameters
- **Per page**, `generator(entropy, DEVICE_STREAM, page)` draws skew and offset, shadow (light direction ±10°, exposure ±5 %), wear, and a fresh paper texture.
- Ink baseline drifts −2 to −5 % per 10 pages, with a new-pen jump at p 0.2.
- Each `PageDraft` carries the glyph records of page n+1 for PP2.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| none (follows `seed`) | | | | |

**Cost:** negligible.

**Overdo risk:** Dust that moves with the paper skew; reused texture tiles.

### PP2 — Show-through from the back of the sheet

**Tell fixed:** A sheet with nothing behind it. Thin 作业本 or letter paper shows a faint, mirrored, blurred ghost of the back side (透印) and the back's rulings.

**Algorithm.**

1. **Is the back written?** Decided once per document (`back_written`): p 0.6 on notebook ruling and grids, 0.35 on blank paper and on letter-type sheets (信纸, 检讨书 paper: rules 9.3 mm or more apart, or closed by frame rules on both sides, no grid), which are printed and written on one side.
2. **Back content.** Synthesized from this page's own ink coverage at 1/2 resolution, so it is the same hand at the same size but a different page: the full text lines are cut into strips and laid out afresh, every source line used once before any repeats, each reused strip rolled to start at a random place (a blot never ghosts twice in one column). The block gets its own margin (3–8 mm), its own first and last line, paragraph indents and short last lines; signatures and dates are never reused in place. (Re-rendering page n+1 would be better for double-sided documents; the effect does not get that page.)
3. Mirror about the vertical axis.
4. **Registration offset.** `show_through_shift` None: 0 line pitches on ruled paper (the same rules on both sides, so the back's rules hide behind the front's), U(0, 1) pitch on blank paper; plus N(0, 0.4 mm) vertical, N(0, 1 mm) horizontal, rotation N(0, 0.15°).
5. **Diffusion:** blur sigma 0.25–0.4 mm.
6. Desaturate: `k_show = 0.4·k_ink + 0.6·mean(k_ink)`.
7. `T_show = exp(−k_show·s·C_back_blur)`, multiplied into `out_lin` before the capture model. A sheet photographed on a desk is lit from the front only: s × 0.55 on a white desk, 0.45 grey, 0.4 wood, 0.15 dark.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `show_through` | strength s or None → from `paper_gsm` | auto | auto | auto |

Auto strengths: 80 gsm copy paper 0.02–0.035; 60–70 gsm notebook 0.04–0.07; thin 草稿纸 0.08–0.12. A black-lid scan or backlit photo multiplies by 1.8.

**Cost:** about 0.1–0.2 s per page.

**Overdo risk:** Too strong looks like wet paper or doubled text. Blurring too little makes the mirrored text readable. Mirroring the *front* text itself is a giveaway.

### PP3 — Tell-metrics audit and calibration harness (development tool)

**Tell fixed:** It guards against both failure modes: output that is still font-like, and output that is over-randomized.

**Algorithm.** `python -m handright audit` (or `--audit`) computes from the layout records and the page C layer:

- (a) **Repeat similarity:** for each character with at least 4 instances, crop by layout bbox at 48×48, blur with sigma 1 px, align each pair by numpy FFT phase correlation (sub-pixel peak), and compute NCC. Report the median and the 95th percentile; flag anything above 0.95.
- (b) **Vertical residual** about a per-line line-plus-quadratic fit: centre on blank paper, bottom on ruled paper. Also the line tilt sd.
- (c) Gap CV and height CV.
- (d) Interior density sd (C > 0.9).
- (e) Edge 10–90 % rise in px after the capture model (real 300 dpi scans: 1.5–2.5 px).
- (f) Right-edge raggedness / h.
- (g) Paper median and std, ruling peak contrast ΔL*, flat-field noise std.

Compare each to the preset's band (§0.3) and warn. The same script run on 3 or more real scans per preset sets the bands, which are stored with the preset.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| CLI only | | | | |

**Cost:** 0.1–0.5 s per page, opt-in.

**Overdo risk:** Tuning to the numbers instead of looking at pages.

---

## 7. paper

### PA1 — Procedural paper substrate and tooth map

**Tell fixed:** A perfectly uniform background is the largest tell in phone output and visible on zoom in scans. The tooth map is also what couples the paper to the ink (IC2 grain, IC6 speckle, IC8 pencil).

**Algorithm.**

- **Formation:** three octaves of standard-normal noise on grids with cells of 1.5, 4 and 12 mm (always in mm, never in font units), stretched 1.5:1 along the machine direction (vertical). Upsample with `Image.fromarray(...,'F').resize(BICUBIC)` and weight 1 / 0.7 / 0.5.
- **Grain:** white noise generated at 1/1.5 resolution and upsampled, sd 0.003.
- **Total texture std** after composition: 0.8–1.5 sRGB levels near white. Calibrate on measured sRGB std.
- **Inclusions:** dark specks drawn with `ImageDraw.ellipse` at 4× and BOX-downsampled, darkness 10–40 %: 0–6 per page on copy paper, 40–150 on recycled. Recycled and newsprint also get 50–300 visible flecks 0.3–1.5 mm long (grey or coloured, 8–25 % dark). No fiber streaks on copy, notebook or 作文纸 paper; they read as brushed metal.
- `P_lin = lin(base)·(1 + field)`.
- `H_map = normalize(grain + 0.5·fine formation)` ∈ [0, 1].
- Fresh per page from `PAPER_STREAM` (under 0.1 s); never tiled.
- A user `background` image skips the generator but is still multiplied in linear light; `H_map` then comes from its high-passed luminance.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `paper` | str / PaperSpec | `"lined"` | `"lined"` | `"lined"` |
| `paper_color` | preset / RGB | per paper | | |
| `paper_texture` | multiplier | 1.0 | 1.0 | 1.0 |
| `paper_gsm` | g/m² | 70 | 70 | 70 |

- `paper` values: `blank`, `grid`, `tianzige`, `mizige`, `zuowen`, `dotted`, `letter`. When `background` is given, `paper` defaults to None.
- `paper_color` presets: `copy` (246,245,241), `cream` 护眼 (244,240,220), `zuowen` (248,246,238), `recycled` (232,226,208), `newsprint` (228,224,212).
- `paper_texture` 0 = flat.
- `paper_gsm` drives show-through and absorbency.

**Cost:** about 0.1–0.2 s per page.

**Overdo risk:** Too much amplitude looks like cardboard or a dirty sheet. Formation coarser than about 20 mm reads as stains. Per-pixel noise looks digital. Do not boost amplitude to survive the scanner's auto-level; losing it there is realistic.

### PA2 — Printed ruling, grids and templates

**Tell fixed:** Rulings drawn with `ImageDraw` look like a Word table: crisp, saturated and aliased. Text that is not registered to the rules looks pasted on. Generic pages lack the printed details of real 作文纸 and 作业本.

**Algorithm.**

- **Coverage**, analytic and box-filtered. For horizontal lines with pitch s: `phase = (Y − X·tanθ − y0)/s` (broadcasting Y (H,1) against X (1,W)), `d = |phase − round(phase)|·s`, `cov = clip(w/2 + 0.5 − d, 0, 1)`. Vertical lines work the same way.
  - Dashed 田字格/米字格 guides: multiply by a 1-D on/off pattern with 0.5 px ramps, dash 1.5 mm, gap 1 mm, phase starting at the cell corner, at 50 % strength.
  - Diagonals: `d = |x·sinα − y·cosα − c|`.
- **Grid crossings:** `A_rule = max(cov_h, cov_v)·1.05`. One ink film does not overprint itself.
- **Imperfections:** per-line opacity N(1, 0.03); along-line modulation of at most 4 % on a 5–20 mm scale; fiber dropout `×clip(1 − 0.1·(1 − H_
map), 0, 1)`; print softness via `GaussianBlur(0.35)` on `'L'` (fine for a mask); block rotation θ ~ N(0, 0.08°) and offset ±1 mm relative to the paper cut.
- **Composite** as transmittance `T_rule = exp(−k_rule·opacity·A_rule)` under the ink (IC2), so pen strokes crossing a rule darken.
- **Calibrate opacity** so that the rule's peak contrast *after* the capture model is ΔL* 12–25 for blue-grey notebook lines and ΔL* 25–40 for red or green 作文纸/田字格 lines. With the reference colours below this usually means opacity 0.6–0.85.
- **Export geometry** to layout: rule y positions, margin-rule x, cell boxes and centres, 作文纸 row gaps, the printable area. LY5/LY6/LY10/LY11 consume it. The mirrored `A_rule` also feeds PP2.
- **Template details (P1):** generic header fields (班级 / 姓名 / 学号 / 日期 underlines, "No." / "Date" boxes), never a school or brand name. 作文纸: row gaps, small running counts (100, 200, …) at the right margin every 5 rows, a "20×20=400" footer and "第　页". 信纸: a ruled header band. Optional binder holes or a perforated edge for loose-leaf paper.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `line_pitch_mm` | mm | 8.5 | 8.5 | 8.5 |
| `cell_mm` (grid papers) | mm | 作文纸 8 (row gap 3); 田字格 14 | same | same |
| `rule_width_mm` | mm | 0.15 | 0.15 | 0.15 |
| `rule_color` | RGB at A=1 | per paper | same | same |
| `rule_opacity` | 0–1 | None → calibrated | same | same |
| `margin_rule` | bool | False (letter: True) | same | same |
| `template_details` | bool | True | True | True |

`rule_color` defaults: blue-grey (150,175,210); 作文纸 green (90,160,110); 田字格 red (225,110,110); margin red (220,80,80).

**Cost:** 30–60 ms per page.

**Overdo risk:**
- Full-opacity crisp lines look digital.
- Dropout above 0.15 reads as a dying printer.
- Visible rule tilt above 0.2° fights the handwriting baselines.
- If ink is lerped instead of multiplied, strokes look like they pass *behind* the rules.

### PA3 — Paper wear: torn edge, folds, binder holes (presets only)

**Tell fixed:** A pristine sheet with no history. A page torn out of a notebook (撕下来的作业纸) and a folded letter or 检讨书 are common and clearly visible.

**Algorithm.**

- **Torn edge** on 1 edge: perturb the paper mask edge by `|fbm1D(2–6 px)|·(3–8 px)`, plus a 1–2 px lighter fiber fringe. The scanner lid or the desk shows through the notches.
- **Folds** (half or tri-fold), as a coarse height map at 1/8 resolution with `h += a·(1 − exp(−|d|/w))` and a valley/mountain sign.
  - Flatbed: a crease line 1–2 px wide darkened 3–6 %, plus a 1 px highlight and a dirt band 0.15·h wide darkened 1–2 %.
  - Phone: feed h into the FX2 mesh and facet shading of ±2–6 %.
- **Binder holes** for loose-leaf paper: punched discs showing the background, with a 1 px shadow.
- Everything is off by default; only presets that imply wear turn it on.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `paper_edge` | str | `"cut"` | `"cut"` | `"cut"` |
| `fold` | str | None | None | None |

`paper_edge` also accepts `"torn"` and `"perforated"`; `fold` accepts `"half"` and `"tri"`.

**Cost:** 0.1–0.3 s per page when enabled.

**Overdo risk:** A distressed treasure-map look. A crumpled sheet in a flatbed scan contradicts the pressed-flat physics. Folds in identical positions on every page look procedural.

---

## 8. effects

### FX1 — Flatbed scanner and ADF model

**Tell fixed:** A page that is mathematically clean: axis-aligned, noise-free, evenly lit and losslessly sharp. Every real document a viewer receives was captured by a device.

**Algorithm.** Input: linear planar `out_lin` in paper space. Steps run in this order:

1. **Place and warp.** Skew θ ~ N(0, 0.35°), clipped to ±1.2°, plus a translation that leaves 0–0.6 % of the width as lid on 1–2 edges. A B5 page on an A4 platen goes into a corner.
   - Lid colour: sRGB 238–246, slightly cooler than the paper, with weak noise.
   - Paper mask: `ImageDraw.polygon` on `'L'`.
   - Edge shadow on the side away from the lamp only: a 1–3 px line 15–35 % darker plus a 4–10 px gradient.
   - Warp each channel with `Image.transform(AFFINE, BILINEAR)` on `'F'` (about 31 ms per channel).
2. **MTF blur in linear light:** a numpy separable Gaussian, sigma_x 0.55 px and sigma_y 0.7 px at 300 dpi, scaled with dpi. Alternatively BOX-downscale ×2 then BICUBIC-upscale on `'F'`.
3. **CIS misregistration** along the scan axis: `ch' = (1−f)·ch + f·np.roll(ch, ±1, axis=0)`, with R shifted by +δ and B by −δ.
4. **Illumination:** a column gain of 1 + 0.006·fbm1D(200 px), falling off 1.5 % within 3 % of each end of the sensor; row banding of 1 + 0.003·fbm1D(30–80 px); at p 0.3, one streak 1–2 columns wide and 2–5 % darker.
5. **Noise:** N(0, 0.004) linear plus fixed-pattern column offsets N(0, 0.4 levels).
6. **Encode to sRGB, then tone.** At p 0.6, background removal: white point 0.97·p90 of luma, so paper ends at 250–255. Otherwise, paper median U(228, 246) with a slight warm cast. Then gamma U(0.9, 1.1) and a mild S-curve `y += c·y(1−y)(2y−1)` with c 0.1–0.2. Apply with `Image.point`.
7. **Sharpen:** `UnsharpMask(radius 1.2–1.8, percent 40–70, threshold 2)`.
8. **Dust and hair** at fixed image coordinates per document (PP1):
   - specks: λ U(3, 12) per page, lognormal radius with median 0.5 px, darkness 0.2–0.7
   - hairs: λ 0.12 per page (at most 3), 3.5–14 mm long, 0.8–1.5 px wide, darkness 0.55–0.85: a 48-point polyline whose curvature wanders (fbm) with 1–2 kinks of N(0, 30°), tapering to 40 % width at both ends; the stretches lifted off the glass (a smooth 0–1 lift profile) are lighter and blurred 1–3 px. Drawn at 4× and downsampled.
9. **Mode:** colour; grayscale at p 0.35 (0.299R + 0.587G + 0.114B, then the LUT); or B/W (blur 0.6 px, add noise of 2 levels, threshold at 0.55 × paper level, which correctly makes light blue rules break up). Optionally resample to 200 dpi with LANCZOS.
10. **JPEG** round trip through BytesIO at q U(75, 92), subsampling 4:2:0, with dpi metadata only.

**ADF variant:** no lid sliver; 1–3 full-length streaks along the feed at p 0.4, in fixed columns per document; an aspect stretch along the feed of 1 + N(0, 0.004); skew N(0, 0.5°).

| kwarg (`Effect`) | unit | neat | casual | messy |
|---|---|---|---|---|
| `effect` preset | str | None (clean) | None | None |
| `scan_skew_deg` (sd) | deg | 0.35 | 0.35 | 0.35 |
| `scan_dpi` | dpi | 300 | 300 | 300 |
| `scan_mode` | str | `"color"` | same | same |
| `jpeg_quality` | int | U(75, 92) | same | same |
| `dust` | multiplier | 1.0 | 1.0 | 1.0 |

`effect` presets: `"scan"`, `"scan-gray"`, `"scan-bw"`, `"adf"`, `"mfp-pdf"`. `scan_mode` also accepts `"gray"` and `"bw"`.

**Cost:** about 0.5–0.8 s per A4 page.

**Overdo risk:**
- Skew of exactly 0, or above 1.2°, both look fake.
- Strong USM halos look like fax.
- A CIS fringe above 0.5 px looks like a broken scanner.
- Deliberately heavy degradation is itself a forensic red flag.
- Never skew the text separately from the rules.

#### FX1a — Laser-printed template (`print-scan`, `toner`)

The printed (non-ink) marks are made to look laser printed before the capture; handwriting is never touched. What happens depends on what was printed:

1. **Large areas** (what survives an opening of 1.2 mm of the density map against the page's paper colour, found at 1/4 resolution): colour areas of at least (4 mm)², closed by 3 mm over their neutral parts, are a **photo**; the rest are **grey fills** (header bars). Both get fine grain in the toner coverage, `c += 0.06·4c(1−c)·N` (nothing on paper white or in a solid, so no blotchy mottle). A photo prints like a colour laser: densities pulled 8–15 % toward their mean (desaturated), blacks rolled off above density 2.0 toward the toner maximum 3.4–3.9, C, M and Y grain apart. Never a grey halftone.
2. **Solid type and dark lines** (density above 1.2, plus 2 px around for the anti-aliased edge) stay solid: a laser prints solid black solid. Grain and density drift fade from full at the edges to 5 % in the solid.
3. **Thin light and mid-tone lines** (ruling, grids, light grey type: density 0.05–1.2 away from dark cores) are rebuilt as a clustered-dot screen at 106–175 lpi: K at 45° for grey, C, M and Y at 15°, 75° and 0° with 0.02–0.07 mm misregistration for coloured rules; the mean density is kept. Toner grain ±25 % and a 3 mm density drift ±6 % along them.
4. Stray toner dots beside lines and type, and a faint fog of specks on the paper.

Thin black form labels (1–2 px strokes at 300 dpi) scan at about sRGB 10–40, grey bars keep their level with fine even grain, a photo keeps its colours.

### FX2 — Phone-photo geometry: perspective, curvature, desk

**Tell fixed:** A flat rectangle with a 2-D warp looks pasted. Real handheld shots show keystone from camera pitch, a slightly bowed sheet whose text lines curve with it, an antialiased paper edge on a desk, and, for open notebooks, curvature near the spine.

**Algorithm.**

1. **Camera:** output frame 3024×4032; `f_px = 0.6·diag_px` (about 3000; a 26 mm-equivalent lens gives a horizontal FOV of about 53° on a portrait frame).
   - Pitch: top of the page recedes at p 0.8, with |pitch| U(3, 18)°.
   - Roll U(−4, 4)°, small yaw.
   - The page fills 85–98 % of the frame height; tight crops are common.
2. **v1 (P1): perspective only.** `Image.PERSPECTIVE` with 8 coefficients from `np.linalg.solve` on the 4 corner pairs, applied to each linear `'F'` channel and to an all-ones `'L'` mask (antialiased paper edge).
3. **v2 (P2): curvature.**
   - Height field on a coarse 33×45 vertex grid. Loose sheet: `A_bow·(1 − u²)` with A_bow U(0, 0.012)·W, plus curl U(0, 0.01)·W within 0.04·W of 0–2 edges. Notebook: `A·exp(−d_spine/(0.08W))` with A U(0.01, 0.03)·W, plus a gutter shadow and a strip of the facing page or the spine.
   - Inverse map per coarse output vertex: intersect the ray with z = 0 (inverse homography), then 3 fixed-point iterations of z = h(x_k, y_k) and re-intersection.
   - Build the `MESH` list of (output box, source quad in NW, SW, SE, NE order) and warp each `'F'` channel plus the mask (about 31 ms each).
   - Curvature shading on the coarse grid: `n = normalize(−∂h/∂x, −∂h/∂y, 1)` and `shade = (n·L)/(n0·L)`, ±2–6 %, warped with the same mesh.
4. **Desk** under the mask: flat white (215,212,205), grey, light wood or dark fabric (60,60,65), using low-contrast stretched noise (no procedural wood rings), or a user image. It is lit by the same light field as the paper and is never sharper than the paper.
5. **Contact shadow** proportional to the local lift h: 0–8 % on flat regions, up to 25 % under curled edges, blurred by about 0.5 % of W.

| kwarg (`Effect`) | unit | neat | casual | messy |
|---|---|---|---|---|
| `effect` preset | str | `"phone"`, `"phone-wechat"` | | |
| `camera_pitch_deg` | deg | U(3, 18), top recedes | same | same |
| `sheet_curl` | ×W | 0.006 | 0.008 | 0.012 |
| `desk` | str / image | `"white"` | same | same |

**Cost:** about 0.3–0.6 s per 12 MP frame.

**Overdo risk:**
- Large curvature looks like a 3-D cylinder render.
- Perspective without the matching lighting gradient looks pasted.
- An aliased paper edge is an instant tell.
- Procedural wood rings look CG.

### FX3 — Phone lighting and camera ISP

**Tell fixed:** In real phone photos, paper is never 255 white under uniform light. Real shots show a light gradient, vignetting, a soft hand or phone shadow, white-balance error, depth-of-field softness, ISP denoise smearing, sharpening halos and JPEG artifacts.

**Algorithm.** In linear light on the output frame, in this order:

1. **Illumination:** `E·(1 + g·dot(p − c, dir)/R)·(1 − v·r^2.2)`, optionally × a lamp falloff `1/(1 + (d/d0)²)`, × the FX2 curvature shading.
2. **Shadow** at p 0.4 (`hand_shadow_p`; never with flash): the shadow of the photographer's own hand or phone, drawn at 1/8 resolution with `ImageDraw` at 2× and blurred for the penumbra (1.2–3.5 % of W). At p 0.7 it is the phone: a rounded slab (0.26–0.36 of the frame across, 1.9–2.15× as long) with 2–4 fingers curled over one long edge and the thumb over the other, held by a palm on a tapering forearm; otherwise a relaxed hand reaching in: palm, four fingers together, thumb and forearm. The forearm's narrow end sits at the wrist and it bends N(0, 8°) about the wrist, so the hand never floats; the forearm, higher above the sheet, gets 1.5× the penumbra. It enters from the photographer's side (from the camera pitch and roll; right-handed at p 0.85) and is drawn only when the light is within about 70° of behind the photographer (cos > 0.34), shifted away from the light by 0.08–0.3·h·tan(elevation). `Lgt *= 1 − s·mask·tint`, depth s 0.15–0.35 under room light and 0.3–0.5 under a lamp, tint (1.02, 1.0, 0.96): near neutral, a little cool.
3. **Lens:** lateral chromatic aberration (scale R by 1+κ and B by 1−κ about the frame centre with `AFFINE` on `'F'`); depth-of-field blur toward the far edge; a global blur of 0.5–0.7 px; motion blur at p 0.05 (mean of 3–4 rolled copies).
4. **Sensor noise** in the raw domain, before white balance: `I += N·sqrt(a·I + b)`, generated at 1/3 resolution and upsampled (phones denoise away per-pixel grain), ×1.8 in shadows. Chroma noise at 1/3 resolution as well.
5. **White balance:** lerp between warm (1.06, 1.0, 0.86) and cool (0.96, 1.0, 1.06), ±2 % green–magenta. At p 0.3, a mixed-light spatial white-balance gradient across the page.
6. **Local tone map:** `out = I / blur(lum, 5 % W)^0.25`, renormalized (shadow lift). Blur by BOX-down/BICUBIC-up on `'F'`.
7. **Filmic LUT:** paper median 195–235 (flash: the 97th percentile at 232–244) and a typical stroke core (the 20th percentile of the clearly dark pixels, looked for at 2× finer sampling on a page with only a few lines) at 36–50 sRGB; a toe keeps the darkest overlap at 20 or more, never 0, so the JPEGs' ringing has room. With flash the shoulder stops at 247: the hotspot and the glare never clip. Saturation ×1.05–1.12.
8. **YCbCr:** edge-aware chroma smoothing (sigma 1.5–2; a two-bin bilateral guided by the luma, so blue strokes do not bleed into the paper). The camera's colour rendering then lifts the stroke cores' chroma (never lowers it) toward 65–80 % (lamp 45–60 %) of the ink's own colour against the paper before capture: the lens blur mixes paper into thin strokes and the toe compresses them, and real phone photos of blue-black ballpoint read clearly navy. The lift is sized so that it survives what the photo still goes through (camera JPEG, chat-app resize, final JPEG: 2×2 chroma subsampling halves the colour of thin strokes), measured on the densest 512 px window of writing. `UnsharpMask` on Y only (radius 1.2–2, percent 60–120, threshold 2–4; night ×1.25), its undershoot capped at 4–7 levels (a dark pixel loses at most a quarter of its level) and its halos at 252 (flash 244).
9. **JPEG** q 88–95 at 4:2:0. Strip EXIF and never fabricate a device model. `phone-wechat`: camera JPEG q 88–95, then the long edge 1280–1920 px with a box filter in the encoded values (a chat app's fast scaler: thin strokes average with the paper, no Lanczos undershoot to black), then q 75–82, which is what people actually receive.

| kwarg (`Effect`) | unit | neat | casual | messy |
|---|---|---|---|---|
| `light_gradient` g | ratio | U(0.05, 0.2) | same | same |
| `vignette` v | ratio | U(0.05, 0.15) | same | same |
| `hand_shadow_p` | prob | 0.4 | 0.4 | 0.4 |
| `phone_noise` (a, b) | linear | a U(2e-4, 6e-4), b U(2e-6, 8e-6) | same | same |
| `chromatic_aberration` κ | ratio | U(0, 2.5e-4) | same | same |

**Cost:** about 0.6–1.0 s per 12 MP frame.

**Overdo risk:**
- An Instagram-filter vignette.
- Light and shadow directions that contradict each other.
- Halos wider than 2 px.
- White per-pixel grain reads as film, not phone.
- Paper at 255, or below 170.

### FX4 — Document-scanner-app look (generic CamScanner-style "enhance")

**Tell fixed:** In China, homework, 检讨书 and forms are very often submitted as scanner-app output. That output has a recognizable signature, and it also hides many synthesis tells (paper texture removed, ink contrast boosted), so it is a cheap route to convincing output.

**Algorithm.**

1. Start from the FX2 + FX3 output.
2. **Imperfect dewarp:** the app fits a straight line to each edge of the sheet as it appears in the photo (bowed by curl and perspective) and crops just inside it: the line clears 95 % of the edge by the lens blur plus the dewarp residual, then moves a little further in by a detection error |N(0, 0.12 % of the edge)| at each end (never outward). Only that flat homography is inverted; curvature is left: residual wave of 1–4 px on loose sheets and 3–8 px on notebooks. The desk shows at most as a sliver where a curled corner bows inward, never as a strip along a whole edge. Output at A4 aspect, 1240–2480 px wide; the photo is simulated at the output scale, so its lens blur shrinks with the app's reduction.
3. **Background normalization:** `est` = BOX-downscale ÷8 → `MaxFilter(5)` (works on `'F'`) → `GaussianBlur(6)` on `'L'` at that scale → BICUBIC upscale on `'F'`. `out = clip(img/(0.92·est), 0, 1)`. The estimate lags at shadow edges and leaves grey halo bands about one penumbra wide; that residue is the key signature.
4. **Levels on the luma:** white 0.9, gamma U(1.1, 1.3), and a black point set so that a typical stroke core (the median of the darkest pixel across each stroke) lands at 50–56 sRGB, the darkest overlaps through a soft toe `sqrt(y² + toe²)` at about 38–42: the export JPEG's ringing on thin strokes takes up to 25 levels off them, so the delivered cores sit at about 25–45 with under 1 % below 10. The chroma is kept (not crushed by a per-channel toe): mid tones get the app's saturation ×1.2–1.3, stroke cores keep 60–80 % of the ink's B − R (raised to make up for the export's 4:2:0 subsampling, measured on the densest window of writing), and the smooth tint of near-white residue is removed first so it stays grey.
5. **Sharpen and compress:** `UnsharpMask(1.5, 120–150 %, 1)` on the luma, never below the toe, then JPEG q 70–85 at 4:2:0.
6. **Modes:** colour, grayscale, or B/W (colour dropped first so light coloured rules break up or vanish; luma + 0.4–0.8·chroma < 0.70–0.76·est, a little noise and a leftover illumination field deciding the pixels near the threshold, blur 0.5 px, threshold again). Optionally wrapped in a PDF.
7. Never add any app's watermark, logo or name.

| kwarg (`Effect`) | unit | neat | casual | messy |
|---|---|---|---|---|
| `effect` preset | str | `"scan-app"`, `"scan-app-gray"`, `"scan-app-bw"` | | |
| `dewarp_residual_px` | px | loose U(1, 4), notebook U(3, 8) | same | same |

**Cost:** about 0.2–0.35 s per page on top of the phone pipeline. A v1 can skip the curvature by using FX2 perspective only plus a synthetic residual wave from a 1-D fbm row displacement via `MESH`.

**Overdo risk:**
- Overdone normalization makes text look like stickers on pure white.
- Missing grey residue makes it look like a clean digital export.
- Crushing blue ink to black.
- Adding app branding would be impersonation.

### FX5 — Corrections (涂改), decided in the layout pass and drawn with IC5

**Tell fixed:** A long page with zero corrections reads as printed; a casual 400-character page usually has 2–5. Random struck-out garbage is a tell in itself, so the errors have to be plausible Chinese ones.

**Algorithm.**

- **Selection.** Before layout, walk the token stream with `CORRECTION_STREAM`, rate `correction_rate` per 1000 characters × the LY2 speed term. Constraints: none in the first 15 characters, at least 30 characters apart, never on punctuation, never in titles, and no more than `correction_cap` per page.
- **Type mix:**

  | type | neat | casual | messy |
  |---|---|---|---|
  | confusable substitution, struck (table of about 150 common pairs: 的地得 在再 做作 已以 象像 那哪 他她它 及即 份分 坐座 带戴 必毕 历厉 辨辩 竟境 即既 …) | 0.35 | 0.30 | 0.25 |
  | partial character (first 1–3 strokes or components in writing order), then scribbled | 0.10 | 0.20 | 0.25 |
  | anticipation slip (text[i+1] written early), struck | 0.15 | 0.15 | 0.15 |
  | omission + caret insertion | 0.20 | 0.10 | 0.08 |
  | overwrite 描改 (wrong glyph at density 0.7, correct glyph on top offset 0.02 h, slightly thickened) | 0.05 | 0.10 | 0.12 |
  | whole short word struck | 0.10 | 0.10 | 0.10 |
  | retrace (same allograph again, offset 0.01 h, ρ ×1.3) | 0.05 | 0.05 | 0.05 |

- **Mark style**, strike / scribble: neat 0.8/0.2, casual 0.5/0.5, messy 0.4/0.6. Neat and 作文 writing uses the standard 删除号.
- **Strike:** width w_pen×U(0.9, 1.1); one line at p 0.65, two at p 0.35. Position: ink centre + N(0, 0.06h). Angle N(+2, 2)° uphill. Overshoot U(0.05, 0.15)·h each side. Wobble 0.008 h with λ U(0.6, 1.2)·h. Quadratic sag 0.02 h. The last 0.05 h tapers to 0.6× width. The second line sits 0.10–0.16 h lower with an angle offset N(0, 2°). A single character gets a diagonal slash at p 0.15.
- **Scribble:** the outline is a jittered ellipse over the ink bbox + 0.06 h. Fill it with a zigzag at a pitch of 0.8–1.1·w_pen, line width 1.0–1.15·w_pen, angle N(15°, 10°). A second pass, rotated 60–90°, covers 70 %. Vertices overshoot the outline by 0–0.03 h. Messy variant: random-walk loops (curvature AR(1), step 0.03 h), 2–4 passes. Depths add in Q, so the blob becomes nearly opaque. The glyph underneath is still rendered.
- **Caret:** ∧ is 0.25 h tall with a half-width of 0.12 h, drawn below the baseline between the two characters. The inserted character is at scale U(0.55, 0.65), centred above the gap at `line ink top − 0.12h − half its height`. If the interline space is under 0.35 h, switch to another type.
- **Correction tape (P1),** for `document="homework"` or `correction_tape=True`, replacing 15 % of scribbles: an opaque strip one line tall + 10–20 %, colour (250,250,248), slightly cooler than the paper. It covers ink and rules; its texture is flat with a faint grain; it has a 1 px grey edge (shadow line in scans) and 2–4 % show-through of the covered ink. The correct text is written on top with the faint-start rate ×3 and ρ ×0.9. It sits in a paper-override layer applied before the ink composite.
- **Invariant**, enforced by a unit test: the readable text minus the struck items equals the input. Struck tokens consume layout space.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `correction_rate` | per 1000 chars | 1.0 | 3.0 | 6.0 |
| `typo_rate` (legacy alias, per char) | prob | → `correction_rate`/1000 | | |
| `correction_cap` | per page | 2 | 4 | 6 |
| `correction_tape` | bool | False | False | False |

**Cost:** about 2–6 ms per correction; negligible per page.

**Overdo risk:**
- Too frequent or regular corrections look staged.
- Straight, uniform strikes look digital.
- A geometric zigzag, or one wider than the pen, is physically wrong.
- Rare homophones that no native writer would pick give it away.

The 8.7 `strikethrough_probability` switch uses the per-character
`typo_rate` route on horizontal CJK text and draws an antialiased diagonal
with jitter in pixel lengths, pixel width and degrees. Slip selection uses
the correction stream, a bounded candidate search and the existing fit
check. A zero setting leaves the v9 correction policy in effect.

### FX6 — Hand smear (pencil and gel only)

**Tell fixed:** Pencil homework shows graphite haze dragged by the writing hand; occasionally gel ink smears.

**Algorithm.** After each finished line, with probability p per line: take the page C·ρ of the previous 1–2 lines, blur it with sigma 0.3 h (`'L'`), shift it 0.1–0.3 h toward the writer's hand side (lower right for right-handers), and add it back into Q at strength s. Gel ink applies it to at most 1 glyph per page.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `smear_p` (per line; pencil) | prob | 0.15 | 0.3 | 0.5 |
| `smear_strength` | ratio | 0.03 | 0.045 | 0.06 |

Gel uses p 0.03 per page. Ballpoint never smears.

**Cost:** one small blur per affected line.

**Overdo risk:** A dirty page. A smear is physically wrong for ballpoint.

### FX7 — Output channel presets

**Tell fixed:** Output that matches no real way a document travels.

**Algorithm.** `effect` presets bundle FX1–FX4:

- `"scan"`: 300 dpi colour JPEG q 85–92.
- `"scan-gray"`.
- `"mfp-pdf"`: 200 dpi grayscale JPEG inside a PDF.
- `"adf"`.
- `"phone"`: original 12 MP JPEG q 88–95.
- `"phone-wechat"`: long edge 1280–1920, q 75–82, EXIF stripped.
- `"scan-app"` / `"scan-app-bw"`: PDF optional.

- `"photocopy"`, `"fax"`, `"print-scan"` (FX1a then FX1), `"aged"`, the phone variants `"phone-flash"` and `"phone-night"`.
- `"augraphy"`: Augraphy's default pipeline on the clean page (FX8).

With `effect=None`, output is the clean paper composite. No preset ever writes device EXIF or app branding.

| kwarg | unit | neat | casual | messy |
|---|---|---|---|---|
| `effect` | str / Effect | None | None | None |

**Cost:** see FX1–FX4.

**Overdo risk:** none beyond FX1–FX4.

### FX8 — Augraphy augmentations (optional)

Every built-in preset is native (FX1–FX4); Augraphy (MIT, a dependency) is imported only when asked for, since the import alone costs 2–3 s.

- **`augraphy` parameter:** a list of steps, each a class name (`"InkBleed"`) or `{"name": "InkBleed", "phase": "ink" | "paper" | "post", ...keyword arguments}`; plain data, so it pickles and goes through JSON (CLI `--augraphy NAME[,NAME...]`, MCP `augraphy`, `effect_options={"augraphy": [...]}`). The default phase is Augraphy's own grouping (the phases of its default pipeline; any other class is post). Ink steps act on the written page before the capture; paper steps on a blank sheet of the page's paper colour, which then multiplies the page in linear light (the ink printed onto the changed paper); post steps on the captured image, re-encoded at the capture's JPEG quality. A step runs with p 1 unless given; a size change is resized back. Unknown names raise ValueError with close matches; arguments are checked against the class signature.
- **`augraphy` preset:** `default_augraphy_pipeline()` as its `augment()` runs it (ink phase on the page, paper phase on a blank sheet, ink printed onto it, post phase), built per document and applied per page.
- **Determinism:** each step is seeded on its own from the document seed and page (`random`, `numpy.random`, OpenCV's RNG and numba's, which Augraphy's jitted helpers use); the global states are restored after. Same seed, same bytes, with any `jobs`.
- **Sandbox:** nothing touches the network or the working directory: `augment()` (its image cache in `./augraphy_cache`) is not used, Scribbles runs with `scribbles_type="lines"` only (its text mode downloads fonts into `./fonts`), PaperFactory generates its textures instead of reading `./paper_textures`, figshare downloads are refused. In the preset an augmentation that raises is skipped; a step the user asked for raises a clear error.

**Overdo risk:** Augraphy's defaults are heavy (drum stripes, watermarks, page borders); they read as synthetic training data, not as a real document. Use single steps with mild arguments on top of a native capture.

---

## 9. Implementation order

Ranking weighs the critics' adjusted realism impact against cost and dependencies. Impact and cost are on a 1–10 scale.

### P0 — must ship in v9.0 (foundation plus the biggest whole-page and zoom tells at low risk)

| # | Item | Impact | Cost | Why now |
|---|---|---|---|---|
| 1 | §0 single ownership + variance budget + RNG streams; LY1 writer profile; PP1 coherence | infra | 3 | Every later knob depends on it. It removes the stacked-noise "bouncing" look and makes the same seed give the same page. |
| 2 | RC1 analysis cache + RC2 font calibration | infra | 5 | Required by RC3, LY4 and LY3's rise residual. The disk cache keeps the cost one-time. |
| 3 | LY5 baseline model + LY6 margins | 9 / 4 | 4 / 2 | The biggest tell at normal viewing distance. |
| 4 | LY3 correlated glyph state + rise y-shear residual + LY4 complexity residual + LY2 speed/fatigue | 8 / 7 / 6 / 7 | 3–4 | Replaces dice-per-glyph with one coherent writer. |
| 5 | LY7 advances and gap table + LY8 kinsoku, hanging, widow squeeze | 7 / 6 | 4 / 4 | Spacing rhythm and line-end behaviour. |
| 6 | IC5 polyline renderer + LY9 procedural punctuation, locale anchors, ——/……, full-width normalization | 8 | 5 | Font punctuation repeating every 8 characters is a top-3 tell. |
| 7 | RC3 pen re-inking (auto mode, floors, monoline mix) | 7 | 5 | Constant physical pen width; heavy fonts; mixed fonts; "thinner strokes". |
| 8 | GT1 composed float32 map + GT2 coupled components + GT6 elastic fix | 7 / 4 | 3 | Fixes this engine's own tear tell (open 口) and the smoothstep rubber banding. |
| 9 | IC2 coverage-correct Beer–Lambert + IC3 density hierarchy (principal-axis fallback for start/end) | 7 / 5 | 3 / 3 | Removes the sticker look; rules show through ink; tone variation. |
| 10 | PA1 substrate + PA2 ruling with geometry export + LY10 grid conventions + LY11 ruled fit and physical scale | 4 / 5 / 8 / 8 | 4 / 3 / 5 / 2 | 作业本 and 作文纸 are the main use cases; the wrong scale gives the fake away instantly. |
| 11 | FX5 corrections (strike, scribble, confusables, caret, partial character) | 7 | 6 | A page with zero corrections reads as printed. |
| 12 | FX1 scanner + PP2 show-through | 8 / 5 | 5 / 3 | Every real document arrives as a capture. |
| 13 | PP3 audit (metrics a–f) | 4 | 3 | Needed to tune the P0 defaults against real scans before release. |

### P1 — should ship (v9.1–9.2): internal glyph variation and the phone path

1. SG1 skeleton segmentation + SG2 groups and skin + GT3 per-stroke kinematics + **GT8 guard, shipped together**. Impact 7–8, cost 6–7. This is the main zoomed-in gain: repeated characters stop being "font + noise".
2. GT7 allographs and repetition control (impact 8, cost 5); GT5 structural remap (impact 6, cost 4).
3. IC3 full per-branch pressure and taper classification; IC4 crossing darkening, corners, blobs.
4. FX2 (perspective only) + FX3 ISP + FX4 scan-app. The scan-app look is probably the most common real channel in China.
5. LY12 paragraph and page structure; LY13 mixed script; LY14 per-char font mixing; LY2 frequency fluency.
6. FX5 correction tape and overwrite; PA2 template details; IC8 pencil and FX6 smear.

### P2 — later

- GT4 joints (出头, open enclosures); GT9 safe ligatures, tails and ticks.
- IC6 skips, faint starts and retrace; IC7 edge texture and feathering; IC9 fountain pen.
- FX2 curvature and notebook gutter; PA3 wear; LY15 vertical refinements; LY12 document formats and annotations.
- SG1 stroke-database alignment (optional download, license checked); SG1 neck cuts and hooks.
- OpenType alternates (needs raqm); calibration against CASIA-OLHWDB or a user's own scanned handwriting.
- A blind A/B harness comparing real and generated crops.

**Rejected:** ballpoint striations at 300 dpi, pressure grooves and indented writing, fingerprints, ink cracking, crumples in flatbed scans, coffee rings, ditto marks on by default, per-occurrence font mixing as the default.

---

## 10. Golden rules for default magnitudes

1. **One owner per noise source and one budget.** Each statistic in §0.3 has exactly one owner, and every source's sd is derived from the target. If adding a feature raises the total, scale the others down; never let them stack.
2. **Correlated, never white.** AR/OU processes carry at least 60 % of the variance of size, gap, baseline and ink. White noise per character is at most 40 %, and per-character vertical white noise is at most 0.015 h.
3. **Measure the font first, add only the residual.** Rise, size-versus-complexity, radical width, pen weight and punctuation size are applied as `target − font`, clamped. The test font already rises 2.3–3.6° and already has a size slope of 0.19.
4. **The pen is physical and constant.** A line is 0.30–0.40 mm (3.5–4.7 px at 300 dpi) regardless of glyph scale, font, or font mix. The half-width floor is 0.6 px. Thickening is capped at 1.15× on dense glyphs.
5. **Preserve structure.** Elastic max|∇u| ≤ 0.12, |det J − 1| ≤ 0.10, at most 5 control nodes per em, and elastic at most 20 % of the displacement variance. Rotate about pen-down or contact points, never centroids. Long strokes (> 0.5 em) rotate at most 2.5–3.5°. Confusables are frozen. 戴 餐 赢 鬱 must stay legible at messy with v = 1.
6. **Habit 35 %, occurrence 65 %.** The writer is drawn once per document; characters keep personal forms (2–3 allographs, Zipf weights). Pages 1 and 7 must look like the same person; resets are small (paragraph ×0.93, page ×0.9).
7. **Reference magnitudes (casual):**

   | quantity | value |
   |---|---|
   | glyph size CV | 4.5 % |
   | glyph rotation sd | 1.2° |
   | vertical residual | 0.035 h |
   | blank-paper line tilt sd | 0.3° within a page |
   | ruled-paper line tilt sd | 0.1° |
   | gap CV | 0.35 |
   | CJK gap | 0.10–0.18 h |
   | stroke angle residual | 0.9° |
   | stroke shift | 0.016 em |
   | elastic | 0.008 h |
   | allograph RMS | 0.04 h |
   | ink log-sd per glyph | ≈ 0.04 |
   | rise target | 3–7° total including the font |
   | x-slant of verticals | ≈ 1.5° |

8. **Rare events stay rare.** Blobs: a few per page. Skips: 0 for good pens. Corrections: 1–3 per page casual and at most 2 neat. Ligatures: 0 neat, at most 0.15 per eligible pair messy. Open enclosures: 3 % neat. Topology-changing knobs scale with speed as v^1.5 and are capped at 2× the preset value.
9. **Ink physics.** Coverage mixes linearly and depth multiplies (Beer–Lambert), in linear light. Ink is never pure #000 (darkest about sRGB 18–25 at an overlap). Rules and paper grain stay visible through the ink.
10. **Capture last, and once.** Paper, rules, ink and show-through are all composited in paper space before skew, blur, noise, tone and JPEG. Text never skews separately from its rules. Scanned edges are *soft* (10–90 % rise of 1.5–2.5 px), not rough. Phone grain is low-frequency, not per pixel.
11. **Do not ship effects nobody can see.** Anything below a pixel at 300 dpi (striations, grooves, fiber hairs, fingerprints) costs complexity and adds no realism. Spend the budget on page-level rhythm and per-character structure first, then ink, then capture.
12. **Calibrate against reality.** Every preset band in §0.3 and PP3 gets checked on at least 3 real scans per preset before a release. When the numbers and a real page disagree, the real page wins.

---

## Appendix — Template kwargs added or changed in v9

**Changed meaning (name kept):**

| kwarg | v9 meaning |
|---|---|
| `fatigue` | Δ speed over the document (0–0.2) |
| `tightness` | 0 = full cells, 1 = ink to ink |
| `font_size_sigma` | white share of size noise, px |
| `char_rotation_sigma` | white share of rotation, rad |
| `word_spacing_sigma` | white share of gap noise |
| `line_spacing_sigma` | per-character white vertical noise |
| `baseline_drift_sigma` | per-character OU stationary sd |
| `line_tilt_sigma` | per-line AR(1) sd, rad |
| `left_margin_sigma` | margin AR(1) sd |
| `perturb_x_sigma` / `perturb_y_sigma` / `perturb_theta_sigma` | component jitter (GT2) |
| `warp_sigma` | elastic amplitude (GT6) |
| `ink_depth_sigma` | per-glyph ink log-sd |
| `stroke_width` | additive SDF offset in px, applied after the pen |
| `typo_rate` | alias of `correction_rate`/1000 |
| `ink` / `fill` | also accepts preset names |
| `supersample` | used only when h < 48 px |

**New, grouped by section:**

- **General:** `dpi`, `writer`, `cache_dir`, `calibrate_font`.
- **Pen and ink:** `pen`, `pen_width`, `pen_mode`, `width_contrast`, `monoline_mix`, `edge_softness`, `ink_saturation`, `grain_coupling`, `output`, `ink_drift_sigma`, `pressure_strength`, `taper_p`, `crossing_darken`, `blob_rate`, `pen_quality`, `skip_rate`, `edge_roughness`, `pencil_grade`, `pencil_type`, `nib`, `nib_angle_deg`.
- **Glyph:** `stroke_model`, `stroke_angle_sigma_deg`, `stroke_length_sigma`, `stroke_shift_sigma`, `stroke_bow_sigma`, `habit_share`, `joint_gap_p`, `enclosure_open_p`, `radical_ratio_sigma`, `component_gap_sigma`, `tremor`, `allograph_count`, `allograph_strength`, `repeat_mark_p`, `legibility_guard`, `ligature_p`, `tick_p`.
- **Layout:** `speed`, `fatigue_length`, `size_sigma`, `rotation_sigma_deg`, `rise_deg`, `rise_sigma_deg`, `aspect`, `tempo_correlation`, `complexity_gamma`, `line_tilt_deg`, `line_bow`, `line_pitch_sigma`, `rule_lift`, `margin_creep`, `right_edge_sigma`, `char_gap`, `gap_cv`, `hang_punctuation`, `squeeze_p`, `squeeze_p_other`, `punctuation_locale`, `procedural_punctuation`, `punctuation_size_sigma`, `fullwidth_punctuation`, `grid_fill`, `grid_offset_sigma`, `size_from_ruling`, `char_height_mm`, `document`, `latin_slant_deg`, `digit_height`, `font_mix`, `font_primary_p`.
- **Paper and page:** `paper`, `paper_color`, `paper_texture`, `paper_gsm`, `line_pitch_mm`, `cell_mm`, `rule_width_mm`, `rule_color`, `rule_opacity`, `margin_rule`, `template_details`, `paper_edge`, `fold`, `show_through`.
- **Corrections and effects:** `correction_rate`, `correction_cap`, `correction_tape`, `smear_p`, `smear_strength`, `effect`, plus the `Effect` kwargs `scan_skew_deg`, `scan_dpi`, `scan_mode`, `jpeg_quality`, `dust`, `camera_pitch_deg`, `sheet_curl`, `desk`, `light_gradient`, `vignette`, `hand_shadow_p`, `phone_noise`, `chromatic_aberration`, `dewarp_residual_px`.
