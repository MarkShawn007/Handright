# Third-party notices

Handright is licensed under the BSD 3-Clause License (see `LICENSE.txt`).
It depends on the open-source projects below, which are installed as
dependencies and not included in Handright's own files. It also bundles
two data files, described at the end: the character frequency list and
the CJK decomposition data.

## Augraphy

Handright's print / scan / photo effects (`handright.effects`) are built on
[Augraphy](https://github.com/sparkfish/augraphy) (MIT License), a required
dependency. It is not bundled.

```
MIT License

Copyright (c) 2023 Sparkfish LLC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Pillow and NumPy

[Pillow](https://github.com/python-pillow/Pillow) (MIT-CMU / HPND) and
[NumPy](https://github.com/numpy/numpy) (BSD 3-Clause) are used for imaging
and numerics. [OpenCV](https://github.com/opencv/opencv-python) (Apache
License 2.0), installed with Augraphy, is used directly for image
processing (`handright.effects`, `handright.hand`).

## Fonts

No fonts are distributed with this branch or its packages. Tests and
examples use [LXGW WenKai Regular](https://github.com/lxgw/LxgwWenKai/tree/f4cc16fa07f7d115135d203065e711d43c3076d3),
copyright 2021–2026 LXGW and 2020 The Klee Project Authors. The test
setup downloads the original font and [SIL OFL 1.1](https://github.com/lxgw/LxgwWenKai/blob/f4cc16fa07f7d115135d203065e711d43c3076d3/OFL.txt)
to `tests/fonts/` and verifies both files. Fonts fetched with
`handright fonts --fetch` are downloaded from their upstream GitHub projects
under the SIL Open Font License 1.1 and keep that license.

## Character frequency data (bundled)

`handright/hand/data/frequency.txt` is bundled with the package.
`handright.hand.plan` and `handright.hand.synth` use it to plan which
characters a writer should sample next and to pick example characters in
coverage reports.
It lists characters with their occurrence counts, most frequent first, and
is derived from two sources:

- **Counts:** the single-character table (`data-raw/1f.csv`, commit
  `6f8a70a7f7c9b08bb919e8c29213945157571c06`) of
  [rwstats](https://github.com/schirp/rwstats) by Yitao Ma, Xinjin Zhang and
  Bin Cui: frequencies from news text (Tencent, Sina, China Daily, People's
  Daily) published 2017-2019. Its `DESCRIPTION` and `LICENSE.md` dedicate it
  to the public domain under the
  [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
  license; no attribution is required, and it is given here as a courtesy.
- **Filter:** only the 8105 characters of the Table of General Standard
  Chinese Characters (通用规范汉字表, 2013) are kept. Membership was read
  from the `kTGH` field of the Unicode Character Database's
  [Unihan](https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip) files
  (Unicode 18.0.0), which removes traditional forms and mis-encoded
  characters found in the news counts. The first 6500 characters by count
  are kept, which includes every character of the table's level 1 (一级字表,
  3500 characters). Unihan is distributed under the Unicode License V3:

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## CJK decomposition data (bundled)

`handright/hand/data/cjk-decomp.txt.gz` is bundled with the package.
`handright.hand.synth` uses it to learn which components a character is
made of and how they are arranged (side by side, stacked, surrounding,
repeated), so that characters a writer never wrote can be assembled from
components cut out of characters they did write. It is also used to count
strokes, which sets the pen width of assembled characters.

- **Source:** `cjk-decomp.txt` of
  [amake/cjk-decomp](https://github.com/amake/cjk-decomp). This is a fork,
  with fixes, of the CJK Decomposition Data that Gavin Grover originally
  compiled (cjkdecomp.codeplex.com).
- **License:** upstream offers the data under six licenses and lets users
  pick one. Handright uses it under the
  [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
  The full text is in `handright/hand/data/cjk-decomp.LICENSE.txt`, next to
  the data.
- **Changes:** Handright ships a gzip-compressed subset: the entries for the
  CJK Unified Ideographs (U+4E00-U+9FBB) and Extension A blocks, plus every
  component entry they refer to. The file itself is not otherwise edited. A
  few entries that would assemble a wrong character (for example 田 read as
  ⺆ over 土) are corrected when the data is loaded (`_OVERRIDES` in
  `handright/hand/synth.py`).
