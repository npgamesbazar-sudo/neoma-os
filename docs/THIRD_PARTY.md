# Third-party credits and licences

## Lucide icons (ISC; Feather-derived icons MIT)

The desktop icon glyphs are from the [Lucide](https://lucide.dev)
icon pack (github.com/lucide-icons/lucide), pinned at tag 1.96.0.
Only the 35 needed SVGs were downloaded; provenance and SHA-256
hashes are recorded in `tools/icons.lock`, sources cached in
`tools/icons-src/`, and the rasterized alpha masks committed as
`kernel/icon_atlas.h` (regenerate with `tools/gen_icons.py`).
Some Lucide icons are derived from the Feather project (MIT).
Full licence texts follow.

```
ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---

The following Lucide icons are derived from the Feather project:

airplay, alert-circle, alert-octagon, alert-triangle, aperture, arrow-down-circle, arrow-down-left, arrow-down-right, arrow-down, arrow-left-circle, arrow-left, arrow-right-circle, arrow-right, arrow-up-circle, arrow-up-left, arrow-up-right, arrow-up, at-sign, calendar, cast, check, chevron-down, chevron-left, chevron-right, chevron-up, chevrons-down, chevrons-left, chevrons-right, chevrons-up, circle, clipboard, clock, code, columns, command, compass, corner-down-left, corner-down-right, corner-left-down, corner-left-up, corner-right-down, corner-right-up, corner-up-left, corner-up-right, crosshair, database, divide-circle, divide-square, dollar-sign, download, external-link, feather, frown, hash, headphones, help-circle, info, italic, key, layout, life-buoy, link-2, link, loader, lock, log-in, log-out, maximize, meh, minimize, minimize-2, minus-circle, minus-square, minus, monitor, moon, more-horizontal, more-vertical, move, music, navigation-2, navigation, octagon, pause-circle, percent, plus-circle, plus-square, plus, power, radio, rss, search, server, share, shopping-bag, sidebar, smartphone, smile, square, table-2, tablet, target, terminal, trash-2, trash, triangle, tv, type, upload, x-circle, x-octagon, x-square, x, zoom-in, zoom-out

The MIT License (MIT) (for the icons listed above)

Copyright (c) 2013-present Cole Bemis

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

## Liberation Sans (SIL Open Font License 1.1)

The proportional UI font glyphs in `kernel/ui_font.h` were
rasterized from Liberation Sans Regular/Bold by
`tools/gen_ui_font.py`. Liberation Sans is licensed under the SIL
Open Font License, Version 1.1; only rasterised glyph coverage is
embedded. Copyright (c) 2010 Google Corporation; Liberation is a
trademark of Red Hat, Inc.

## Theme inspiration

The Papirus and Numix themes are original colour palettes
*inspired by* the Papirus and Numix desktop themes. No assets,
icons, or code from those projects are included; the names are
nominative references. Papirus is GPL-3.0 and Numix GPL-3.0 —
their assets were deliberately not copied.

## Open AI models (Apache-2.0 / MIT)

- **SmolLM2-135M-Instruct** (Hugging Face) — Apache License 2.0,
  pinned rev `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Q8_0 pack
  converted from upstream safetensors; Q4_0 pack converted from
  bartowski's imatrix GGUF (rev `09816acd5d99df7be770d85ea30822623dab342c`).
  Quantization/conversion is a modification; hashes and provenance
  in `docs/MODELS.md` + `models/*.pack.json`.
- **all-MiniLM-L6-v2** (sentence-transformers) — Apache License 2.0,
  pinned rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Q8_0 pack.
- **SmolLM2-360M-Instruct** — Apache License 2.0; Q4_0 pack from
  bartowski's imatrix GGUF (rev `7be6f65f1db715fe5dc5a4634c0d459b4eed42ec`).
- **Qwen2.5-Coder-0.5B-Instruct** (Qwen) — Apache License 2.0;
  Q4_0 pack from bartowski's imatrix GGUF
  (rev `69a2c192eed24297fb09a34d8ba948b8624cc3e2`).
- **Qwen3-0.6B** (Qwen) — Apache License 2.0 (upstream
  Qwen/Qwen3-0.6B cards; bartowski GGUF rev
  `60b85c0e3d8fe0f6474f406922a26d12aca4550d`, Q6_K head requantized
  to Q4_0 in conversion).
- **bge-small-en-v1.5** (BAAI) — MIT License, pinned rev
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, Q8_0 pack.
  MIT text: see the Lucide/Feather MIT licence above (same terms);
  copyright BAAI / the bge authors.

Licence text: `docs/LICENSE-apache-2.0.txt`. Weights/packs are not
in git; they ship only inside the AI disk image built by
`tools/make_ai_image.py` (SHA-256 verified against the manifests).


## QuickJS (MIT)

The browser's JavaScript engine is [QuickJS](https://bellard.org/quickjs/)
2026-06-04 by Fabrice Bellard and Charlie Gordon, pinned tarball
SHA-256 `b376e839b322978313d929fd20663b11ba58b75df5a46c126dd19ea2fa70ad2a`.
Core sources vendored in `third_party/quickjs/` (quickjs.c,
libunicode.c, libregexp.c, dtoa.c, cutils.c + headers; the std/os
modules are deliberately excluded — page JS gets no ambient
authority). It runs only inside the ring-3 renderer cell
(`user/renderer.c` + `user/shim/`), hash-verified from disk before
spawn. Full licence text: `third_party/quickjs/LICENSE`.
Provenance notes: `third_party/quickjs/README.noema.md`.

## Noto Sans Devanagari (SIL Open Font License 1.1)

The Devanagari glyph atlases in `kernel/devanagari.h` (v1.7 text
stack) were rasterized from Noto Sans Devanagari Regular at 13px
(body) and 16px (title) by `tools/gen_devanagari.py`, with libraqm
shaping for conjunct cluster glyphs. Noto Sans Devanagari is
licensed under the SIL Open Font License, Version 1.1; only
rasterised glyph coverage (2-bit alpha, LZ77-compressed, ~6.4 KiB
embedded) is included, no font file is redistributed. Copyright
(c) The Noto Project Authors. Caption/bold UI contexts reuse the
body atlas and display contexts the title atlas (no scaling);
matras and signs overlay compositionally in `kernel/gui.c`.

## OpenAI Whisper tiny.en weights (MIT)

The `whisper-tiny-en` voice pack (v1.7) is converted from
openai/whisper-tiny.en rev 87c7102498dcde7456f24cfd30239ca606ed9063
(safetensors SHA-256 pinned in models/whisper-tiny-en.pack.json)
by tools/voice/convert_whisper.py. Whisper code and weights are
MIT-licensed by OpenAI (HF repo metadata tags apache-2.0; noted
in the manifest). Weights are never committed; the pack is built
locally and hash-verified into the AI image.

## CMUdict (BSD-style licence)

The `g2p-dict` TTS dictionary pack (v1.7) is pruned from CMUdict
(Carnegie Mellon University, BSD-style licence) plus own rules
and custom entries by tools/voice/gen_g2p.py. The formant
synthesizer (user/tts.h) is original Noema code.

## KittenTTS (Apache-2.0)

KittenTTS nano 0.8 weights (KittenML, Apache-2.0 legacy 0.8
family) ship as the `kitten-nano` pack (models/kitten-nano.pack.json),
run by Noema's own native C runtime (user/kitten/) — no ONNX
runtime, no espeak-ng. KittenTTS micro remains a gated catalogue
entry only (models/kitten-tts-micro.pack.json). KittenTTS 2
flagship weights (Stellon Community License) are excluded.
