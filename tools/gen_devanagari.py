#!/usr/bin/env python3
"""Generate kernel/devanagari.h: compact Devanagari glyph atlases.

Source font: Noto Sans Devanagari Regular (body 13px, title 16px), SIL Open Font License 1.1. Only rasterised glyph
coverage is embedded; no font file is redistributed. The subset TTFs
used at generation time live in ~/workspace/noema-v16-prep/fonts/
(override with NOEMA_DEVANAGARI_FONT_DIR); system Noto dirs are also
searched. Rendering uses PIL + libraqm shaping, so conjunct cluster
glyphs are true shaped forms, not stacked codepoints.

Size design (kernel slot headroom is ~18 KiB; see docs/THIRD_PARTY.md):
only two faces are embedded, body 13px and title 16px. Caption and
body-bold Latin contexts fall back to the body Devanagari atlas (no
scaling), display contexts to the title atlas; a conjunct missing
from the title atlas falls back to its body glyph. Alpha is 2-bit
(4 levels, rounded up slightly for legibility at 13px) and the atlas
is compressed with a tiny LZ77 stream decoded in kernel/gui.c
(tag < 128: literal run of tag+1 bytes; tag >= 128: 2-byte match,
len = ((tag>>3)&15)+3, offset = ((tag&7)<<8 | next)+1, window 2048).

Inventory: the Nepali codepoint set U+0900..U+096F minus rare/Hindi
signs (compositional matra/sign overlay in gui.c covers clusters),
plus pre-shaped conjunct cores harvested from the word corpus below
(126-word shaping corpus + demo/UI strings) and a hand list of common
conjuncts. Matras, anusvara, chandrabindu and nukta are NOT baked
into cluster glyphs: gui.c overlays their standalone glyphs (their
bearings are combining-style), with a headline bar joining i-matra.
Unknown conjuncts render halant-visible, honestly.

Regenerate with:  python3 tools/gen_devanagari.py
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont, features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kernel", "devanagari.h")

FONT_DIRS = [
    os.environ.get("NOEMA_DEVANAGARI_FONT_DIR", ""),
    os.path.expanduser("~/workspace/noema-v16-prep/fonts"),
    "/usr/share/fonts/truetype/noto",
]
# (C name, candidate files, pixel size)
FACES = [
    ("dev_body", ["NotoSansDevanagari-Regular-subset.ttf",
                  "NotoSansDevanagari-Regular.ttf"], 13),
    # Title is Regular at 16px, not Bold: bold strokes cost ~0.4 KiB
    # more atlas for little gain; size alone marks headings.
    ("dev_title", ["NotoSansDevanagari-Regular-subset.ttf",
                   "NotoSansDevanagari-Regular.ttf"], 16),
]

# Nepali codepoints kept: U+0900..U+096F minus candra/stress signs,
# vocalic signs and precomposed nukta letters (nukta overlays instead).
DROP = (set(range(0x093A, 0x093C)) | {0x0945, 0x0946, 0x0949, 0x094A} |
        set(range(0x0951, 0x0960)) | {0x0900, 0x0960, 0x0961, 0x0962, 0x0963})
# NOTE: U+0947/U+0948 (े/ै) are essential Nepali matras, kept.
KEEP_CPS = [c for c in range(0x0900, 0x0970) if c not in DROP]

# Shaping corpus (126 words, from the v1.7 prep cluster prototype).
CORPUS = """नमस्ते काठमाडौं नेपाल नेपाली भाषा कम्प्युटर अपरेटिङ सिस्टम कृत्रिम बुद्धिमत्ता
क्षत्रिय ज्ञानी त्रिशूल श्रृङ्गार विद्यार्थी विद्यालय पुस्तकालय स्वास्थ्य मन्त्रालय
प्रधानमन्त्री राष्ट्रपति संविधान स्वतन्त्रता प्रजातन्त्र अर्थतन्त्र विकास निर्माण
कृषि उद्योग व्यापार पर्यटन हिमालय सगरमाथा बागमती गण्डकी कोशी मेची महाकाली
धन्यवाद शुभकामना जन्मदिन बिहान बेलुका राति आज भोलि हिजो अहिले कहिले कहाँ
मेरो तपाईंको हाम्रो उसको यसको त्यसको राम्रो नराम्रो ठूलो सानो नयाँ पुरानो
खाना पानी चिया कफी दूध भात तरकारी मासु फलफूल मिठाई रोटी अण्डा
घर कोठा ढोका झ्याल कुर्सी टेबल ओछ्यान बत्ती पङ्खा फ्रिज टेलिभिजन मोबाइल
क्रिकेट फुटबल खेलाडी जित हार प्रतियोगिता प्रशिक्षण अभ्यास दक्षता अनुभव
प्रविधि सफ्टवेयर हार्डवेयर इन्टरनेट वेबसाइट एप्लिकेसन डाटा सुरक्षा गोपनीयता
द्वन्द्व सङ्घर्ष द्वार द्वीप द्वितीय क्लास ग्लास प्लास्टिक ब्लक फ्ल्याग
स्त्री स्तम्भ स्थान स्थिति स्पष्ट स्मरण स्मृति स्वागत स्वर्ग ह्रस्व दीर्घ"""
# Demo + UI strings rendered by gui.c (keep in sync with gui.c).
UI_TEXT = """नेपाल काठमाडौं शिक्षा क्षत्रिय ज्ञानी विद्यार्थी धन्यवाद तपाईंलाई स्वागत छ
सहायक अनुमतिहरू मोडेलहरू लेखापरीक्षण सेटिङहरू भाषा नेपाली अङ्ग्रेजी रोमन
इनपुट विधि फाइलहरू ब्राउजर डेस्कटप उपस्थिति प्रणाली अनुमति सम्पादक निगरानी
क्याल्कुलेटर टर्मिनल नेटवर्क पाठ"""
# Common conjunct cores beyond the corpus (body atlas only).
EXTRA_CONJ = """क्त ज्य त्व द्र ध्य न्त न्द प्य ब्य र्त र्प र्ब र्ल र्व स्न स्य ह्य
न्न ध्न र्न क्य ल्क र्क श्य ग्य""".split()
# Title atlas omits digits/danda/om/avagraha (empty glyph -> gui.c
# falls back to the body glyph); headings rarely need them.
TITLE_DROP = set(range(0x0966, 0x0970)) | {0x093D, 0x0950, 0x0964, 0x0965}

VIRAMA = "्"
SIGNS = (set(chr(c) for c in range(0x0900, 0x0904)) |
         set(chr(c) for c in range(0x093A, 0x094E)) |
         set(chr(c) for c in range(0x0951, 0x0958)) |
         set(chr(c) for c in range(0x0962, 0x0964)))


def segment(text):
    """Rule-based Indic syllable clustering (prep prototype, ported)."""
    clusters, i, n = [], 0, len(text)
    while i < n:
        start = i
        i += 1
        while i < n:
            c = text[i]
            if c == VIRAMA and i + 1 < n and text[i + 1] not in ("‍", "‌"):
                i += 2
                continue
            if c == VIRAMA and i + 1 < n and text[i + 1] == "‍":
                i += 3
                continue
            if c in SIGNS or c in ("‍", "‌"):
                i += 1
                continue
            break
        clusters.append(text[start:i])
    return clusters


def conjunct_cores(words):
    """Cluster cores with trailing matras/signs stripped (gui.c
    overlays those), keeping only true halant conjuncts."""
    cores = set()
    for w in words:
        for cl in segment(w):
            core = cl
            while len(core) > 1 and core[-1] in SIGNS and core[-1] != VIRAMA:
                core = core[:-1]
            if VIRAMA in core:
                cores.add(core)
    return cores


def find_font(candidates):
    for d in FONT_DIRS:
        if not d:
            continue
        for name in candidates:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    sys.exit(f"font not found: {candidates} (looked in {FONT_DIRS})")


def render_face(path, size, texts, drop=frozenset()):
    font = ImageFont.truetype(path, size)
    ascent, _descent = font.getmetrics()
    data = bytearray()
    meta = []
    for t in texts:
        if len(t) == 1 and ord(t) in drop:
            meta.append((0, 0, 0, 0, 1))   # empty: body fallback
            continue
        adv = int(round(font.getlength(t)))
        pad = size * 2
        img = Image.new("L", (size * 6, size * 4), 0)
        ImageDraw.Draw(img).text((pad, pad), t, font=font, fill=255)
        bbox = img.getbbox()
        if bbox is None:
            meta.append((0, 0, 0, 0, max(adv, 1)))
            continue
        crop = img.crop(bbox)
        w, h = crop.size
        left, top = bbox[0] - pad, bbox[1] - pad
        assert w < 32 and h < 32 and adv < 32, (t, w, h, adv)
        assert -8 <= left <= 7 and -8 <= top <= 23, (t, left, top)
        px = list(crop.getdata())
        for i in range(0, len(px), 4):          # 2-bit alpha, 4 px/byte
            b = 0
            for k in range(4):
                v = px[i + k] if i + k < len(px) else 0
                level = min(3, (v + 42) // 85)  # slight boldening
                b |= level << (6 - 2 * k)
            data.append(b)
        meta.append((w, h, left, top, max(adv, 1)))
    return ascent, bytes(data), meta


def lz77(data):
    """Greedy LZ77, window 2048, match len 3..18, 2-byte match token.
    Decoder lives in kernel/gui.c (dev_lz_decode)."""
    from collections import defaultdict
    chains = defaultdict(list)
    out = bytearray()
    i = lit = 0

    def flush(end):
        nonlocal lit
        while lit < end:
            n = min(128, end - lit)
            out.append(n - 1)
            out.extend(data[lit:lit + n])
            lit += n

    while i < len(data):
        best_len = best_off = 0
        if i + 3 <= len(data):
            for j in reversed(chains[data[i:i + 3]][-64:]):
                if i - j > 2048:
                    continue
                length = 0
                while (i + length < len(data) and length < 18
                       and data[j + length] == data[i + length]):
                    length += 1
                if length > best_len:
                    best_len, best_off = length, i - j
        if best_len >= 3:
            flush(i)
            out.append(0x80 | ((best_len - 3) << 3) | ((best_off - 1) >> 8))
            out.append((best_off - 1) & 255)
            for k in range(i, i + best_len):
                if k + 3 <= len(data):
                    chains[data[k:k + 3]].append(k)
            i += best_len
            lit = i
        else:
            if i + 3 <= len(data):
                chains[data[i:i + 3]].append(i)
            i += 1
    flush(len(data))
    return bytes(out)


def emit_bytes(out, name, data):
    out.append(f"static const u8 {name}[{max(len(data), 1)}]={{")
    for i in range(0, len(data), 16):
        out.append("    " + ",".join(str(b) for b in data[i:i + 16]) + ",")
    out.append("};")


def main():
    if not features.check("raqm"):
        sys.exit("PIL libraqm shaping unavailable; conjuncts would be wrong")
    body_conj = sorted(conjunct_cores((CORPUS + " " + UI_TEXT).split())
                       | set(EXTRA_CONJ))
    title_conj = sorted(conjunct_cores(UI_TEXT.split()))
    cp_index = [255] * 0x70
    for i, c in enumerate(KEEP_CPS):
        cp_index[c - 0x900] = i

    lines = [
        "/* Generated by tools/gen_devanagari.py - do not edit by hand.",
        " * Devanagari atlases: Noto Sans Devanagari Regular 13px /",
        " * Regular 16px (SIL Open Font License 1.1), rasterised with",
        " * libraqm shaping to 2-bit alpha, LZ77-compressed (format",
        " * in the generator). Glyph order: codepoints (dev_cp_index)",
        " * then conjunct cores (dev_*_clusters, length-prefixed",
        " * codepoint-0x900 bytes). Meta is 3 packed bytes/glyph:",
        " * w5 h5 (left+8)4 (top+8)5 adv5, little-endian bit order.",
        " * y origin = top of ascent box, as in ui_font.h. Caption/",
        " * bold contexts use the body atlas, display the title atlas",
        " * (no scaling); matras/signs overlay compositionally. */",
        "#ifndef NOEMA_DEVANAGARI_H",
        "#define NOEMA_DEVANAGARI_H",
        f"#define DEV_CP_GLYPHS {len(KEEP_CPS)}",
        "",
    ]
    emit_bytes(lines, "dev_cp_index", bytes(cp_index))
    total = len(cp_index)
    for name, candidates, size in FACES:
        conj = body_conj if name == "dev_body" else title_conj
        texts = [chr(c) for c in KEEP_CPS] + conj
        ascent, raw, meta = render_face(find_font(candidates), size, texts,
                                       TITLE_DROP if name == 'dev_title' else frozenset())
        comp = lz77(raw)
        packed_meta = bytearray()
        for w, h, left, top, adv in meta:
            v = w | (h << 5) | ((left + 8) << 10) | ((top + 8) << 14) | (adv << 19)
            packed_meta += bytes([v & 255, (v >> 8) & 255, (v >> 16) & 255])
        blob = bytearray()
        for core in conj:
            blob.append(len(core))
            blob += bytes(ord(c) - 0x900 for c in core)
        lines.append(f"#define {name.upper()}_GLYPHS {len(texts)}")
        lines.append(f"#define {name.upper()}_CLUSTERS {len(conj)}")
        lines.append(f"#define {name.upper()}_RAW {len(raw)}")
        lines.append(f"#define {name.upper()}_ASCENT {ascent}")
        emit_bytes(lines, f"{name}_meta", bytes(packed_meta))
        emit_bytes(lines, f"{name}_lz", comp)
        emit_bytes(lines, f"{name}_clusters", bytes(blob))
        lines.append("")
        total += len(packed_meta) + len(comp) + len(blob)
        print(f"{name}: {len(texts)} glyphs ({len(conj)} conjuncts), "
              f"raw {len(raw)} -> lz {len(comp)}, meta {len(packed_meta)}, "
              f"clusters {len(blob)}")
    lines.append("#endif")
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: {os.path.getsize(OUT)} bytes, "
          f"{total} bytes of embedded atlas data")


if __name__ == "__main__":
    main()
