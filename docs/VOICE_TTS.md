# Noema voice TTS: Kokoro quality + Kitten nano native + formant fallback

## v1.8.1: Kitten nano native TTS shipped

KittenTTS **nano** (Apache-2.0, 0.8 family) now runs natively in
the ring-3 voice cell — no ONNX runtime. `user/kitten/` is an own
C reimplementation of the StyleTTS2-class graph (ALBERT text
encoder, text_encoder, duration/F0/energy predictor, decoder,
iSTFTNet generator), golden-tested module by module against the
ONNX graph in prep, with own CMUdict G2P front-end (the reference
phonemizer espeak-ng is GPL and does not ship) and number
expansion. Pack `kitten-nano` is a single 17,926,716 B blob
(NKIT1: NKTP1 int8/fp16 model 14.08 MB + NKTV1 8 voices 1.64 MB +
NKTG1 G2P 2.21 MB), section SHA-256 verified in-cell before
dequantize, whole-pack SHA-256 pinned in
`models/kitten-nano.pack.json`, RO-shared from the model store,
weights never in git/tarball. Same voice cell, same ai-agent
principal, no new rights; voice cloning is not included.

`voice speak [--voice NAME] [--speed MILLI] [--formant] <text>`
picks kitten-nano when installed (speak router rank 60), else the
formant fallback. Voices: Bella/Jasper/Luna/Bruno/Rosie/Hugo/
Kiki/Leo (aliases for expr-voice-{2,3,4,5}-{f,m}); unknown voice
is an error. Synthesis is clause-chunked at word boundaries
(T2 target <=256 frames, hard cap 384, bounded scratch ~34 MB),
pause-trimmed, crossfaded, peak-limited to 0.92, decimated
24k->16k in-cell; STOP barge-in is polled between ALBERT layers,
decoder blocks, generator resblocks and chunks.

Measured quality (host, Whisper-tiny round-trip): multi-sentence
WER int8-all 10.9% vs ONNX 9.9% (+1 word, prep harness); the
landed driver on "Hello Sush. I am Noema, your AI native
operating system. I can read your screen and answer questions
completely offline." = 5.0% (1/20, Noema->Noma). Host RTF ~0.25
int8 VNNI (x86_64); the i686 cell dispatches CPUID: SSSE3 int8
(pmaddubsw, 7-bit activations, host WER-verified 5.0% same
sentence) where present, else fp32 fallback. Default QEMU TCG
CPU (qemu64) has neither VNNI nor SSSE3, so in-OS TCG synthesis
is batch, not realtime: measured 203 s synth for 1.8 s audio
("Noema is ready.", RTF ~113) in-guest; KVM/hardware with
SSSE3+ expected far faster, near host. Kitten **micro** remains a gated catalogue entry
(`models/kitten-tts-micro.pack.json`, different decoder width);
Kokoro-82M quality voice has since landed (below).

## Kokoro-82M quality voice (native C, catalogue-optional)

Kokoro-82M (Apache-2.0, hexgrad) runs natively in the same
ring-3 voice cell: `user/kokoro/` own C reimplementation
(ALBERT proj-512, text_encoder 512ch, predictor + F0/N,
decoder 1024ch, generator 256/128ch iSTFT), golden-tested per
module against the verified numpy reference (bert corr 0.993,
textenc 0.99995, duration logits 0.9994, F0 0.988, N 0.9966,
decoder 0.99995 same-input; generator RMS/peak matched).
Pack `kokoro-82m` is a single 86,004,520 B blob (NKOK1:
NKTP2 int8-per-column/fp16 model 81.70 MB + NKTV1 8 English
voices x510x256 2.09 MB + NKTG1 G2P 2.21 MB), section SHA-256
verified in-cell, whole-pack SHA-256 pinned in
`models/kokoro-82m.pack.json`, built by
`tools/voice/make_kokoro_pack.py`. Catalogue-optional only:
never in the base image or default AI bundle
(`make_ai_image.py` OPTIONAL), name it explicitly to bundle.
Router rank 70 but catalogue RAM 640 MiB (82 MiB pack frames +
512 MiB demand quota), so speak picks Kokoro only on
>=736 MiB-total machines; below that Kitten/formant fallback
and `voice status` says why. `--engine kokoro-82m|kitten-nano|
g2p-dict` overrides. Voices: af_heart (default), af_bella,
af_nicole, af_sarah, am_adam, am_michael, bf_emma, bm_george
(+ short aliases); unknown voice is an error. Same chunking,
polish, STOP barge-in and no-cloning rules as Kitten. The cell
uses a 512 MiB demand VA at 0x60000000 for Kokoro (fp32
weights + scratch exceed the standard 256 MiB region; pack
size and VA overlap are checked at spawn).

Measured (host): named sentence "Noema is an intention native
operating system. Sensitive actions always ask first."
Whisper-tiny round-trip 2/13 words (Noema->NOMA, first->FOAST
on the final clip; an earlier identical-length run heard
first correctly, so that word is borderline);
multi-sentence pangrams mostly exact (vexingly/daft garbled).
Host RTF 1.66 int8 VNNI (faster than ONNX int8 2.1 measured
in prep, slower than the 0.3-0.6 estimate - generator convs
dominate); fp32 host RTF ~3.4. In-OS TCG fp32 is batch, not
realtime: "Hello." (0.61 s audio) took 1001 s wall in the
voice suite (2301 s in an earlier run under heavy parallel
load; RTF ~1600-3800). KVM/hardware with SSSE3+ expected
near host.

The v1.7 formant synthesizer (CMUdict G2P + Klatt-style, 
`user/g2p.h`, `user/tts.h`) remains the always-available
fallback when the kitten pack is absent: robotic but genuinely
intelligible, verified below.

## Measured intelligibility (host, 2026-12-25)

Method: `tools/voice/test_tts_host.c` synthesizes to 16 kHz PCM16
WAVs (peak-normalized to 0.92 for ASR level match; the synthesizer
itself is soft-limited to |peak| ≤ 0.95, pre-norm peaks 0.92–0.95,
RMS ≈ 0.24). Transcription: faster-whisper, Whisper tiny (local
`tiny-local` model from the Nexus speech venv), `language="en"`,
`beam_size=5`, `temperature=0` (required: the default temperature
fallback made transcripts nondeterministic across runs), 1 thread.
WER is word-level Levenshtein on lowercased alpha-only tokens.

Primary sentences (the v1.7 gate set):

| Reference | Whisper tiny transcript | WER |
|---|---|---|
| Noema is ready. | Normally, it's ready. | 2/3 |
| Open the browser and search for Nepal. | Open the browser and search for Nepal | 0/7 |
| Your models are loaded and the microphone is off. | Your models are loaded and the microsoft is also | 2/9 |
| **Total** | | **4/19 = 21.1%** |

That meets the ≤40% ship gate and the ≤25% target. ("Noema" is an
unknown word to Whisper — Kitten's natural voice also round-trips it
as "Noma" — and "microphone is off" → "microsoft is also" is the
main remaining confusion.)

Broader check, 7 more assistant-domain sentences (battery/percent,
confirm/delete/documents, schedule, messages/reply,
browser/weather/Kathmandu, download/file saved,
approval/system settings): **ALL10 total 19/88 = 21.6% WER**, with
3 of 10 sentences transcribed exactly. Known weak spots: word-initial
voiced plosives ("battery" → "letter"), "weather in Kathmandu",
"need a reply", "action" → "section", final /f/ ("off" → "also").
Human intelligibility is likely better than Whisper-tiny WER; tiny
is a weak ASR and these numbers are a floor, not a ceiling.

Iteration history that mattered (all measured, same harness):
cascade resonators with Klatt A=1−B−C buried F2/F3 under F0 rumble
(63% WER) → parallel peak-normalized formant bank + impulse-train
source with tilt → wider formant bandwidths (×2.0) → **pre-consonant
F2 locus transitions** (the single biggest win, ALL10 60% → 39%) →
deterministic ASR settings → locus strength 0.65, rate 0.94,
transition tau ×0.8, HF shelf 0.9 (ALL10 21.6%).

## Design

### G2P (`user/g2p.h`, code only)

- Dictionary is **not compiled in**: ~7,857 pruned CMUdict entries
  are a 144,269-byte (140.9 KiB) binary blob (`g2p.dict.bin`) the
  caller maps from a pack/disk extent and passes by pointer. The
  ring-3 cell code cap is 256 KiB; the table must not ride in code.
  Blob format v1: `NG2P` magic, version, count, entries offset,
  u32 offset table, sorted entries (`u8 wlen, word, u8 plen,
  phoneme bytes`), binary searched, every read bounds-checked
  (blob is untrusted pack data). Phoneme byte = id (0–39, ARPAbet
  subset) | stress<<6.
- Generated by `tools/voice/gen_g2p.py` from CMUdict (126k entries):
  pruned by an embedded frequency ranking (BERT WordPiece vocab
  order ∩ CMUdict, frozen into the tool for reproducibility), plus
  every word in `models/corpus.txt`, a domain vocabulary (OS/UI/
  assistant words), number words, and custom pronunciations
  (Noema `N OW1 M AH0`, Sush, Kathmandu, Nepal/Nepali, AI, OS, USB,
  Wi-Fi, heteronym defaults read/live/close/…). The tool also
  regenerates `user/g2p.h` from its embedded C template so header
  and blob format cannot drift; edit the template in the tool.
  Blob staging: `~/workspace/noema-voice-packs/g2p.dict.bin`
  (dictionaries/weights stay out of git, like other packs).
- Fallbacks, in order: exact lookup → possessive/contraction stems
  → morphological suffix stripping against the dictionary
  (-ies/-ing/-ed/-es/-s/-ly/-er/-est/-ness/-ment/-ity/-ful/-less,
  with voicing assimilation) → all-caps initialism spelling
  (USB-style, ≤4 letters, OOV only) → letter rules (digraphs
  ch/sh/th/ph/wh/ck/ng/qu/gh/kn/wr, vowel teams, silent-e,
  soft c/g, -tion/-sion, doubled-consonant collapse, first-vowel
  stress). A NULL blob is legal: rules-only mode.
- Numbers: cardinals 0–9999, basic ordinals (1st/2nd/3rd/4th…),
  decimals ("1.7" → one point seven), percent, >9999 digit-by-digit.
- Function words are destressed (the/and/is/for/your/…) for prosody.
- Output stream markers: word boundary, short pause (`,;:`), long
  pause (`.!`), question pause (`?`).

### Synthesizer (`user/tts.h`)

- Parallel formant bank: differentiated/impulse glottal source
  (flat harmonics + ~900 Hz tilt, so the fundamental does not bury
  the formants) → peak-normalized resonators F1/F2/F3 + fixed F4,
  per-phoneme targets/bandwidths/durations for 40 phonemes
  (male formant values, bandwidths ×2.0), per-type F2/F3 gains
  (nasal murmur damped). Parallel noise-resonator branch for
  frication (sibilants resonant, F/TH diffuse and quieter — real
  /f/ is ~10 dB below /s/). Plosives = closure (voicing bar if
  voiced) + burst/aspiration noise into the bank at the place
  locus; affricates = closure + frication; HH = aspiration shaped
  by the following vowel; diphthongs glide between targets.
- **Locus transitions**: the last 38% of a vowel glides toward the
  following consonant's F1/F2/F3 locus — the main
  place-of-articulation cue, and the biggest measured win.
- Prosody: F0 118→94 Hz declination, +16% primary-stress accent,
  final fall (statement) / rise (question); duration rules for
  stress, pre-voiced lengthening, word/phrase-final lengthening;
  parameters one-pole smoothed every 5 ms frame (coarticulation).
- Output: 16 kHz mono PCM16 via callback in 256-sample chunks,
  soft-limited |peak| ≤ 0.95. Stop flag + callback return checked
  every chunk (barge-in). Bounded: ≤768 phoneme bytes, ≤640
  segments, ≤45 s per call.
- Freestanding: no libc/libm/malloc, own cos/exp approximations,
  **no writable statics** (ring-3 code pages are read-only). All
  state is in a caller-provided workspace (demand region/arena).
  Verified: 32-bit freestanding compile, text 21,312 B, data 0,
  bss 0, no undefined symbols, `-Wall -Wextra` clean.

## Integration API (for the voice cell)

```c
#include "tts.h"   /* includes g2p.h */

typedef int (*tts_out_cb)(void *ctx, const short *pcm, int n);
    /* 16 kHz PCM16 chunks of <=256 samples; return nonzero to stop */

#define TTS_WORKSPACE_NEEDED  /* 44,288 bytes, 8-byte aligned */

int tts_speak_ex(const char *text,
                 const unsigned char *dict, unsigned dict_len,
                 tts_out_cb cb, void *ctx, volatile int *stop,
                 void *workspace, unsigned workspace_len);
    /* dict: g2p.dict.bin blob mapped read-only (or NULL, rules-only)
       stop: optional; abort at next chunk when *stop != 0 (barge-in)
       returns samples emitted, -1 bad args/too long/workspace small,
       -2 stopped */

int tts_phonemes_ex(const char *text,
                    const unsigned char *dict, unsigned dict_len,
                    char *out, int out_cap,
                    void *workspace, unsigned workspace_len);
    /* debug: "N OW1 M AH0 | IH0 Z | R EH1 D IY0 ." */

int g2p_dict_count(const unsigned char *blob, unsigned len);
    /* entry count, or -1 if blob invalid; validate once at load */
```

Host convenience wrappers `tts_speak()` / `tts_phonemes()` exist
only under `#ifdef TTS_HOST_STATIC` (one static workspace) — never
define that in a ring-3 cell. One utterance per workspace at a time;
separate workspaces may run concurrently (no shared state).

Cell integration notes: map `g2p.dict.bin` read-only from the voice
pack extent (140.9 KiB), allocate `TTS_WORKSPACE_NEEDED` (44,288 B)
in the demand region, gate speaker output behind the speaker
capability with visible speaking indicator + audit (same boundary
as microphone), and wire the stop flag to the barge-in path.
Synthesis is cheap (per-sample: 5 resonators + LCG noise); realtime
in QEMU TCG still needs in-guest measurement, like the LLM.

## Licences

- CMUdict (cmusphinx): BSD-style licence — dictionary data pruned
  and re-encoded; keep attribution in `docs/THIRD_PARTY.md` at
  integration. No espeak-ng (GPL) anywhere in the shipping path;
  it was a host-side prep reference only.
- KittenTTS micro 0.8 weights: Apache-2.0 (legacy 0.8 family).
  KittenTTS 2 flagship weights are Stellon Community License and
  are excluded. Verify per-model before any future Kitten upgrade.
- Frequency ranking derived from BERT WordPiece vocabulary order
  (bge-small-en-v1.5, MIT), frozen as a word list in the generator.
- `user/g2p.h` / `user/tts.h`: original Noema code.

## Limits (honest)

- Robotic formant voice, one fixed male-ish voice. No voice
  cloning — **not shipped**; any future cloning is consent-gated
  (explicit recorded consent of the voice owner, audit, revocation)
  and needs a model that passes the catalogue licence rule.
- English only. **Nepali TTS is deferred**: Kitten/Kokoro are
  English-only (Kokoro Hindi is Hindi, never label it Nepali),
  Piper's Nepali voice is CC-BY-SA with a GPL engine, and no
  permissive Nepali model fits the RAM profiles. Nepali words in
  English text get custom pronunciations (Nepal, Kathmandu, Sush);
  Devanagari text is not spoken by this engine.
- G2P: heteronyms take one default (read = present tense);
  OOV letter rules are approximate; names outside the dictionary
  will sometimes be mispronounced. Dictionary covers ~7.9k words;
  morphology + rules cover much of the rest.
- Prosody is rule-based (declination + stress accents); questions,
  lists and emphasis are only lightly marked. No SSML.
- Numbers: 0–9999 + basic ordinals/decimals/percent; dates, times
  ("9:30" → "nine, thirty"), currency and units are not specially
  expanded yet.
- WER above is host + Whisper tiny. In-guest audio path (device,
  resampling, speaker) is unmeasured until integration; re-run the
  round-trip fixture in-guest before claiming shipped intelligibility.
