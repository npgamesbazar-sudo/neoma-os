# Model inventory — Phase 19A

## Integrated or trained models: NONE

Phase 19A is architecture and IPC contracts only. No model weights are
in this repository, no model has been trained, and no inference runs.
Anything below is a candidate for a later sub-phase, subject to
per-model license verification of the exact weights repository before
installation (the registry refuses descriptors without a license and
SHA-256 checksum for exactly this reason).

## Candidates by sub-phase (to verify, not commitments)

| Sub-phase | Capability | Candidates named in spec | Notes before adoption |
|---|---|---|---|
| 19B | Speech recognition (en + ne, offline, streaming) | Whisper, faster-whisper, wav2vec 2.0, Silero VAD, SpeechBrain | Verify Nepali quality empirically; small Whisper variants are the realistic offline starting point; VAD separate from ASR |
| 19C | Text-to-speech (en + ne, offline) | Piper, Coqui TTS, VITS, XTTS, ONNX Runtime | Voice licenses vary per voice file, not just per engine; Nepali voice availability must be checked, may require training (19K); voice cloning consent-gated by contract already |
| 19D | Audio intelligence | (modular DSP + classifiers TBD) | Format decoding (WAV/MP3/FLAC/OGG/M4A) precedes models |
| 19E | Vision / camera | OpenCV, YOLO, RT-DETR, PaddleOCR, MediaPipe, ONNX Runtime | YOLO weights licensing has historically differed from code licensing — verify exact variant; OCR language packs for Nepali (Devanagari) to verify |
| 19F | Screen understanding | OCR + vision-language model + accessibility tree | Accessibility tree first (exact text, no hallucination); VLM for charts/diagrams; password fields never captured |
| 19G | Image intelligence | Qwen-VL, LLaVA, CLIP, Segment Anything, Stable Diffusion, FLUX | Generation models are large; placement/RAM gates in registry apply; FLUX variants have differing licenses — verify |
| 19H | Video intelligence | FFmpeg, PyAV, OpenCV, VideoMAE, VLM | Frame selection policy before model choice |
| 19I | Multimodal fusion | TBD after 19B–19H | Grounded answers only: never claim to see/hear what was not provided |
| 19K | Own-model training | PyTorch, JAX, Hugging Face, ONNX | Tokenizer → small text model → speech/vision encoders; legally obtained datasets only; start small |

## Rules that already apply (enforced in code)

- No descriptor without license + SHA-256 enters the registry.
- Quarantined (checksum-failed) models cannot run or be silently
  un-quarantined.
- Placement never assumes GPU/NPU; CPU offline fallback always exists
  or the model honestly reports DoesNotFit.
- Language support is declared per model (`languages: ["en", "ne"]`)
  and must be measured, not assumed from a model card.

## Update — Phase 19B (2026-12-25): models actually integrated

Local, offline, checksum-recorded (model.bin SHA-256):
- faster-whisper tiny  `dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1`
- faster-whisper base  `d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9`
- faster-whisper small `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`
Whisper weights are MIT-licensed (OpenAI); Systran CTranslate2
conversions likewise. Stored under .models/*-local (gitignored,
downloaded explicitly, loaded local_files_only).
Measured: English word-perfect (JFK clip) at all sizes; Nepali
language detection correct but transcription poor at all sizes on a
music-backed PSA clip — see DEVELOPMENT_LOG 19B. Default: base
(speed/quality); small available; Nepali needs larger/fine-tuned
model (19K).

## Update — Phase 19C (2026-12-25): TTS voices integrated

Piper ONNX voices under .models/voices (gitignored), SHA-256:
- en_US-ljspeech-medium `6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22` — public domain dataset, English default
- en_US-lessac-medium `5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f` — Blizzard 2013 license, verify before redistribution
- ne_NP-chitwan-medium `093c497b0cbe9385bb3af2f2cf3fbc400fe1e07803b2ab43e369c49991ba7e82` — CC0, Nepali default
- ne_NP-google-medium `4c917f2346a79d2f8d66eac1ecf5e7ca88777036e5930564d514c1e01f1e833c` — CC-BY-SA-4.0 (OpenSLR 43), 18 speakers
Piper engine: MIT (rhasspy/piper, piper-tts). Voice cloning: no
engine integrated — XTTS is non-commercial licensed; consent gate
enforced in code regardless.

## Update — Phase 19E (2026-12-25): vision models integrated

Under .models/vision (gitignored), SHA-256:
- detr-resnet50-int8.onnx `57bdcaccc2cefb1819b4b9a390b51732e7d8425df426f59105905f95f1cb9ef0` — DETR (facebookresearch, Apache-2.0), int8 ONNX via onnx-community
- mobilenetv2-12.onnx `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` — ONNX model zoo, Apache-2.0
- ultraface-rfb320.onnx `34cd7e60aeff28744c657de7a3dc64e872d506741de66987f3426f2b79f88017` — UltraFace (MIT), face detection only
RapidOCR PP-OCR models (Apache-2.0) ship with the pip package.
No face-recognition/identity model is integrated, by design.

## Update — Phase 19G (2026-12-25): image models integrated

Under .models/image (gitignored), SHA-256:
- clip-vision-quantized.onnx `583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299` — CLIP ViT-B/32 vision (MIT)
- clip-text-quantized.onnx `73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a` — CLIP text encoder (MIT)
- caption-encoder-quantized.onnx `6f6e2e27c11303cf533682184543333e7ecb930a734197a0272a1e408aba2766` — ViT-GPT2 captioning encoder (Apache-2.0)
- caption-decoder-merged-quantized.onnx `1f3ec53b5fc3614c0b54ee786755a7ec3007841f57543f8e241499edfadfa98f` — ViT-GPT2 decoder (Apache-2.0)

## Update — Phase 19I (2026-12-25): LLM integrated

Under .models/llm (gitignored):
- smollm2-135m-quantized.onnx `ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39` — SmolLM2-135M-Instruct (Apache-2.0), advisory phrasing/planning only

## Update — Phase 19K (2026-12-25): own-trained models

Under .models/own (gitignored), trained from scratch on
public-domain TinyShakespeare:
- noema-tiny-gpt.onnx `747bf6717e824f2806f96552959e3330fba66027b482de586c821db84c761f25` — 1.33M-param GPT, val ppl 71.6
- noema-trigram.txt `8e6f7f92bf94ffd168992d712f29cce53e346c88167305857ba1c838b4554ad4` — backoff trigram baseline, val ppl ~94
