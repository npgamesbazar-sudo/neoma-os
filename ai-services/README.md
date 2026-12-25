# NOEMA OS — Phase 19: Multimodal AI (19A contracts + 19B speech)

The contract layer for the complete native multimodal AI ecosystem
(Phase 19). All 15 services are catalogued with modalities, required
permissions, offline capability, and the sub-phase that implements
each; the permission/IPC/security semantics they will all share are
implemented and tested here, before any model or sensor code exists.

## Honest status

- The NOEMA kernel is at Phase 1 (Limine/UEFI boot skeleton). There is
  no scheduler, userspace, or kernel IPC yet, so **nothing in this
  crate runs inside the kernel today**. It is a host-testable Rust
  crate (zero external dependencies, builds offline) whose contracts
  port onto kernel IPC unchanged when userspace lands.
- **No models are integrated or trained in 19A.** Speech (19B), voice
  (19C), audio (19D), camera/vision (19E), screen (19F), image (19G),
  video (19H), multimodal reasoning (19I), model manager (19J),
  training pipeline (19K), GPU/NPU (19L), desktop integration (19M),
  and hardening (19N) are separate sub-phases. See
  `docs/MODEL_INVENTORY.md` for candidates vs. reality.
- Camera/mic/screen in tests and the demo are **simulated handlers**.
  No hardware was touched; simulated results are never reported as
  hardware tests.

## Layout

| File | What it enforces |
|---|---|
| `src/registry.rs` | 15-service catalogue; model registry (license + SHA-256 mandatory, quarantine); hardware placement that never assumes GPU/NPU |
| `src/permission.rs` | Default-deny grants; sensitive permissions (mic/camera/screen/voice-clone) require explicit user confirmation; expiry; instant revocation; voice-clone requires named consent |
| `src/ipc.rs` | Versioned CRC-checked envelope; media by `SharedBuffer` reference (handle+len+SHA-256), 64 KiB inline cap; HMAC-SHA256 capability tokens (scoped, expiring) |
| `src/bus.rs` | Reference message bus: token + impersonation + live-grant checks on every dispatch; sensor sessions drive recording indicators; revocation/expiry kill sessions immediately; SHA-256 hash-chained audit log |
| `src/sha256.rs` | In-tree SHA-256/HMAC (FIPS 180-4 / RFC 2104), pinned by published test vectors |
| `src/main.rs` | Demo: "What is happening in front of my camera?" — denied before consent, allowed after, denied again after revoke |
| `tests/phase19a.rs` | Integration tests through the public API only |

## Run

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --offline     # 16 unit + 4 integration tests
cargo run --offline      # Phase 19A demo
```

This crate is deliberately detached from the root kernel workspace
(empty `[workspace]` table in `Cargo.toml`) so it cannot disturb the
kernel build.

## Security invariants (tested, not just documented)

1. No grant → no sensor access, even with a valid capability token.
2. Sensitive grants without explicit user confirmation are refused.
3. A token cannot be forged, privilege-expanded, impersonated, or
   replayed past expiry.
4. Revocation and grant expiry end sensor sessions and indicators
   immediately; indicators derive from live sessions only.
5. A window-scoped screen grant does not imply full screen capture.
6. Models without a license or a valid SHA-256 checksum cannot enter
   the registry; quarantined models cannot run or be un-quarantined
   by a status flip.
7. Audit history is hash-chained; editing an entry breaks verification.
8. Oversized/corrupt IPC frames are rejected, never partially parsed;
   large media moves by verified reference, not inline copy.

## Known limitations of 19A

- In-process reference bus only; no cross-process transport, no
  kernel enforcement yet (kernel has no IPC/userspace — Phase 1).
- Signing key is caller-supplied; real key generation/storage belongs
  to `noema-ai-security` at first boot (19N hardening).
- Tick-based time is abstract; it binds to the kernel clock later.
- No persistence: grants/audit/model registry are in-memory.
- Placement is a policy function over a supplied hardware profile;
  real hardware detection is 19L.

## Phase 19B — speech recognition (added 2026-12-25)

`src/audio.rs` (WAV/resample), `src/dsp.rs` (VAD, Wiener denoise,
NLMS echo cancellation, MFCC), `src/speech.rs` (pipeline, diarization,
punctuation, en/ne language ID, streaming, permission-gated listening
session, ASR backends), `tools/asr_sidecar.py` (persistent
faster-whisper, offline), `examples/speech_demo.rs`.

```sh
cargo run --release --offline --example speech_demo -- testdata/jfk.wav
cargo run --release --offline --example speech_demo -- <file.wav> ne
```

English verified word-perfect on recorded speech (base model, RTF
0.60). Nepali: language detection correct, transcription quality poor
with tiny/base/small — measured and documented in
`docs/DEVELOPMENT_LOG.md`, not hidden. No real microphone in this VM;
ALSA source implemented but hardware-untested.

## Phase 19C — voice generation (added 2026-12-25)

`src/voice.rs` (normalization, streaming synthesis, speed/pitch,
styles, interruption/barge-in turn-taking, speaking + clone-consent
gates), `tools/tts_sidecar.py` (persistent Piper, offline),
`examples/voice_demo.rs`. English default voice is public-domain
LJSpeech; Nepali default is CC0 Chitwan.

```sh
cargo run --release --offline --example voice_demo -- en out.wav "Hello Noema."
cargo run --release --offline --example voice_demo -- ne out.wav "नमस्ते, म नेक्सस हुँ।"
```

Synthesis RTF ~0.3-0.37; English TTS->ASR round-trip 30/31 words.
No cloning engine (XTTS license); consent gate enforced anyway.

## Phase 19D — audio intelligence (added 2026-12-25)

`src/audio_intel.rs`: WAV/MP3/FLAC/OGG/M4A decoding, spectral
features, sound/noise classification with calibrated confidence,
timeline + event detection, music tempo/key, emotion-acoustic proxy
with uncertainty + disclaimer, fingerprint recognition of known
sounds, speaker segment extraction, grounded summary + Q&A,
streaming analyzer. Classical DSP — no AudioSet neural claims.

```sh
cargo run --release --offline --example audio_demo -- testdata/soundscape.mp3 --transcribe "When is the alarm?"
```

## Phase 19E — camera and computer vision (added 2026-12-25)

`src/vision.rs` (decode/ops/colors/quality/motion/tracking/scene
report/Q&A, permission-gated camera session, simulated + V4L2
sources), `tools/vision_sidecar.py` (DETR detection, MobileNetV2
classification, UltraFace face detection, OpenCV QR/barcode,
RapidOCR), `examples/vision_demo.rs`. Face identity recognition is
refused by design — count/location only.

```sh
cargo run --release --offline --example vision_demo -- testdata/images/cats.jpg "How many cats?"
cargo run --release --offline --example vision_demo -- --sim-camera
```

## Phase 19F — screen understanding (added 2026-12-25)

`src/screen.rs`: UI element detection (windows/dialogs/buttons/
fields/toggles/icons/taskbar) fused with OCR boxes, reading-order
text, sensitive-content redaction, alert detection, grounded
screen Q&A, scoped capture sessions (window grant != full-screen),
and an action gate — clicks can be proposed with coordinates but
execution needs per-action approval + ScreenControl grant.

```sh
cargo run --release --offline --example screen_demo -- testdata/screens/dialog.png "Is there an error?"
cargo run --release --offline --example screen_demo -- --sim "What's on my screen?"
```

## Phase 19G — image intelligence (added 2026-12-25)

`src/image_intel.rs` (editing ops, perceptual hash/duplicates,
EXIF metadata with GPS withheld, composition, embedding index,
alt-text), `tools/image_sidecar.py` (CLIP embeddings + ViT-GPT2
captioning), `examples/image_demo.rs`.

```sh
cargo run --release --offline --example image_demo -- testdata/images/cats.jpg
cargo run --release --offline --example image_demo -- --search "two cats on a couch"
```

## Phase 19H — video intelligence (added 2026-12-25)

`src/video.rs`: probe, frame sampling, scene cuts, per-scene
caption/category/embedding/motion/camera-pan, audio+transcript
timeline fusion, scene search by text, video Q&A, frame tracking.

```sh
cargo run --release --offline --example video_demo -- testdata/video/noema-test.mp4 "When does the desktop appear?"
```

## Phase 19I — multimodal reasoning (added 2026-12-25)

`src/multimodal.rs`: evidence timeline across all modalities,
cross-modal Q&A, claim verification, consistency checks, intent
router + plan validation against live grants, grounded answers
with advisory SmolLM2-135M phrasing (`tools/llm_sidecar.py`).

```sh
cargo run --release --offline --example multimodal_demo
```

## Phase 19J — model manager (added 2026-12-25)

`src/model_manager.rs`: catalogue of all integrated models with
SHA-256/license/RAM metadata, verified scan + quarantine,
gated install, active-version rollback, storage/fit/recommend.

```sh
cargo run --release --offline --example model_demo
```

## Phase 19K — independent model training pipeline (added 2026-12-25)

`src/training.rs`: dataset governance cards (source/license/
consent required, personal-data consent check), corpus stats,
deterministic split, byte-level BPE tokenizer trained from
scratch, backoff n-gram baseline with perplexity, experiment
records, catalogue export with license inheritance.
`tools/train_tiny_gpt.py`: tiny GPT trained from random init on
public-domain TinyShakespeare, ONNX export + metrics.

```sh
cargo run --release --offline --example training_demo
.venv-speech/bin/python tools/train_tiny_gpt.py --steps 900
```

## Phase 19L — GPU/NPU acceleration (added 2026-12-25)

`src/inference.rs`: honest accelerator detection, per-model
provider selection with CPU fallback chain, cloud EP excluded
by offline policy, thread division across services, quantization
+ KV-cache memory planning, batch sizing, benchmark records
with regression detection. `tools/bench_inference.py`: measured
latencies + dynamic-INT8 quantization experiment.

```sh
cargo run --release --offline --example inference_demo
.venv-speech/bin/python tools/bench_inference.py
```

## Phase 19M — native desktop integration (added 2026-12-25)

`src/desktop.rs` + `src/desktop.html`: desktop shell served on
loopback by a std-only Rust HTTP server. Assistant panel wired
to the intent router, Permission Center wired to the live grant
engine (sensitive confirmation, voice-clone consent, instant
revoke), recording indicators from live sensor sessions, model
manager + services + hash-chained audit views.

```sh
cargo run --release --offline --example desktop_demo
# open http://127.0.0.1:8765/
```

## Phase 19N — privacy, security, performance testing (added 2026-12-25)

`src/security.rs`: executable adversarial audit (30 checks:
token forgery/impersonation, gate bypass, revocation/expiry,
audit tampering, redaction, prompt injection, seeded parser
fuzzing, performance budgets). Scorecard with residual risks:
`docs/SECURITY_SCORECARD.md`.

```sh
cargo run --release --offline --example security_demo
```
