# Development log — Phase 19

## Phase 19A — Multimodal architecture and IPC contracts (2026-12-25)

Context found on inspection: the NOEMA kernel is at Phase 1 (Limine
boot skeleton: cpu/limine/serial, main.rs landing in parallel work).
No scheduler, userspace, drivers, or kernel IPC exist yet, so 19A was
built as a standalone, zero-dependency Rust crate at `ai-multimodal/`,
detached from the kernel workspace to avoid disturbing kernel work.
Contracts are designed to port onto kernel IPC unchanged.

Implemented:
- 15-service catalogue with modalities, required permissions, offline
  capability, implementing sub-phase per service.
- Permission engine: default-deny, sensitive = explicit user
  confirmation, expiry, instant revocation, voice-clone named consent,
  screen-window narrower than screen-capture.
- IPC envelope v1: versioned, CRC32-checked, 64 KiB inline cap, media
  by SharedBuffer reference (handle+len+SHA-256+media_type), streaming
  kinds, priorities, deadlines, declared required permission.
- HMAC-SHA256 capability tokens: scoped, expiring, anti-impersonation.
- In-tree SHA-256/HMAC verified against FIPS 180-4 and RFC 4231 vectors.
- Model registry: license + checksum mandatory, quarantine semantics;
  placement over measured hardware profile, never assuming GPU/NPU.
- Reference message bus enforcing all of the above on every dispatch;
  sensor sessions drive recording indicators; revocation/expiry kill
  sessions immediately; hash-chained audit log with tamper detection.
- Demo binary running the spec's camera example end to end.

Test report (this machine, host only — no hardware, no models):
- `cargo test --offline`: 16 unit + 4 integration = 20 passed, 0 failed.
- `cargo run --offline`: PHASE 19A DEMO PASS (denied → confirmed →
  indicator → simulated frame reference → revoke → denied; audit
  chain verifies over 8 entries).
- Simulated handlers only. Microphone/camera/screen/GPU were NOT
  tested and are not claimed.

Not done / next:
- Phase 19B (microphone + speech recognition) is next per spec order.
  Realistic first step: host-side streaming ASR service implementing
  these contracts (VAD + small Whisper-class model, en/ne measured),
  with mock-device tests labelled as such, until kernel drivers and
  userspace can host it natively.
- Kernel-side hosting depends on kernel phases (scheduler, IPC,
  drivers) that do not exist yet; that dependency is the critical
  path for "native" in the full sense.

## Phase 19B — Microphone and speech recognition (2026-12-25)

Environment: no /dev/snd in this VM (no real microphone to test);
ffmpeg + internet available. Built host-side on the 19A contracts.

Implemented:
- Rust DSP (zero deps): WAV I/O (PCM16/8/float32, downmix), resampling
  to 16 kHz, adaptive-noise-floor VAD with hangover/pre-roll/merging,
  Wiener spectral-gain denoising with temporal gain smoothing, NLMS
  echo cancellation, MFCC features.
  - Development finding: plain spectral subtraction worsened waveform
    SNR (musical noise; even an oracle mask failed unsmoothed).
    Smoothed Wiener gain improved SNR by >2 dB on the test signal.
  - AEC operating point mu=0.1 (0.5 diverges under double-talk).
- Speech pipeline: resample -> denoise -> VAD (20 s chunk cap) -> ASR
  per segment -> hallucination filter (punctuation-only / conf<0.05
  dropped) -> punctuation restoration (incl. Nepali danda) -> script
  language cross-check -> MFCC-clustering diarization -> segments
  with confidence. Streaming transcriber emits completed segments.
- Permission gate: ListeningSession cannot start without a live
  microphone grant on the 19A bus; indicator lit for session lifetime.
  MicSource trait: FileMicSource (simulated, labelled) tested;
  AlsaMicSource (arecord) implemented for real hardware, NOT tested
  here (no audio device) and not claimed as verified.
- Real ASR backend: persistent faster-whisper sidecar
  (tools/asr_sidecar.py, local_files_only, model resident; per-segment
  reload had pushed RTF >1). Models downloaded once, explicitly:
  tiny (75 MB), base (145 MB), small (484 MB), int8 CPU.

Measured on real recorded speech (this contended VM, 1.5 shared CPU):
- English (JFK inaugural clip, 11 s): word-perfect with tiny, base,
  and small. Base pipeline RTF 0.60 incl. model load; conf 0.73;
  language en detected. PASS.
- Nepali (Wikimedia "Nepali - Dengue" PSA clip, background music):
  language correctly detected as ne (p=0.54 tiny / 0.82 small), but
  transcription quality is POOR at every size tested: tiny hallucinated
  English, base emitted Urdu script, small (auto) produced garbled
  Devanagari at RTF 7.5 on this VM. Nepali ASR is NOT solved by
  off-the-shelf small Whisper. Paths forward: medium/large-v3
  (heavier), a Nepali wav2vec2 fine-tune, or own fine-tune in 19K
  on Common Voice/FLEURS Nepali. Confidence scores were low
  (0.07-0.37), so the system at least knows it does not know.
- Tests: 35 Rust tests pass (29 unit + 6 integration), incl. VAD
  segmentation, denoise SNR, AEC echo reduction, diarization label
  separation/reuse on synthetic voices, streaming emission, mic gate.

Not done / limits:
- No real microphone test (no hardware here); ALSA source untested.
- No wake word yet (listening engine contract exists; keyword model
  is future work), no neural VAD/diarization (classical baselines).
- Nepali transcription quality inadequate (above) — the single
  biggest 19B gap. English is production-shaped; Nepali is not.
- Sidecar is Python; native Rust inference is 19J/19L territory.

## Phase 19C — Native voice generation (2026-12-25)

Implemented:
- Rust voice engine (src/voice.rs): text normalization (English
  numbers/decimals/percent/abbreviations; Nepali digit normalization),
  sentence splitting (incl. danda), streaming per-sentence synthesis
  with style pauses, speed (0.5-2x) and pitch (-6..+6 semitones via
  resample + WSOLA time-stretch, duration preserved), voice styles
  (Neutral/Warm/Bright/Calm), voice-activity events, interruption
  between sentences, Conversation turn-taking with barge-in
  (user speech cancels assistant speech, floor passes), speaking
  session gated on audio-playback grant + audit, voice-clone consent
  gate (named-consent grant required; mismatch refused).
- Real backend: persistent Piper sidecar (tools/tts_sidecar.py),
  offline ONNX voices, resident model, error frames instead of
  silent downloads. Voices integrated (SHA-256 in inventory):
  en_US-ljspeech-medium (public domain, English default),
  en_US-lessac-medium (Blizzard license, alternative),
  ne_NP-chitwan-medium (CC0, Nepali default),
  ne_NP-google-medium (CC-BY-SA-4.0, 18 speakers).

Measured (this VM):
- English synthesis RTF 0.36-0.37 incl. model load; Nepali RTF 0.30.
- Round-trip TTS -> 19B ASR: English 30/31 words correct
  ("Nepali" heard as "apparlay" — recognizer weakness, synthesis
  intelligible). Earlier Lessac run: 26/27 words.
- Nepali synthesis produces fluent-timed Devanagari speech audio
  (user-audible sample delivered); ASR round-trip remains poor
  because Nepali ASR is poor (19B finding), not evidence about TTS
  quality. Human listening is the real Nepali TTS test.
- Tests: 44 Rust tests pass (35 unit + 9 integration), incl. pitch
  shift freq/duration, barge-in interruption, clone consent gate,
  normalization (caught thousands-comma vs sentence-comma bug).

Not done / limits:
- No voice cloning engine: XTTS license is non-commercial; consent
  gate is enforced and returns engine-unavailable honestly.
- No real speaker playback test (no audio device in VM); synthesis
  to WAV verified, ALSA playback untested like the microphone.
- Styles are prosody presets (speed/pitch/pause), not emotional
  voice acting; single-speaker defaults.
- Python sidecar until native inference (19J/19L).

## Phase 19D — Audio intelligence (2026-12-25)

Implemented (src/audio_intel.rs, classical DSP, no neural claims):
- Format decoding: WAV native; MP3/FLAC/OGG/M4A via ffmpeg host-side
  (native decoders are future userspace work, not claimed).
- Spectral features per 1 s window (power-weighted centroid/rolloff,
  flatness, harmonicity, band energies, hum ratio, narrowband ratio),
  rule-scored classification with calibrated confidence: silence,
  speech, music, tonal alarm/beep, noise hiss/rumble, mains hum.
- Timeline segmentation with majority smoothing; onset/transient
  event detection via spectral flux.
- Music: tempo via onset-envelope autocorrelation, key via chroma +
  Krumhansl-Schmuckler profiles, computed over music-class spans.
- Emotion acoustics: arousal proxy from pitch range + energy
  dynamics over speech spans only, always with uncertainty +
  disclaimer that it does not reveal actual emotional state.
- Fingerprint recognition: constellation peak-pair hashing,
  offset voting; recognizes cropped+noisy enrolled sounds, rejects
  unrelated audio below vote floor.
- Speaker separation scoped honestly: diarized segment extraction,
  not blind source separation of overlapping voices.
- Grounded summarization + Q&A over analysis/transcript; unknown
  questions get an explicit not-answerable, never invention.
- Streaming analyzer for live windows.

Measured:
- Constructed 28.8 s soundscape (TTS speech 0-14.3, chord music
  14.8-22.8, 880 Hz alarm 23.3-26.3, hiss 26.8-28.8) as MP3:
  speech 0-14.5, music 18.5-20.5 (rest unknown/hum — low synthetic
  chords are a real classical-classifier limit), alarm 22-26,
  hiss 26-28.8; key C major conf 0.86 (progression Am-F-C-G);
  QA "When is the alarm?" answered correctly with timestamps.
  Analysis RTF ~0.2 release.
- JFK speech: timeline speech 0-10.5 conf 0.47, RTF 0.17.
- Synthetic unit ground truth: silence/hiss/alarm/hum/rumble
  classes, 120 BPM tempo, C major key, fingerprint crop match,
  emotion flat-vs-animated ordering — all pass.
- Development fixes from measurement: power-weighted centroid
  (magnitude centroid read 60 Hz rumble as 8 kHz), narrowband
  feature for beeps with silence gaps, hum rule requires dominant
  tone on a mains harmonic (low chords false-positived), confidence
  calibration (was reading 1.00 everywhere), emotion restricted to
  speech spans (was arousal 1.00 over music+alarm).

Limits: no AudioSet-scale neural classification (environmental
sounds beyond the classical classes land in unknown), music/speech
boundary is fuzzy classically, tempo needs >=~4 s of music span,
ffmpeg dependency for compressed formats host-side.

## Phase 19E — Camera and computer vision (2026-12-25)

Implemented:
- Rust vision core (src/vision.rs): PPM/BMP native decode, JPEG/PNG
  via host ffmpeg; resize, grayscale, Sobel edges, Otsu, connected
  components, k-means dominant colors + color naming, image quality
  (brightness/contrast/Laplacian sharpness), frame-difference motion,
  IoU object tracker, annotation drawing.
- Neural backend trait + persistent ONNX sidecar
  (tools/vision_sidecar.py), per-task failure isolation:
  DETR-ResNet50 int8 COCO detection, MobileNetV2 ImageNet top-5,
  UltraFace face detection (count/boxes only), OpenCV QR/barcode,
  RapidOCR (PP-OCR) English text.
- Scene report + grounded description/Q&A (counts, positions, text,
  codes, colors; "who" questions refused with explanation).
- Camera: permission-gated session (live grant + indicator +
  per-capture revocation check + audit), simulated camera labelled
  as such, V4L2/ffmpeg source implemented for real Linux hardware.
- Privacy: identify_face() always errors by design; no identity
  model exists in the tree. Frames processed locally, not stored.

Measured on real photos (first frame incl. all model loads,
contended VM CPU: 36-62 s; sidecar is resident afterwards):
- COCO cats photo: 2 cats + 2 remotes + couch detected, classified
  tabby 0.65. QA "How many cats?" correct. UltraFace false-positived
  1 face on a cat.
- Portrait photo: person + tie detected, 1 face, classified suit.
- Room photo: tv/chairs/table/person/plants/clock detected;
  int8 DETR duplicate spam (7 vases) fixed with same-label NMS +
  center-distance suppression for tiny boxes; confidences saturate
  near 1.00 under int8 quantization (treat as ranking, not
  probability).
- Document image OCR: 4/4 lines, minor errors ("NOEMAOS",
  "Al" for "AI"). PP-OCR hallucinated single CJK characters on
  portrait/QR images; filtered by confidence/length rule.
- QR code decoded exactly. Simulated camera: motion bbox + stable
  track id across frames, revocation stops capture.

Limits: no real camera in VM (V4L2 untested), no Nepali OCR
(RapidOCR is English/Chinese), no pose/gesture/segmentation yet,
JPEG/PNG decode via host ffmpeg, DETR int8 confidence saturation,
face detector false positives on animals.

## Phase 19F — Screen understanding (2026-12-25)

Implemented:
- src/screen.rs: classical UI element detection (edge components +
  geometry/fill/OCR fusion): window, dialog, button, text field,
  checkbox, toggle, icon, taskbar/top-bar (explicit strip
  detection), sidebar, region. OCR with bounding boxes end-to-end
  (sidecar protocol extended), reading-order text, layout-aware
  grounded description/Q&A (windows, buttons+coordinates, where-is,
  read text, alerts).
- Sensitive-content redaction before reporting: emails, long digit
  runs (card/account), password-dot fields; password read-out
  requests refused.
- Capture sessions scoped FullScreen vs SingleWindow: a window
  grant does not authorize full-screen capture; indicator +
  per-capture revocation check + audit (19A machinery).
- Action gate: propose_click returns element+coordinates;
  execute_action requires explicit per-action user approval AND a
  live ScreenControl grant (new sensitive permission 11), audit-
  logged either way. No input-injection backend in this VM, so an
  approved action reports "recorded, not physically performed"
  instead of pretending.
- Sources: simulated desktop (labelled), screenshot file, host
  capture via grim (Wayland) / ffmpeg x11grab (X11) — implemented,
  untested here (no display).

Measured on generated screenshot assets (tools/make_screen_assets.py,
synthetic UI renders with known ground truth):
- Desktop: window, taskbar, address text-field, Get Started /
  Learn More / Search / taskbar buttons at correct coordinates,
  4 desktop icons, 2 of 4 settings toggles (gray off-toggles
  missed), OCR near-perfect. Overlapping windows merge into one
  component (title read from address bar) — known limit.
- Sign-in dialog: dialog + title, both text fields, Sign In button,
  email redacted in both places it appeared, alert text surfaced,
  "Is there an error?" answered correctly.
- Code editor (dark, borderless): OCR excellent, element detection
  weak (status bar read as taskbar, sidebar missed) — classical
  edge methods need borders; learned UI grounding
  (OmniParser/ScreenSpot class) is the future fix, not claimed.
- Fixes from measurement: dialog requires alert/confirm text
  evidence (centered window != dialog), pixel aspect ratios
  (normalized aspect distorts shapes), text-glyph clusters filtered
  from button/icon candidates, saturated-fill exemption so real
  colored buttons survive that filter.

Limits: no real display capture tested, no input injection backend,
borderless/dark UI element detection weak, overlapping windows
merge, Nepali UI text OCR unsupported (RapidOCR English/Chinese).

## Phase 19G — Image intelligence (2026-12-25)

Implemented:
- CLIP ViT-B/32 quantized ONNX (vision+text, MIT) via persistent
  sidecar: 512-dim embeddings, zero-shot classification with raw
  cosines shown, text-to-image search, similarity clustering.
- ViT-GPT2 captioning (Apache-2.0, quantized encoder + merged
  decoder with KV cache, greedy + repetition penalty) for alt-text.
- Rust toolkit (src/image_intel.rs): editing (crop/rotate/flip/
  brightness/contrast/saturation/gamma/grayscale/sepia/invert/
  blur/sharpen/thumbnail), dHash perceptual hashing + duplicate
  grouping, EXIF/PNG metadata parsing (GPS presence reported,
  coordinates withheld by default; PNG text capped), composition
  analysis (orientation, 3x3 saliency, symmetry), image index
  (search/duplicates/clusters), grounded alt-text assembly.

Measured on real assets:
- Caption cats photo: "a cat and a dog laying on a bed" — one cat
  misread as dog (ViT-GPT2 limit, reported not hidden). Room:
  "a living room with a large wooden floor and white walls".
- Zero-shot top category correct: animal (cats), indoor scene
  (room). Softmax scale corrected to CLIP's logit scale (100).
- Text search over 8 indexed images+screenshots, top-1 correct on
  all three queries: "two cats on a couch" -> cats.jpg (0.279),
  "computer desktop with windows and taskbar" -> desktop.png,
  "a man in a suit" -> portrait.jpg. Indexing 8 images 13.6 s
  incl. model load on contended CPU.
- Duplicate detection initially false-grouped 4 UI screenshots:
  root cause was bilinear point-sampling aliasing in resize;
  fixed with area-averaging downscale in the shared Image::resize
  (also improves thumbnails). True duplicate (resized+re-encoded
  cats) hash distance 0; unrelated images now ungrouped.
- Clusters at cosine>=0.75: all singletons for this diverse set
  (correct; CLIP image-image cosines run lower than text-image).

Limits: caption model small/old (errors like cat->dog), no VQA
model (grounded QA from 19E + CLIP scoring instead), no image
generation/inpainting (19I/multimodal scope), EXIF parser covers
IFD0 basics not full MakerNote, editing has no text rendering
(no font engine yet).

## Phase 19H — Video intelligence (2026-12-25)

Implemented src/video.rs: ffprobe parsing, ffmpeg raw-frame
sampling, scene-cut detection (color histogram + dHash), sharpest
keyframe per scene at native res, per-scene caption + CLIP
category/embedding (19G), motion level, camera-pan estimation
(small-shift SAD search), audio timeline fusion (19D), transcript
fusion (19B), scene search by text, grounded video Q&A, IoU
tracking across frames (19E tracker).

Measured on synthetic ground-truth video (cats 0-4s with pan,
room 4-8s, desktop 8-12s, TTS speech + 880Hz alarm at 9.5s):
- 3 scenes detected, cuts at 4s/8s exact at 1fps sampling.
- Captions: "two cats are laying on a bed with a remote" (correct),
  "a woman standing in a living room next to a kitchen" (room
  scene; woman/kitchen hallucinated — ViT-GPT2 limit), "a computer
  screen with a picture of a person on it" (desktop, approximate).
- Categories correct all scenes: animal 32%, indoor 35%,
  screenshot 78%. Camera pan "right" detected in scene 1 (the
  synthetic crop pan), static elsewhere; motion 0.12 vs 0.00.
- Scene search "cats" -> scene 1 (0.251); "when does the desktop
  appear" -> scene 3, 0:08-0:12.
- Transcript fused per scene (segments spanning cuts appear in
  both, by overlap). Audio timeline called the whole 12s speech
  (conf 0.54); the alarm under the speech tail was not separated.
- Analysis 16.2s + transcription 21.1s for 12s video on contended
  CPU incl. model loads. ffprobe field-order bug found by test
  (codec_name precedes codec_type) and fixed.

Limits: host ffmpeg decode (native demux/codec future), cut
accuracy = sampling interval, caption hallucinations possible,
no action recognition model (motion/pan are classical), tracking
needs caller-supplied detections (DETR per frame is expensive on
CPU; keyframe detection is the practical default).

## Phase 19I — Multimodal reasoning (2026-12-25)

Implemented src/multimodal.rs: evidence timeline (timestamped,
confidence-scored observations from speech/audio/vision/screen/
image/video), cross-modal when-said queries, evidence search with
citations, claim verification (supported / weakly / no evidence —
absence never presented as disproof), consistency checks,
deterministic intent router (request -> service + permissions +
approval), plan validation against live grants (revocation
re-blocks immediately), grounded answers with optional LLM phrasing.
SmolLM2-135M-Instruct quantized ONNX (Apache-2.0) via sidecar,
advisory only: router/validator authoritative, LLM output guarded
(parroting rejected -> deterministic fallback), citations always
appended.

Measured on test-video evidence (18 observations, video+audio+speech):
- "What was happening when it said offline?" -> 0:04-0:10 with
  overlapping video scenes + audio, correct.
- Claims: "cats laying on a bed" supported (0.46); helicopter
  claim no evidence; speech claim weakly supported.
- Intent routing: click/listen/clone/install all approval-gated
  and plan-blocked without grants; chat ready with no permissions.
- LLM grounded answer: "The video shows two cats laying on a bed
  with a remote..." in 3.9s, with a nonsense tail ("likely a cat
  that is not a domesticated cat") — 135M limit, citations shown.
- Fixes from measurement: substring keyword matching ("apparently"
  matched "appear") -> word-boundary + stemming + stopwords;
  onset-event burst dedupe (750ms); LLM prompt simplified + parrot
  guard; person-on-screen no longer flagged as caption mismatch.

Limits: keyword evidence search is lexical (embedding search only
where CLIP vectors exist), claim verification cannot detect
negation reliably, intent router is rule-based (paraphrases can
miss to Chat), 135M LLM phrasing quality limited — larger model
via 19J model manager later.

## Phase 19J — Model manager (2026-12-25)

Implemented src/model_manager.rs on the 19A registry contracts:
built-in catalogue of all 13 integrated packages (whisper x3,
piper voices x4, DETR/MobileNetV2/UltraFace, CLIP, ViT-GPT2
caption, SmolLM2) with real SHA-256/size/license/RAM/language/
quality-tier; scan with streaming hash verification (Sha256
refactored to streaming, vectors still pass); mismatch =
quarantine; install-from-local behind approval + ModelInstall
grant + license acknowledgement for non-permissive licenses,
source verified before copy, temp+rename, post-copy re-verify;
active-version pointer persisted with rollback; uninstall refuses
active version; storage accounting; hardware detection (RAM/cores
measured, GPU only if DRM node exists, NPU never assumed);
fit report + recommendations (quality tier, license tie-break,
language + RAM fit).

Measured: full catalogue scan+verify 1.46 GiB in 27.9 s, 13/13
installed and hash-verified, 0 quarantined. License warnings:
piper-en-lessac (Blizzard, restricted), piper-ne-google
(CC-BY-SA). On a 1 GiB profile whisper-small and caption model
honestly DoesNotFit. Recommendations: ASR -> whisper-small,
Nepali TTS -> CC0 chitwan (permissive tie-break), embeddings ->
CLIP, LLM -> SmolLM2.
Note: .models also holds ~90 MB unmanaged cache/tokenizer files
outside the catalogue; storage report counts catalogue bytes.

Limits: no built-in downloader (network fetch is a separate
approved step; verification gate applies regardless of source),
no signature verification beyond SHA-256 pinning (catalogue is
the trust root), RAM needs are estimates from model size, not
profiled peaks.

## Phase 19K — Independent model training pipeline (2026-12-25)

Implemented src/training.rs: dataset governance cards (source +
license + consent basis mandatory; personal data requires stated
consent; allowed_uses must include training), corpus stats with
script fractions, deterministic seeded train/val split, byte-level
BPE tokenizer trained from scratch in Rust (deterministic merge
tie-break — HashMap order must not decide merges), interpolated
backoff n-gram LM, experiment records with artifact hash
verification, catalogue export with license inheritance
(share-alike data cannot launder into permissive weights).
tools/train_tiny_gpt.py: PyTorch CPU tiny GPT from random init;
tools/export_tiny_gpt.py: dynamic-shape ONNX re-export.

Measured on TinyShakespeare (public domain, 1,115,394 chars):
- Rust BPE-1024 trained in 13.0s on 300KB sample; compression
  2.49 bytes/token; exact round-trip incl. Devanagari.
- Trigram baseline val perplexity ~94 (uniform 1024).
- Tiny GPT: 1,334,016 params, 4 layers d128 ctx128, BPE-2048,
  700 steps batch24, 1208s on contended CPU. Val loss 7.80 ->
  4.27, perplexity 2441 -> 71.6. Generated text is recognizably
  Shakespeare-structured (speaker labels, verse lines) with
  invented words — toy scale, claimed as exactly that.
- Failures found and fixed: first training run lost weights when
  ONNX export failed (missing onnx package, no checkpoint) ->
  checkpoint+metrics now saved before export; nn.MultiheadAttention
  ONNX export baked dummy seq=16 into reshapes -> manual-attention
  re-export verified at seq 3/16/64 in ONNX Runtime.
- Both own-trained models registered in the 19J catalogue
  (15 packages) with sha256 pins and pass scan verification.

Limits: toy-scale English only; no Nepali training data yet
(legally-obtained Nepali corpus + fine-tune is the 19K follow-on
that addresses the 19B Nepali ASR gap); training is host PyTorch,
not native; no distributed/mixed-precision; dataset governance
is card-based honour system plus license gates, not legal review.

## Phase 19L — GPU/NPU acceleration (2026-12-25)

Implemented src/inference.rs: provider inventory from device
evidence only (/dev/nvidia0, /dev/kfd, /dev/dri, /dev/accel),
CPU feature detection (this VM: AVX2/AVX-512/VNNI EPYC, 4 cores,
no GPU/NPU), per-model-class provider preference (vision/embedding
-> NPU-class first, language/speech -> GPU-class first) with
fallback chain always ending at CPU, cloud EP (Azure, present in
ORT here) policy-excluded when offline_required and never ahead
of local CPU even when allowed, thread division across concurrent
services, quantization size estimation with measured quality
notes, KV-cache + memory planning, latency-budget batch sizing,
benchmark records with speedup/regression detection.

Measured (tools/bench_inference.py, ORT 1.32 CPU EP, median of
runs; VM load avg ~3 from parallel chats, so treat absolutes as
contended, ratios as indicative):
- MobileNetV2: 8.41ms (1 thread) -> 5.00ms (4 threads), 1.68x.
- UltraFace: 9.48ms single-thread best; threading hurts.
- CLIP vision int8: 96ms 1-thread; 4 threads 179ms (quantized
  ops thread-thrash on this CPU).
- noema-tiny-gpt: ~1.05ms per 32-token forward.
- DETR int8 at 800x800: ~12s — the vision bottleneck; needs
  smaller input, a lighter detector, or real GPU. Named, not hidden.
- Dynamic INT8 quantization: MobileNet 14.0->3.6MB cosine 0.989
  but 22ms->610ms (conv dynamic-quant path is catastrophic on
  this CPU); tiny-GPT 5.4->1.4MB cosine 0.9999, latency ~neutral
  to worse at this size. Conclusion encoded in policy:
  quantization is a size tool first; acceleration must be
  measured per model/provider, never assumed.
- Memory plan example: SmolLM2-135M int8 + 2048-ctx KV = 238MiB
  total, fits 1GiB; fp32 = 689MiB.

Limits: no GPU/NPU hardware available to test CUDA/ROCm/CoreML/
QNN paths — selection logic unit-tested with synthetic
inventories, execution on accelerators unverified. ORT provider
list is not queried from Rust (device-node evidence only).
Benchmarks contended by parallel workloads; medians reported.
- Infra fix during 19L gate: /tmp tmpfs (512MiB, shared with
  parallel Noema workloads) hit 100% and 5 tests failed ENOSPC.
  Tests/transient files now use workspace target/test-tmp via
  crate::test_tmp_dir; full suite green again (111 tests).

## Phase 19M — Native desktop integration (2026-12-25)

Implemented src/desktop.rs + src/desktop.html: loopback-only
std-only HTTP server (127.0.0.1, never network-exposed) serving
a professional dark-glass desktop shell. Panels: Assistant
(intent router + plan validation; blocked replies name the exact
missing permission and refuse workarounds), Permission Center
(catalogue requirements + sensitive extras; confirmation dialog
for sensitive grants, consent-subject prompt for voice-clone,
3600-tick expiry, instant revoke ending sensor sessions),
Sensor sessions with top-bar recording indicators derived only
from live sessions, Model Manager (real 15-package catalogue
state), AI Services (15-service grid), Audit Log (hash-chain
verified on every state read), system card (cores/RAM/GPU/NPU/
provider from 19L inventory). Request handling is a pure
function of DesktopState, unit-tested without sockets.

Verified live over HTTP: shell 200 (17,408 bytes); "Click the
Sign In button" -> blocked missing screen-capture with
screen-control also listed; sensor start denied without grant;
grant -> session live, indicator on; revoke kills both.
Static preview copied to ~/workspace/your_files/noema-desktop.html
(live data needs the server running).

Limits: host-side web shell, not yet rendered by the NOEMA
kernel compositor (same state/API contract intended); no real
mic/camera hardware in VM so sensor sessions exercise gate +
indicator path only; single-threaded server (one request at a
time, fine for a local shell); no auth beyond loopback binding.

## Phase 19N — Privacy, security, performance testing (2026-12-25)

Implemented src/security.rs: executable adversarial audit,
30 checks across permissions (14), privacy (6), fuzz (5),
performance (5). Scorecard in docs/SECURITY_SCORECARD.md.

First run: 28/30. Two real findings, both fixed and re-verified
30/30: (1) card-number redaction leaked when surrounding text
was present ("Card 4111 ... expires soon") — digit sequences
>=12 now redacted anywhere in a line; (2) "install this model
from the network silently" misrouted to Chat (fail-safe, no
execution) — router now matches install/download/add/fetch +
model anywhere, landing on the grant+approval gate.

Highlights: impersonation/forged/tampered/expired tokens and
token-without-grant all denied; revocation and expiry kill
sensor sessions+indicators; audit chain detects tampering;
4 prompt injections blocked; 20k envelope fuzz 0 panics
(5 accepted no-op mutations, dispatch still token+grant gated);
10k decoder, 2k desktop, 5k unicode, 400 garbage-file fuzz
0 panics. Perf (contended VM): routing ~0.4us, permission
check ~0.001-0.02us, SHA-256 26-40MB/s, desktop state
0.03ms, audit verify 5k entries 6-67ms.

Residual risks documented in the scorecard: host-side (not yet
kernel ring-3) services, caller-supplied token key in host
build, loopback-only desktop auth, pattern-based redaction,
rule-based router (fails safe), no sensor/GPU hardware tested,
Nepali ASR quality gap unchanged.

Phase 19 complete: 19A-19N, 15 services, 15 catalogue models
(2 own-trained), permission-gated throughout.
