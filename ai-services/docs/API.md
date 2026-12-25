# Phase 19A API contracts

All Phase 19 services communicate only through these contracts.
Direct service-to-service calls bypassing the bus are not part of the
architecture.

## Envelope (wire format v1, `src/ipc.rs`)

```
magic "NXAI" | version u8 | kind u8 | priority u8 | permission u8 (0=none)
message_id u64le | correlation_id u64le | source u16le | destination u16le
deadline_tick u64le | payload_tag u8 | payload_len u32le | payload | crc32 u32le
```

- Kinds: Request, Response, Event, Error, StreamChunk, StreamEnd
  (streaming covers partial transcripts, TTS audio, token streams).
- Priorities: Background < Normal < Realtime (voice/camera path).
- Payloads: `Empty`, `Text` (UTF-8, incl. Nepali), `ObjectRef`,
  `SharedBuffer { handle, len, sha256, media_type }` for media.
  Inline cap 64 KiB; frames/camera/audio always go by reference with
  a digest the receiver verifies before use.
- `required_permission` declares what the sender must hold; the bus
  checks token scope **and** a live user grant before routing.
- `deadline_tick` lets receivers drop stale realtime work; 0 = none.

## Capability tokens

`CapabilityToken::issue(key, subject, permissions, now, ttl, nonce)` —
HMAC-SHA256 signed, single-subject, expiring. Verified on every
dispatch (signature, expiry, permission scope) plus subject ==
envelope source (anti-impersonation). The signing key never leaves
`noema-ai-security`.

## Permissions (`src/permission.rs`)

`microphone`, `camera`, `screen-capture`, `screen-window`,
`audio-playback`, `file-read`, `file-write`, `network`,
`model-install`, `voice-clone`.

- Sensitive (mic/camera/screen*/voice-clone): explicit user
  confirmation required; drive recording indicators via sensor
  sessions on the bus.
- `screen-window` (one selected window) never implies
  `screen-capture` (whole desktop).
- `voice-clone` additionally requires naming whose consent it rests on.
- All grants expire; revocation is immediate and kills dependent
  sensor sessions.

## Services (`src/registry.rs::catalogue`)

15 services, each with input/output modalities, required permissions,
offline capability (all true — offline-first is a requirement, not a
feature), and implementing sub-phase. Sensor-owning services declare
their sensitive permission: speech/listening → microphone, camera →
camera, screen → screen-window. Vision/multimodal/inference hold no
sensor permission themselves: they receive frames only through
permission-checked requests, so analysis code can never silently
activate a sensor.

## Models (`src/registry.rs::ModelRegistry`, `place`)

Descriptor: id, version, type, input/output modalities, min RAM/VRAM,
license (mandatory), SHA-256 hex (mandatory), status
(Available/Installed/Loaded/Quarantined), offline flag, languages.
Placement over a measured `HardwareProfile`: RAM is a hard gate; GPU
requires detected hardware + enough VRAM; NPU only for suitable model
types; CPU is the always-available offline fallback; quarantined
models fit nowhere.

## Audit (`src/bus.rs::AuditLog`)

Append-only, SHA-256 hash-chained entries for registration, grants,
revocations, sensor sessions, and every dispatch denial.
`verify_chain()` detects edited/reordered/deleted history. This is
the record the 19M privacy dashboard renders.
