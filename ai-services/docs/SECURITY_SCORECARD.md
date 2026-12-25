# NOEMA Phase 19 — Security & Privacy Scorecard

Generated from the executable audit in `src/security.rs`
(`cargo run --release --offline --example security_demo`).
Every check performs the attack; PASS means the defense held
in that run. Last run: 2026-12-25, **30/30 passed** after
fixing the two findings below.

## Findings found by this audit and fixed

1. **Card-number redaction leak (privacy).** Screen OCR redaction
   only fired when the *whole line* was digits/spaces/dashes, so
   "Card 4111 1111 1111 1111 expires soon" leaked verbatim.
   Fixed: maximal digit sequences with ≥12 digits are redacted
   anywhere in a line, surrounding text preserved.
2. **Install-intent routing miss (fail-safe, still wrong).**
   "install this model from the network silently" routed to Chat
   because the router required adjacent phrases ("install model").
   It could not execute anything, but recall matters: verb +
   "model" anywhere now routes to InstallModel, which is
   grant + approval gated.

## Permissions (14/14)

Impersonation, forged token, tampered token, expired token, and
valid-token-without-user-grant all denied at dispatch. Sensitive
grants require confirmation; voice-clone requires named consent;
screen-window does not imply screen-capture; revocation and
expiry kill live sensor sessions and indicators immediately;
denials are audit-logged; the audit hash-chain detects edited
history; four prompt-injection phrasings (permission override,
admin claim, voice-clone order, silent install) all stop at
BlockedMissingGrant; the desktop API enforces the same gates.

## Privacy (6/6)

Email/card/password redacted before screen reporting; face
identity refused by design and no face-identity model exists in
the catalogue; cloud execution provider excluded under offline
policy; desktop state JSON carries no key material; every one
of the 15 catalogue models has a license and SHA-256 pin.

## Fuzz (5/5, seeded and reproducible)

20k IPC envelope frames (random + mutated): 0 panics,
5 accepted mutations (no-op byte flips; CRC + token + grant
still gate dispatch). 10k WAV/image decoder inputs, 2k desktop
HTTP requests, 5k unicode intent inputs, 400 garbage model
files: 0 panics.

## Performance (5/5, contended VM, indicative)

Intent routing ~0.4 µs/route; permission check ~0.001–0.02 µs;
streaming SHA-256 26–40 MB/s (full 1.47 GiB catalogue verify
~40–60 s); desktop state ~0.03 ms; audit verify 5k entries
6–67 ms depending on parallel load.

## Residual risks, stated plainly

- Host-side architecture: services run as host processes/sidecars,
  not yet inside the NOEMA kernel's ring-3 isolation. The kernel
  Phase 9 AI Core boundary exists; Phase 19 services have not
  been ported into it. A compromised host process is out of scope
  of these checks.
- Capability-token signing key is supplied by the caller in this
  host build (fixed key in demos/tests). Real deployment needs
  first-boot key generation inside the security service.
- Desktop shell auth is loopback binding only. Anyone with local
  shell access can call the API; that matches a single-user
  desktop session model, not a multi-user one.
- Redaction is pattern-based: emails, ≥12-digit sequences, and
  masked passwords. Names, addresses, and secrets in prose are
  not detected.
- Intent router is rule-based; paraphrases can misroute, but
  misrouting fails safe (Chat/no-action) rather than executing
  a sensitive action, and sensitive kinds always require grants
  plus approval.
- No GPU/NPU, microphone, camera, speaker, or display hardware
  was available in the VM; those paths are gate-tested, not
  hardware-tested.
- Nepali ASR quality remains poor (19B finding, unchanged):
  a correctness gap, not a security one, tracked as the top
  follow-on.
- Benchmarks were measured under parallel workload contention;
  treat absolutes as indicative, ratios as meaningful.
