# Noema 1.0 security audit notes

Scope of the v1.0 pass, what was actually checked, and what remains.
This is a self-audit by the system's author, not an external review.

## Checked and verified by executed tests

- **Parser fuzzing (host, ASan+UBSan)** — `tools/fuzz_parsers.py`:
  2000 mutated TLS server flights into the real `tls_connect` parser
  (all rejected, zero crashes), 200 random Ed25519 forgery attempts
  (all rejected), 600 mutated WASM modules into the host runtime
  (zero crashes/hangs). Deterministic seeds.
- **Crypto known answers** — `net tlsdiag` in-guest: SHA-256,
  HMAC-SHA256, ChaCha20-Poly1305 (RFC 8439) + tamper reject, X25519
  (RFC 7748), Ed25519 (RFC 8032) + tamper reject.
- **Update path** — `tools/test_release.py`: tampered bundle rejected
  with system unchanged, valid signed bundle applied, version
  advanced, reboot healthy, rollback restored. Downgrade and
  oversized bundles rejected in code (audited).
- **Installer** — requires exact confirmation token, refuses without
  a slave target, verifies after cloning; installed disk boots
  standalone in the same test.
- **UEFI handoff** — `tools/test_uefi.py` under OVMF: diagnostics,
  ATA, object store, AI, DHCP, desktop all up; memory map conversion
  marks only ConventionalMemory usable.
- **Capability gates** — regression suite denial checks (sandbox,
  WASM imports, AI approval flow, socket/HTTPS/GUI rights) all pass
  in the full QEMU suite.
- **Release hygiene** — deterministic tarball + SHA-256 manifest
  (`tools/release.py`); update private key lives only in `build/`
  and is excluded from packaging.

## Known residual risks (honest list)

- Kernel and native desktop apps are trusted ring-0 code; a bug there
  is a full compromise. Ring-3 cells + WASM are the isolation boundary.
- No NX (32-bit paging without PAE in kernel), no stack canaries in
  kernel, no KASLR. Syscall surface is small but not formally verified.
- TLS: one cipher suite/group, small root store, no revocation or
  EKU/name-constraint enforcement; RNG entropy weak without RDRAND.
  Ed25519 verify is affine (not constant-time) — inputs are public,
  but do not reuse it for secret-dependent checks.
- UEFI loader is unsigned; Secure Boot would reject it until signed
  with an enrolled key. No measured/verified boot claim.
- Update signing key is per-build by default; losing
  `build/update_key.pem` means that build can never accept updates.
  `make clean` rotates it. There is no key-rotation mechanism yet.
- Object store has checksums but no journaling: power loss mid-sync
  can lose the last sync. Installer clones the object store as-is
  (memories/pins included) — treat install media as personal data.
- Intent parser and object-store format have not had a dedicated
  fuzz campaign yet; network stack packet path is tested on the wire
  (Ethernet peer) but not fuzzed with malformed frames.

## v1.4 Open Mind notes

- Open-model packs are untrusted input: directory checksum +
  SHA-256 at pull/image-build, per-tensor CRC32 verified inside
  the ring-3 cell before serving, corrupt pack rejected with the
  previous service kept. Weights map read-only; the cell holds
  no write/net/input capability. Pack parser fuzzing (mutated
  .noempack headers/directories) is still TODO.
- `ai pull` is approval-gated (exact confirm token) and
  hash-pinned; a mirror cannot substitute bytes. Non-catalogue
  packs require a user-supplied SHA-256 and are labeled
  unknown-provenance. Downloads use the same TLS validation /
  explicit pinning as the Browser.
- Demand paging is quota-bounded per cell; quota exhaustion
  kills only the faulting cell. AI token quotas bound generation
  per cell. Router/pull/remove/quota decisions are audit-logged.

## Next audit steps

Intent/object-store/HTML fuzz harnesses, malformed-frame injection
into the net service, syscall argument fuzzing from ring 3, and an
external review of `kernel/tls.c` + `kernel/update.c`.
