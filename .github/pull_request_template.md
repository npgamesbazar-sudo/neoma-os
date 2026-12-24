## What changed

<!-- One or two sentences. Which subsystem: kernel / gui / net / ai / wasm / docs / ci -->

## Why

<!-- The problem or milestone this serves. -->

## Verification (real runs, not claims)

- [ ] `make` clean build passes
- [ ] `make test` (QEMU suite) passes - paste the check count
- [ ] Other suites run where relevant: `make test-uefi` / `make test-hw` / `make test-release`
- [ ] Screenshot attached for GUI changes

## Security boundary check

- [ ] No new ambient authority: new capabilities are explicit, gated, and audited
- [ ] AI/automation still cannot perform sensitive actions without user approval
- [ ] No private keys, disk images, or secrets committed
