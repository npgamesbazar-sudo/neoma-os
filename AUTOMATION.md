# Noema OS automation

Everything GitHub can do for this repo, wired up. One workflow file
(`.github/workflows/automation.yml`) plus Dependabot, issue/PR
templates, and CODEOWNERS. Public-repo Actions minutes are free.

## What runs, and when

| Trigger | Jobs | Result |
| --- | --- | --- |
| Push to `main`, PR, tag `v*` | build → QEMU matrix (main / UEFI / hardware) + installer-and-signed-updates suite | Green/red checks on every commit; `noema.img` + `esp.img` + `SHA256SUMS` as a 30-day artifact; boot screenshot artifact |
| Push to `main` (or manual run on `main`) | Pages deploy | Website from `docs/` published to https://npgamesbazar-sudo.github.io/neoma-os/ with a **freshly built** disk image injected, so the live web demo always boots current `main`. First run enables Pages automatically (`configure-pages` with `enablement: true`) — no manual Settings step |
| Tag `v*`, or manual run with a version input | Release | GitHub Release with deterministic source tarball (`tools/release.py`, SHA-256 manifest inside), `noema.img`, `esp.img`, `SHA256SUMS-release.txt`, auto-generated notes |
| Nightly 02:17 UTC (≈08:02 Kathmandu) | CI + fuzzing | 4,000 mutated TLS flights + Ed25519 forgeries and 1,200 mutated WASM modules under ASan/UBSan (`tools/fuzz_parsers.py`) |
| Mondays 03:41 UTC | CodeQL | Static analysis of the C codebase, results in the Security tab |
| Pull request | Dependency review | Flags vulnerable/compromised dependency changes (Actions versions) |
| Weekly (Dependabot) | — | PRs bumping the GitHub Actions versions used here |

The build job installs `gcc-multilib clang lld qemu-system-x86 ovmf`,
restores the `*.b64` binary assets via `tools/unpack_binaries.py`,
builds the BIOS image and UEFI ESP, and fails if a signing key is
ever tracked in git. The shared setup lives in
`.github/actions/setup-noema/action.yml`.

## One-time settings worth flipping

1. **Update-signing secret (recommended).** Without it, every CI build
   mints an ephemeral Ed25519 update key, so signed updates only work
   for that exact build. To have one trust root for all releases:
   generate a key once, keep the private half offline, and add it as
   the repository secret `NOEMA_UPDATE_KEY_PEM`
   (Settings → Secrets and variables → Actions):

   ```sh
   openssl genpkey -algorithm ed25519 -out noema-update-key.pem
   # paste the file contents as the secret value; never commit the file
   ```

2. **Branch protection for `main`** (Settings → Branches): require the
   `Build disk + UEFI images` and QEMU suite checks before merging.
   Optional while solo, valuable the moment contributors arrive.

3. **Code security** (Settings → Code security): secret scanning and
   push protection are free for public repos — turn both on. Dependency
   graph (needed by the dependency-review job) is on by default for
   public repos; enable it there if a PR check ever says otherwise.

4. **Actions permissions** (Settings → Actions → General): the default
   read-only `GITHUB_TOKEN` is correct — the workflow elevates only
   the Pages (`pages: write`, `id-token: write`), Release
   (`contents: write`), and CodeQL (`security-events: write`) jobs.

## Releasing a version

```sh
git tag v1.2
git push origin v1.2
```

CI builds, runs every QEMU suite against that exact image, and only
then publishes the Release. Or run the workflow manually
(Actions → Noema automation → Run workflow) with a version input,
which creates the tag for you.

## Badges for the README

```md
[![Noema automation](https://github.com/npgamesbazar-sudo/neoma-os/actions/workflows/automation.yml/badge.svg)](https://github.com/npgamesbazar-sudo/neoma-os/actions/workflows/automation.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-boot%20in%20browser-blue)](https://npgamesbazar-sudo.github.io/neoma-os/)
```

## Honest limits

- QEMU on GitHub runners is TCG emulation (no KVM guarantee), so the
  AI-generation checks are the slow part; suites have 40-minute caps.
- The Pages demo image is rebuilt from `main` on every push, but the
  website copy in `docs/` still describes whatever version it was
  written for — update the copy when a release changes the story.
- CodeQL with a freestanding `-m32 -nostdinc` manual build can be
  noisy at first; it runs weekly/manual only until its first results
  are triaged, then it can move to push/PR triggers.
- Release tarballs include the built images and screenshots, so they
  are a few MB larger than a pure source snapshot — deliberate, so a
  release is bootable without a toolchain.
