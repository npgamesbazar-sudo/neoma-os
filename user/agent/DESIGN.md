# Noema Obscura-class AI browser upgrade — design (Rust, prep)

Sush: "Upgrade web browser for ai like obscura write in rust".

Obscura (h4ckf0r0day/obscura, Apache-2.0) is a Rust headless browser for
AI agents: own DOM/HTML/CSS layout+paint, V8 JavaScript, a CDP server
(Target/Page/Runtime/DOM/Network/Fetch/Input + `LP.getMarkdown`), an MCP
server (~37 tools), parallel scraping, stealth anti-fingerprinting,
tracker blocking (3,520 domains), SSRF private-IP blocking, a
script-execution budget watchdog, screenshots/PDF, ~30 MB RAM / ~70 MB
binary claims.

Noema cannot embed Obscura or V8: 32-bit freestanding kernel, 576 KiB
kernel slot, renderer cell blob ~500 KB (QuickJS), 256 MiB–1 GiB RAM
profiles, local 135M–360M models instead of cloud agents. So this upgrade
adopts Obscura's **agent-first architecture** and reimplements it as a
Rust `no_std` core inside Noema's ring-3 cells, keeping what 1.5 already
proved: QuickJS renderer cells, TLS 1.2/1.3, capability validator,
approval gates, audit log, `[sN]` citations, semantic history.

## Feature map: adopt / adapt / reject

| Obscura feature | Noema decision | Why / how |
|---|---|---|
| Accessibility-style snapshot + element refs | **Adopt** (`crates/snapshot`) | The single biggest agent-quality win: model acts on `[ref=e7]`, never raw HTML/selectors. Budget-pruned for a 135M local model. |
| `LP.getMarkdown` page extraction | **Adopt** (`crates/markdown`) | Emits 1.5-compatible `[sN]` citation sections; concealed text excluded. |
| MCP tool server (~37 tools) | **Adapt** (`crates/agent-proto`, 15 tools) | Same tool shape, but transport is kernel IPC, not a socket. No listening port exists for pages/other processes to reach. Tool descriptions state approval boundaries in-band. |
| CDP server (Target/Page/Runtime/DOM/Network/Fetch/Input) | **Adapt** | Internal protocol only: navigate/snapshot/click_ref/type_ref/evaluate/extract_markdown/screenshot_meta/network_log/cookies/download/submit/scroll/wait_for/tabs/close_tab. External CDP compatibility is not a goal; nothing outside the OS should drive the user's browser. |
| SSRF private-IP blocking | **Adopt** (`crates/policy`) | Incl. integer/hex/octal IP forms, IPv4-mapped IPv6, metadata endpoint denied even if allowlisted, DNS-rebinding re-check at connect. QEMU test host 10.0.2.2 only via explicit host:port allowlist. |
| Tracker blocking (3,520 domains) | **Adapt** | Suffix matcher + list format in policy crate; 23-domain seed only. Production list must be a maintained, permissively-licensed dataset shipped as signed data, not hand-curated code. |
| Script-execution budget watchdog | **Adopt** | Fuel accounting in policy; kernel maps units to QuickJS interrupt quanta (1.5 already proved interrupt + memory-limit stops). |
| Parallel scrape / headless pages | **Adapt** | Parallel *tabs* already exist (4 + private, per-tab renderer cells). Agent gets background tabs with per-site agent permission; no unbounded fan-out — quota per task, audit per action. |
| Fetch interception (Network/Fetch domains) | **Adapt** | `network_log` read-only first (url/status/bytes/blocked). Request *modification* by the agent is a sensitive capability: approval + audit, later phase. |
| Screenshots / PDF | **Adapt** | `screenshot_meta` (dimensions/hash) for the agent; pixels stay in the GUI compositor. PDF export is a GUI feature, not agent surface. |
| V8 JavaScript | **Reject** | ~tens of MB, 64-bit assumptions, JIT W^X conflicts. QuickJS (MIT, ~500 KB blob, ES2025-ish) already integrated and fuzzed in 1.5. |
| Stealth anti-fingerprinting (canvas noise, spoofed profiles) | **Reject evasion, adopt consistency** | Noema presents one honest, coherent identity (`FingerprintProfile`: UA/platform/language/screen/concurrency validated for internal consistency, inspectable in Settings). No spoofing arms race, no pretending to be Chrome. |
| Residential proxies / CAPTCHA solving | **Reject** | Circumvention tooling; also incompatible with local-first privacy and approval model. If a site blocks the agent, the user sees it and decides. |
| Cloud-agent-first UX | **Reject** | Local SmolLM2/Qwen + MiniLM/bge. Snapshot/markdown are sized for small-model context; citations compensate for model size. |
| Own layout/paint engine in Rust | **Defer** | 1.5 CSS/flex/layout lives in `kernel/browser.c` and is gate-verified. Rewriting layout in Rust is a later, separate phase; this prep puts Rust where agents touch the page (snapshot/markdown/policy/protocol), not where pixels are painted. |

## Crate architecture (this prep, zero external crates)

```
crates/dom          no_std tolerant HTML parser -> DOM. Bounded input/
                    nodes/depth/attrs; script/style text never leaks
                    into content; concealed-text detection.
crates/snapshot     DOM -> accessibility snapshot, stable [ref=eN],
                    roles/names/states, budget rendering (interactive
                    + headings first, prose fills, truncation announced).
crates/markdown     DOM -> Markdown with [sN] citation sections, pipe
                    tables, form summaries (hidden values never shown),
                    concealed text excluded + noted.
crates/policy       SSRF guard, tracker matcher, fingerprint-consistency
                    profile + JS prelude, script budget, sensitive-action
                    classification, injection-signal labelling.
crates/agent-proto  Bounded JSON + 15-tool protocol validation:
                    provenance (page = always deny), approval tokens
                    (single-use, bound to action+origin, expiry),
                    evaluate/download/submit/cookie-values approval,
                    https->http downgrade approval, concealed-target deny.
crates/cell         Ring-3 agent cell staticlib: bump arena (4 MiB BSS),
                    tiny C ABI (snapshot/markdown/url_verdict/catalogue),
                    panic handler contained in-cell.
corpus/             Pages copied read-only from noema-browser-prep.
example-*.txt       Golden demo output (form + injection pages).
```

All crates `#![no_std]` + `alloc`. No external crates at all — nothing to
audit for licence/supply-chain, and the whole core is ~3.7k lines
including tests.

## Integration plan (after CI fix + release + v1.6 Many Minds)

Merge order is fixed by in-flight work: (1) CI kernel-size fix and
1.3–1.5 release land, (2) v1.6 Many Minds merge, (3) this upgrade as
v1.7 "Obscura" (name TBD). Do not start integration before (1).

1. **Vendor crates** into `user/agent/` (or `third_party/noema-agent/`)
   in the main tree; build with the pinned Rust toolchain in the
   Makefile as a staticlib blob, same pattern as the QuickJS renderer:
   hash-verified disk extent, `PR_AGENT` IPC-only authority, spawn per
   agent task, arena reset between tasks.
   - Toolchain gap to close first: `i686-unknown-none` has no prebuilt
     std/core artifacts on stable (verified in prep). Options: build
     for `i686-unknown-linux-gnu` and link freestanding with
     `-nodefaultlibs` + own `_start` trampoline (the blob never calls
     libc; verify with `nm -u`), or `-Zbuild-std` on nightly, or
     `x86_64-unknown-none` if/when a 64-bit cell mode exists. Prep proved
     x86_64-unknown-none and i686 codegen; the link step is the only
     unproven piece and must be spiked first at merge.
2. **IPC protocol**: kernel browser service owns tabs/DOM/rendering;
   agent cell receives HTML+URL, returns snapshot/markdown; AI service
   sends tool requests (agent-proto JSON) to the kernel broker, which
   runs `validate()` (policy + approval book in kernel, tokens minted
   from kernel CSPRNG after GUI approval tap — prep's deterministic
   token derivation must not ship), then executes via existing
   renderer/net cells. Every verdict + action appended to audit log.
3. **Replace rule-based planner surface**: 1.5 agent extraction/comparison
   keeps working; new planner consumes snapshot refs + markdown sections.
   Deterministic validator remains authoritative; model proposes,
   policy disposes. Payment/login still never completed by the agent.
4. **Tracker list as data**: ship curated list file in the signed update
   channel; matcher already tested. Seed list is a placeholder.
5. **Fingerprint profile in Settings**: show/edit UA/language/timezone;
   renderer injects `js_prelude()` before page scripts.
6. **Tests at merge**: port prep unit tests into `make test-browser`
   additions (snapshot refs stable, markdown citations, SSRF matrix
   incl. 10.0.2.2 allowlist profile, injection page end-to-end,
   approval replay denied in-OS), fuzz snapshot/markdown entry points
   with mutated corpus in QEMU, full gate last-run counts.

## Budgets (measured in prep)

| Item | Measured | Budget / comparison |
|---|---|---|
| i686 release text (opt=s) | 278,312 B | Renderer blob 500,792 B; agent cell is a separate disk extent, kernel slot untouched |
| i686 release text (opt=z) | 267,164 B | |
| x86_64-unknown-none text | 248,190 B | bare-metal proof |
| Data | 568 B | |
| BSS | 4,194,312 B | 4 MiB bump arena + 8 B; RAM, not blob size. Arena can shrink to 1–2 MiB for 256 MiB profile (snapshot of corpus pages used ~6 KB) |
| Snapshot render | ≤ budget chars, interactive always kept | default 2,000 chars ≈ 500 tokens for 135M ctx |
| DOM bounds | 2 MiB input, 20k nodes, depth 64 | hostile page cannot exhaust arena silently; truncation is explicit |

RAM per agent task: arena (≤4 MiB) + stack + IPC buffers — two orders of
magnitude under Obscura's ~30 MB claim, because layout/paint/JS stay in
the existing renderer cell and are not duplicated.

## Security invariants (unchanged from 1.5, now enforced in Rust)

- Page provenance authorizes nothing, not even reads.
- Sensitive actions (pay/submit/login/delete/send/download/evaluate/
  cookie values/secret typing) require single-use approval bound to the
  exact action+origin; replay, expiry and wrong-action tokens denied.
- Concealed elements are never clickable/typable; concealed text is
  flagged in snapshot, excluded from markdown.
- SSRF guard on navigate/download + resolved-IP re-check; metadata
  endpoint unconditionally denied; tracker domains denied for agent
  navigation and blocked for subresources by the existing 1.5 path.
- Password values never rendered in snapshot/markdown; cookie values
  need approval; secrets typed only from vault with approval.
- Script budget + QuickJS fuel/memory caps bound runaway pages;
  agent task quotas bound runaway agents. Audit everything.
