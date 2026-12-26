# Noema Browser — v1.5 "Real Web" + v1.8 Rust agent cell

A super powerful AI-powered web browser, built the Noema way: the AI
runs **locally** (SmolLM2 + MiniLM from v1.4 Open Mind), page content
is **untrusted data** (quoted and cited, never obeyed), JavaScript
runs in a **ring-3 renderer cell** with no ambient authority, and
agentic actions pass a **deterministic validator** — sensitive
actions always need your explicit approval.

## Try it

```
desktop browse https://example.com/     # graphical browser
browser open http://10.0.2.2:8080/      # shell-driven, same engine
browser ai summary                      # cited summary [sN]
browser ai ask what does this page say about privacy?
browser ai extract                      # tables -> object
browser agent find the cheapest shoe and add it to cart
browser agent approve                   # only after review
browser agent snapshot                  # Rust accessibility snapshot [ref=eN]
browser agent markdown                  # Rust cited markdown [sN]
browser agent verdict <url>             # Rust SSRF/tracker policy verdict
browser agent tools                     # 15-tool catalogue JSON
browser history local AI privacy        # semantic/keyword history
browser cookies                         # partitioned jar, inspectable
browser diag                            # executed selftests
```

The address bar is an intention bar: URL, search, question, or task.
Tabs (max 4), private tabs, back/reload, find-in-page, zoom, reader
mode, bookmarks/history/downloads/skills as inspectable objects.

## Capability matrix (honest)

| Area | Works in v1.5 | Limits |
|---|---|---|
| HTML | Bounded DOM parser (512 nodes/tab, nesting depth capped at 18 — deeper markup flattens, protecting the 16 KiB task kernel stack from recursive layout), entities, forms/tables/lists, implied closes | No full HTML5 tree construction (foster parenting, adoption agency); malformed pages degrade to readable text |
| CSS | Cascade + specificity, descendant selectors, class/id/tag, inline styles, `@media` width queries; block/inline/flex row+column, gap, margin/padding/border, width/height px+%, colours (#hex/rgb/named), font-size/weight, text-align | No grid layout (treated as block), no floats/positioning/transforms/animations, no pseudo-classes, no CSS variables; text metrics approximated against the UI font |
| Images | PNG (8/16-bit, palette, filters), GIF first frame (LZW, interlace), JPEG baseline (Huffman, 4:4:4/4:2:2/4:2:0), bounded decode + thumbnails, alt text | Progressive JPEG unsupported (alt text), no WebP/AVIF/SVG rendering, no animation, decode caps 512K pixels |
| Forms | text/search/password/email/checkbox/radio/select/textarea/hidden, GET + POST urlencoded, Enter submits | No multipart/file upload, no form validation UI beyond submit |
| Cookies | Partitioned per top-level site, Domain/Path/Secure/HttpOnly/Max-Age/Expires, third-party blocked, inspectable (`browser cookies`), persisted as object, private tabs discard | Registrable domain = last two labels (no public-suffix list); cookie count/value caps |
| Tabs | 4 tabs, per-tab history/DOM/renderer cell, private tabs (no history/embedding, session cookies dropped) | One browser window; tab state not restored across reboot |
| Downloads | Approval-gated, SHA-256 + size shown before saving, stored inert in disk region + `download-<name>` object, never auto-opened | 128 KiB in-memory offer cap; single download slot region |
| Network | HTTP/1.1 keep-alive (single connection), gzip, chunked, redirects (https→http downgrade blocked), cache with ETag/Last-Modified revalidation, tracker host blocklist, mixed-content blocking | No HTTP/2, no parallel subresource fetch (sequential, bounded), page cap 512 KiB |
| TLS | TLS 1.3 (ChaCha20-Poly1305, X25519) **and TLS 1.2** (ECDHE P-256/X25519 + AES-128/256-GCM, SHA-256/384 PRF), SNI, ALPN http/1.1, X.509 chain + hostname validation, explicit fingerprint pinning | Small built-in root store (many real sites will ask to pin); cert signatures SHA-256 only; no client certs/resumption/renegotiation; AES/P-256 not constant-time |
| JavaScript | QuickJS 2026-06-04 (MIT) in per-tab ring-3 cell, hash-verified blob at LBA 12288, 24 MiB heap limit, fuel/interrupt, DOM subset (`getElementById`, `querySelector(All)`, `createElement`, `appendChild`, `textContent`, click/input listeners, `document.title/cookie`), timers, broker-mediated `fetch` (same-site or https, mixed-content blocked), console capture | No modules/imports, no Intl, no workers/WebSocket/WebGL/canvas, no layout APIs; `require/process/Noema/chrome` undefined; script cap ~48 KiB/page, fetch body via 1.5 KiB IPC |
| AI sidebar | Summarize / ask-page with `[sN]` citations, key points, extract tables to object, compare @tabs, translate/explain via local model, saved Skills (objects) | Extractive-first by design: in-OS QEMU TCG generation is ~0.3 tok/s, so model answers use short context + token caps and only when a model is loaded; 135M local model quality trails cloud browsers — citations compensate |
| Semantic history | MiniLM embeddings of visited pages + cosine search when embed service ready; keyword fallback labelled as such; private tabs never recorded | 32 entries, embeddings in RAM (history object persists URL/title) |
| Agent | **v1.8 Rust agent cell** (Obscura-class, `user/agent`, zero external crates): bounded panic-free HTML parser, accessibility snapshot `[ref=eN]` with concealed-text flagging, cited markdown `[sN]`, SSRF policy (integer/hex/octal loopback, mapped IPv6, cloud metadata denied), tracker suffix matcher, 15-tool catalogue; blob at LBA 9216 hash-verified, `PR_AGENT` = IPC only, arena in demand region. Deterministic planner (extract → compare → propose) + validator ported from the verified prep prototype: page-provenance denied, submit/pay/delete/login/send/download always approval, click-label reclassification ("Pay now"), secret fields user/vault only, dangerous schemes denied, cross-origin flagged, step/nav budgets, kernel-CSPRNG single-use approval tokens bound to action+origin (origin mismatch drops the action), agent navigation SSRF/tracker-denied by the Rust policy cell, hash-chained audit | Rust HTML parser is extraction-grade, not HTML5-complete (no foster parenting/adoption agency); tracker seed list is 23 domains (production needs signed maintained data); no V8/stealth/proxy/CAPTCHA by design; planner is rule-based (price/constraint extraction), not a general web agent; it never completes payment/login itself — approval executes only the exact reviewed click/submit |
| Privacy | Local models only, tracker blocking, cookie partitioning, per-site permissions (`browser perms <site> js|cookies|agent|images on|off`), private tabs | No fingerprinting resistance beyond absent APIs; no DoH (system DNS) |

**Not claimed:** YouTube/Gmail-class web apps. WebGL, media codecs,
service workers, full DOM/CSS/JS spec compliance are multi-year
browser-engine scope. Target: real simple/interactive sites, docs,
blogs, forms, JS-enhanced pages — with local AI on every page.

## Architecture

```
GUI shell (Aurora) — tabs, intention bar, AI sidebar, approval bar
        │ display list / clicks / keys
kernel/browser.c — HTML/CSS/layout, images, forms, cookies, cache,
        │          extractor, AI sidebar, agent validator (broker)
        ├─ net service cell (ring 3) via socket manager + TLS (kernel)
        ├─ renderer cell per tab (ring 3, PR_RENDERER = IPC only)
        │    QuickJS + DOM shim; fetch/cookies/ops broker-mediated
        ├─ agent cell (ring 3, PR_AGENT = IPC only) — Rust snapshot/
        │    markdown/policy; kernel validator stays authoritative
        └─ AI cells (ring 3) — SmolLM2 chat, MiniLM embeddings
objects: history, bookmarks, cookies, downloads, skills, extracts
disk: agent blob LBA 9216, renderer blob LBA 12288 (both SHA-256 verified), downloads LBA 14336
```

Security invariants: renderer/AI never hold ambient authority;
approval cards are drawn by the GUI shell (a page cannot spoof them);
downloads land inert; cert errors are never silently bypassed;
prompt-injection text on a page is flagged in the status line and
treated as data by construction (validator provenance rule).

## Verification

- `tools/test_browser.py` — local test-site suite in QEMU (CSS flex,
  images, form POST/GET, cookies, gzip, JS DOM/fetch/timer/sandbox,
  tabs/private, AI citations, agent approval + deny, download
  approval, find/zoom/reader, TLS 1.2 + 1.3 with pinning, screenshots).
- `browser diag` — in-OS selftests (inflate, URL, cookies, validator
  policy cases, PNG/GIF decode, CSS flex layout, injection flag).
- `browser fuzz N` — deterministic mutation fuzz of HTML/CSS/PNG/GIF/
  JPEG/gzip parsers in-OS (suite runs 600; 5000 verified at release).
  It found and fixed three decoder bugs: GIF LZW min-code overflow,
  PNG chunk-length cast overflow, JPEG SOS table-id bounds.
- `tools/test_tls12_host.c` — TLS 1.2/1.3 vs OpenSSL on the host.
- Final gate: clean rebuild + main/hardware/UEFI/release/AI suites
  on the packaged artifact; last-run counts only.
