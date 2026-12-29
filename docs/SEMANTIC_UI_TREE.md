# Semantic UI tree — implemented slice (v1.9 Phase B)

Adoption-plan item 3 (Yantrik). Phase B implements AI panel +
Files: `desktop ui-tree ai|files` prints `[ref=eN]` nodes
(role/label/value/verb/bounds/sensitive), audit-logged;
`desktop ui-invoke ai|files <ref>` routes through the existing
click handlers, so sensitive verbs raise the same confirm card
as a mouse click. Delete publishes verb=none. Input values are
never published. Models/Audit tabs publish a single text node
in this slice; Settings/Browser/launcher/WASM are next.

## One tree, two readers
Every native window publishes a bounded tree of nodes:

    struct ui_node {            /* proposed, gui.c-local */
        u8  role;               /* window, tab, button, input,
                                   list, row, switch, text, status */
        u8  state;              /* focused, selected, on, disabled,
                                   sensitive */
        const char *label;      /* static or window-owned buffer */
        const char *value;      /* optional, may be NULL */
        int x, y, w, h;         /* window-relative bounds */
        u8  verb;               /* none, activate, toggle, focus,
                                   set-text (approval-gated) */
    };

- The **agent** reads the tree as verbs (`[ref=eN]` style, like
  the browser agent snapshot) instead of pixels/OCR.
- A **screen reader** later reads the same tree aloud; no second
  accessibility model.
- Labels/values are untrusted display data: reading the tree
  never authorizes an action. Invoking a verb goes through the
  existing approval path (sensitive verbs always confirm;
  argument-bound stamps per adoption item 1).

## Rollout order (Phase B)
1. AI panel (tabs, chips, Mic/Speak/Stop, composer, permission
   switches) and Files (sidebar, rows, preview, actions) first.
2. Settings, Browser chrome, launcher, dock/top bar.
3. WASM windows: nodes declared through the GUI ABI, validated
   and clipped by the kernel like draw commands today.

## Bounds / safety
- Fixed cap per window (e.g. 128 nodes), static storage, no
  allocation in the draw path; tree rebuilt on dirty frames only.
- Snapshot export is read-only and audit-logged per request;
  the requesting cell needs IPC + a UI-read right, never ambient.
- Password/secret fields publish role=input, value=NULL.
- Kernel-size watch: if the table + export exceed ~2 KiB, move
  serialization into the agent cell; gui.c keeps only the table.

## Phase B candidates from the adoption plan
1. Argument-bound approvals (stamp = hash of canonical args,
   max 3 pending, dedupe) — kernel/intent, not Phase A.
2. Notice turns (system-marked context, never user memory) —
   intent/AI broker, not Phase A. Robot intentions in intent.c
   are preserved as landed; do not expand here.
3. Semantic UI tree (this doc) — inside v1.9 Phase B.
4. Hardware-aware model suggestion — with Kokoro catalogue.
5. Egress split, A/B update slots, prompt-injection defusing —
   after UI v1.9.
