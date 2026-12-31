#!/usr/bin/env python3
"""Design-token lint for kernel/gui.c (premium tokens v3).

Fails on:
- radius literals outside {1,2,3,4,6,7,8,10,12,14,16,18,20,24}
  in fill_rounded/border_rounded/glass_fill/glass_panel/
  inset_panel/soft_shadow calls (12 card, 14 chip/tooltip,
  16 window/pill, 18 launcher/topbar, 20 dock, 24 ask pill,
  <=4 small marks/scrollbar/progress)
- banned AI-dialect terms: sparkles, violet token, accent2,
  expensive per-pixel gradient helpers (fill_rounded_grad,
  lerp_color). Depth tokens are allowed: soft_shadow,
  glass_fill/glass_panel/card_panel/inset_panel, edge_hi,
  glass_surf, TH->glow, cached wallpaper gradient.
Raw hex colours live in themes[]/app_colors/accent_choices and a
few page-content whites; surface colours must come from tokens.
"""
import re
import sys

src = open("kernel/gui.c").read()
fails = []

for term in ("sparkle", "COL_VIOLET", "accent2", "fill_rounded_grad",
             "lerp_color"):
    hits = [ln for ln in src.splitlines()
            if term in ln and "deleted" not in ln]
    if hits:
        fails.append(f"banned term {term!r}: {hits[0].strip()}")

ALLOWED = {1, 2, 3, 4, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24}
CALLS = (r"(fill_rounded|border_rounded)(_alpha)?|glass_fill|"
         r"glass_panel|inset_panel|soft_shadow")
for m in re.finditer(r"(" + CALLS + r")\(", src):
    i = m.end()
    depth, args, cur = 1, [], ""
    while i < len(src) and depth:
        ch = src[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if not depth:
                break
        if ch == "," and depth == 1:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
        i += 1
    args.append(cur.strip())
    if len(args) < 5 or args[0].startswith("int "):
        continue  # function definition
    r = args[4]
    line = src[:m.start()].count("\n") + 1
    if r.isdigit():
        if int(r) not in ALLOWED:
            fails.append(f"gui.c:{line} radius {r} not in token set")
    elif r not in ("r", "r-2", "r+3", "r+4", "r+5", "r+7"):
        fails.append(f"gui.c:{line} non-token radius expr {r!r}")

if fails:
    print("token lint FAILED:")
    for f in fails:
        print(" ", f)
    sys.exit(1)
print("token lint ok: radii in {1,2,3,4,6,7,8,10,12,14,16,18,20,24}, "
      "depth tokens allowed, no sparkles/violet/accent2/"
      "expensive gradient helpers")
