#!/usr/bin/env python3
"""Generate kernel/icon_atlas.h from Lucide icons (ISC licence;
Feather-derived icons MIT — see docs/THIRD_PARTY.md).

Downloads only the needed SVGs from the official Lucide repo at a
pinned tag, caches them in tools/icons-src/, records URL + SHA-256
per icon in tools/icons.lock, rasterizes stroke geometry offline
(supersampled PIL, SVG subset: path/line/circle/rect/polyline/
polygon, M/L/H/V/C/S/Q/T/A/Z) and emits 4-bit alpha masks at 32px
(master; largest glyph drawn is 30px) and 20px (symbolic),
packbits-RLE compressed (kernel decodes to BSS at init;
keeps kernel under the 450 KiB signed-update slot). The generated header is committed, so
normal builds are offline and reproducible; rerun this manually to
update the pack:

    python3 tools/gen_icons.py
"""
import hashlib
import math
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "tools", "icons-src")
LOCK = os.path.join(ROOT, "tools", "icons.lock")
OUT = os.path.join(ROOT, "kernel", "icon_atlas.h")
TAG = "1.96.0"
BASE = f"https://raw.githubusercontent.com/lucide-icons/lucide/{TAG}/icons"

# C enum name -> Lucide icon name
ICONS = [
    ("ICON_TERMINAL", "square-terminal"),
    ("ICON_FILES", "folder"),
    ("ICON_MONITOR", "activity"),
    ("ICON_SETTINGS", "settings"),
    ("ICON_EDITOR", "file-text"),
    ("ICON_CALC", "calculator"),
    ("ICON_AI", "message-square"),
    ("ICON_NETWORK", "waypoints"),
    ("ICON_BROWSER", "globe"),
    ("ICON_WASM", "puzzle"),
    ("ICON_LAUNCHER", "layout-grid"),
    ("ICON_SEARCH", "search"),
    ("ICON_X", "x"),
    ("ICON_MINUS", "minus"),
    ("ICON_SQUARE", "square"),
    ("ICON_MAXIMIZE", "maximize-2"),
    ("ICON_ARROW_LEFT", "arrow-left"),
    ("ICON_ROTATE_CW", "rotate-cw"),
    ("ICON_LOCK", "lock"),
    ("ICON_SHIELD", "shield-check"),
    ("ICON_PALETTE", "palette"),
    ("ICON_MONITOR_UI", "monitor"),
    ("ICON_CPU", "cpu"),
    ("ICON_WIFI", "wifi"),
    ("ICON_BELL", "bell"),
    ("ICON_CHECK", "check"),
    ("ICON_PLUS", "plus"),
    ("ICON_TRASH", "trash"),
    ("ICON_SAVE", "save"),
    ("ICON_FILE", "file"),
    ("ICON_FOLDER_OPEN", "folder-open"),
    ("ICON_CLOCK", "clock"),
    ("ICON_CHEVRON_RIGHT", "chevron-right"),
    ("ICON_INFO", "info"),
    ("ICON_ALERT", "triangle-exclamation-point"),
]
SIZES = [32, 20]
SS = 4  # supersample factor


def fetch(name):
    url = f"{BASE}/{name}.svg"
    path = os.path.join(SRC_DIR, f"{name}.svg")
    if os.path.exists(path):
        data = open(path, "rb").read()
    else:
        with urllib.request.urlopen(url, timeout=30) as r:
            data = r.read()
        os.makedirs(SRC_DIR, exist_ok=True)
        open(path, "wb").write(data)
    return url, data


# ---------- SVG subset -> polylines in 24x24 space ----------
TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def parse_path(d):
    toks = TOKEN.findall(d)
    i = 0
    cmd = None
    x = y = sx = sy = 0.0
    prev_c = prev_q = None
    lines = []          # list of point lists
    cur = None

    def num():
        nonlocal i
        v = float(toks[i]); i += 1
        return v

    def flag():
        nonlocal i
        t = toks[i]
        if t in ("0", "1"):
            i += 1
            return int(t)
        # packed flags like "011" — split first char
        toks[i] = t[1:]
        return int(t[0])

    def move(nx, ny):
        nonlocal cur, x, y, sx, sy
        cur = [(nx, ny)]
        lines.append(cur)
        x, y, sx, sy = nx, ny, nx, ny

    def line(nx, ny):
        nonlocal x, y
        if cur is None:
            move(x, y)
        cur.append((nx, ny))
        x, y = nx, ny

    def cubic(x1, y1, x2, y2, nx, ny):
        nonlocal x, y, prev_c
        for k in range(1, 25):
            t = k / 24
            mt = 1 - t
            px = mt**3*x + 3*mt*mt*t*x1 + 3*mt*t*t*x2 + t**3*nx
            py = mt**3*y + 3*mt*mt*t*y1 + 3*mt*t*t*y2 + t**3*ny
            cur.append((px, py))
        prev_c = (2*nx - x2, 2*ny - y2)
        x, y = nx, ny

    def quad(x1, y1, nx, ny):
        nonlocal x, y, prev_q
        for k in range(1, 17):
            t = k / 16
            mt = 1 - t
            px = mt*mt*x + 2*mt*t*x1 + t*t*nx
            py = mt*mt*y + 2*mt*t*y1 + t*t*ny
            cur.append((px, py))
        prev_q = (2*nx - x1, 2*ny - y1)
        x, y = nx, ny

    def arc(rx, ry, rot, large, sweep, nx, ny):
        nonlocal x, y
        if rx == 0 or ry == 0:
            line(nx, ny); return
        rx, ry = abs(rx), abs(ry)
        phi = math.radians(rot % 360)
        cp, sp = math.cos(phi), math.sin(phi)
        dx, dy = (x - nx) / 2, (y - ny) / 2
        x1 = cp*dx + sp*dy
        y1 = -sp*dx + cp*dy
        lam = x1*x1/(rx*rx) + y1*y1/(ry*ry)
        if lam > 1:
            rx *= math.sqrt(lam); ry *= math.sqrt(lam)
        num_ = rx*rx*ry*ry - rx*rx*y1*y1 - ry*ry*x1*x1
        den = rx*rx*y1*y1 + ry*ry*x1*x1
        co = math.sqrt(max(0.0, num_/den)) if den else 0.0
        if large == sweep:
            co = -co
        cx1 = co*rx*y1/ry
        cy1 = -co*ry*x1/rx
        cx = cp*cx1 - sp*cy1 + (x + nx)/2
        cy = sp*cx1 + cp*cy1 + (y + ny)/2
        def ang(ux, uy, vx, vy):
            a = math.acos(max(-1, min(1, (ux*vx+uy*vy) /
                                       (math.hypot(ux, uy)*math.hypot(vx, vy)))))
            return -a if ux*vy - uy*vx < 0 else a
        th1 = ang(1, 0, (x1-cx1)/rx, (y1-cy1)/ry)
        dth = ang((x1-cx1)/rx, (y1-cy1)/ry, (-x1-cx1)/rx, (-y1-cy1)/ry)
        if not sweep and dth > 0:
            dth -= 2*math.pi
        elif sweep and dth < 0:
            dth += 2*math.pi
        steps = max(8, int(abs(dth) / (math.pi/24)))
        for k in range(1, steps + 1):
            t = th1 + dth*k/steps
            px = cx + rx*math.cos(t)*cp - ry*math.sin(t)*sp
            py = cy + rx*math.cos(t)*sp + ry*math.sin(t)*cp
            cur.append((px, py))
        x, y = nx, ny

    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]; i += 1
            if cmd in "Zz":
                if cur is not None:
                    cur.append((sx, sy))
                x, y = sx, sy
                cur = None
                continue
        rel = cmd.islower()
        c = cmd.upper()
        if c == "M":
            nx, ny = num(), num()
            if rel: nx += x; ny += y
            move(nx, ny)
            cmd = "l" if rel else "L"
            prev_c = prev_q = None
        elif c == "L":
            nx, ny = num(), num()
            if rel: nx += x; ny += y
            line(nx, ny); prev_c = prev_q = None
        elif c == "H":
            nx = num() + (x if rel else 0)
            line(nx, y); prev_c = prev_q = None
        elif c == "V":
            ny = num() + (y if rel else 0)
            line(x, ny); prev_c = prev_q = None
        elif c == "C":
            x1, y1, x2, y2, nx, ny = (num() for _ in range(6))
            if rel:
                x1 += x; y1 += y; x2 += x; y2 += y; nx += x; ny += y
            cubic(x1, y1, x2, y2, nx, ny); prev_q = None
        elif c == "S":
            x2, y2, nx, ny = (num() for _ in range(4))
            if rel:
                x2 += x; y2 += y; nx += x; ny += y
            x1, y1 = prev_c if prev_c else (x, y)
            cubic(x1, y1, x2, y2, nx, ny); prev_q = None
        elif c == "Q":
            x1, y1, nx, ny = (num() for _ in range(4))
            if rel:
                x1 += x; y1 += y; nx += x; ny += y
            quad(x1, y1, nx, ny); prev_c = None
        elif c == "T":
            nx, ny = num(), num()
            if rel: nx += x; ny += y
            x1, y1 = prev_q if prev_q else (x, y)
            quad(x1, y1, nx, ny); prev_c = None
        elif c == "A":
            rx, ry, rot = num(), num(), num()
            large, sweep = flag(), flag()
            nx, ny = num(), num()
            if rel: nx += x; ny += y
            arc(rx, ry, rot, large, sweep, nx, ny)
            prev_c = prev_q = None
        else:
            sys.exit(f"unsupported path command {cmd!r} in {d!r}")
    return [ln for ln in lines if len(ln) > 1]


def svg_polylines(data):
    root = ET.fromstring(data)
    ns = "{http://www.w3.org/2000/svg}"
    out = []            # (points, closed)
    for el in root.iter():
        tag = el.tag.replace(ns, "")
        a = el.attrib
        if "transform" in a:
            sys.exit(f"transform not supported: {a['transform']}")
        if tag == "path":
            for ln in parse_path(a["d"]):
                out.append((ln, ln[0] == ln[-1]))
        elif tag == "line":
            out.append(([(float(a["x1"]), float(a["y1"])),
                         (float(a["x2"]), float(a["y2"]))], False))
        elif tag == "circle":
            cx, cy, r = float(a["cx"]), float(a["cy"]), float(a["r"])
            pts = [(cx + r*math.cos(t), cy + r*math.sin(t))
                   for t in [k*math.pi/32 for k in range(65)]]
            out.append((pts, True))
        elif tag == "rect":
            x, y = float(a.get("x", 0)), float(a.get("y", 0))
            w, h = float(a["width"]), float(a["height"])
            rx = float(a.get("rx", 0))
            if rx == 0:
                pts = [(x, y), (x+w, y), (x+w, y+h), (x, y+h), (x, y)]
            else:
                pts = []
                for ccx, ccy, a0 in [(x+w-rx, y+rx, -90), (x+w-rx, y+h-rx, 0),
                                     (x+rx, y+h-rx, 90), (x+rx, y+rx, 180)]:
                    for k in range(9):
                        t = math.radians(a0 + k*90/8)
                        pts.append((ccx + rx*math.cos(t),
                                    ccy + rx*math.sin(t)))
                pts.append(pts[0])
            out.append((pts, True))
        elif tag in ("polyline", "polygon"):
            nums = [float(v) for v in re.findall(
                r"[-+]?(?:\d*\.\d+|\d+\.?)", a["points"])]
            pts = list(zip(nums[0::2], nums[1::2]))
            if tag == "polygon":
                pts.append(pts[0])
            out.append((pts, tag == "polygon"))
        elif tag == "svg":
            continue
        else:
            sys.exit(f"unsupported SVG element <{tag}>")
    return out


def rasterize(polylines, size):
    big = size * SS
    unit = big / 24.0
    width = max(1, int(round(2 * unit)))     # Lucide stroke-width 2
    img = Image.new("L", (big, big), 0)
    dr = ImageDraw.Draw(img)
    for pts, _closed in polylines:
        sp = [(px*unit, py*unit) for px, py in pts]
        if len(sp) > 1:
            dr.line(sp, fill=255, width=width, joint="curve")
        for px, py in (sp[0], sp[-1]):       # round caps
            r = width / 2
            dr.ellipse([px-r, py-r, px+r, py+r], fill=255)
    img = img.resize((size, size), Image.LANCZOS)
    px = list(img.getdata())
    packed = bytearray()
    for i in range(0, len(px), 2):
        hi = px[i] >> 4
        lo = (px[i+1] >> 4) if i + 1 < len(px) else 0
        packed.append((hi << 4) | lo)
    return bytes(packed)


def packbits(data):
    out = bytearray()
    i = 0
    while i < len(data):
        run = 1
        while i + run < len(data) and data[i+run] == data[i] and run < 128:
            run += 1
        if run >= 3:
            out.append(257 - run)
            out.append(data[i])
            i += run
        else:
            start = i
            while i < len(data) and i - start < 128:
                r = 1
                while i + r < len(data) and data[i+r] == data[i] and r < 3:
                    r += 1
                if r >= 3 and i > start:
                    break
                i += 1
            out.append(i - start - 1)
            out += data[start:i]
    return bytes(out)


def main():
    lock_lines = [f"# Lucide icons pinned at tag {TAG} "
                  f"(ISC; Feather-derived MIT — docs/THIRD_PARTY.md)",
                  "# name  url  sha256"]
    atlas = {size: bytearray() for size in SIZES}
    for _enum, name in ICONS:
        url, data = fetch(name)
        digest = hashlib.sha256(data).hexdigest()
        lock_lines.append(f"{name}  {url}  {digest}")
        polys = svg_polylines(data)
        if not polys:
            sys.exit(f"no geometry parsed for {name}")
        for size in SIZES:
            atlas[size] += rasterize(polys, size)
        print(f"{name}: {len(polys)} strokes, sha256 {digest[:12]}")
    open(LOCK, "w").write("\n".join(lock_lines) + "\n")

    lines = [
        "/* Generated by tools/gen_icons.py - do not edit by hand.",
        f" * Lucide icon pack (tag {TAG}, ISC licence; Feather-derived",
        " * icons MIT) rasterized to 4-bit alpha masks, tintable in",
        " * kernel. Provenance + hashes: tools/icons.lock;",
        " * licences: docs/THIRD_PARTY.md. */",
        "#ifndef NOEMA_ICON_ATLAS_H",
        "#define NOEMA_ICON_ATLAS_H",
        "enum icon_id {",
    ]
    for enum, _name in ICONS:
        lines.append(f"    {enum},")
    lines += ["    ICON_COUNT", "};",
              ]
    for size in SIZES:
        data = atlas[size]
        rle = packbits(data)
        lines.append(f"#define ICON_ATLAS{size}_RAW {len(data)}")
        lines.append(f"static const u8 icon_atlas{size}_rle[{len(rle)}]={{")
        for i in range(0, len(rle), 16):
            lines.append("    " + ",".join(str(b) for b in rle[i:i+16]) + ",")
        lines.append("};")
    lines.append("#endif")
    open(OUT, "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT}: {os.path.getsize(OUT)} bytes, "
          f"{len(ICONS)} icons, atlas32 {len(atlas[32])}B "
          f"atlas20 {len(atlas[20])}B (packbits in header)")


if __name__ == "__main__":
    main()
