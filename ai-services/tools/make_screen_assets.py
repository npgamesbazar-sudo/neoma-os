#!/usr/bin/env python3
"""Generate realistic screenshot test assets for Phase 19F.

These are synthetic UI renders (labelled as such in the dev log),
used to verify element detection/OCR/layout against known ground
truth. Real screenshots from a live desktop would be the next test.
"""
import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(__file__), "..", "testdata", "screens")
os.makedirs(OUT, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def rounded(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def desktop():
    img = Image.new("RGB", (1280, 800), (24, 42, 84))
    d = ImageDraw.Draw(img)
    for y in range(800):  # wallpaper gradient
        d.line([(0, y), (1280, y)], fill=(24 + y // 16, 42 + y // 12, 84 + y // 10))
    # Desktop icons
    for i, (label, color) in enumerate(
        [("Files", (240, 180, 60)), ("Browser", (70, 140, 240)),
         ("Settings", (150, 150, 160)), ("Music", (200, 80, 140))]
    ):
        x, y = 36, 36 + i * 110
        rounded(d, [x, y, x + 56, y + 56], 10, color)
        d.text((x + 2, y + 62), label, fill=(255, 255, 255), font=font(15))
    # Browser window
    rounded(d, [220, 60, 1040, 640], 12, (245, 246, 248), outline=(90, 90, 100), width=2)
    d.rectangle([220, 60, 1040, 108], fill=(52, 58, 72))
    for i, color in enumerate([(235, 90, 80), (240, 190, 70), (90, 200, 110)]):
        d.ellipse([240 + i * 30, 76, 258 + i * 30, 94], fill=color)
    d.text((350, 74), "Noema Browser - Home", fill=(255, 255, 255), font=font(19, bold=True))
    # Address bar
    rounded(d, [248, 124, 880, 164], 8, (255, 255, 255), outline=(170, 175, 185), width=2)
    d.text((264, 133), "https://noema.os/home", fill=(60, 60, 70), font=font(18))
    rounded(d, [896, 124, 1012, 164], 8, (46, 120, 220))
    d.text((930, 133), "Search", fill=(255, 255, 255), font=font(18, bold=True))
    d.text((260, 200), "Welcome to Noema OS", fill=(25, 30, 45), font=font(34, bold=True))
    d.text((260, 256), "Your AI-native operating system.", fill=(70, 75, 90), font=font(20))
    d.text((260, 292), "Voice, vision and screen understanding run offline,", fill=(70, 75, 90), font=font(20))
    d.text((260, 324), "behind permission gates you control.", fill=(70, 75, 90), font=font(20))
    rounded(d, [260, 390, 440, 442], 10, (46, 160, 90))
    d.text((292, 404), "Get Started", fill=(255, 255, 255), font=font(20, bold=True))
    rounded(d, [468, 390, 620, 442], 10, (230, 232, 238), outline=(170, 175, 185), width=2)
    d.text((502, 404), "Learn More", fill=(40, 45, 60), font=font(20))
    # Settings window (smaller, overlapping right)
    rounded(d, [860, 300, 1240, 700], 12, (250, 250, 252), outline=(90, 90, 100), width=2)
    d.rectangle([860, 300, 1240, 344], fill=(70, 76, 92))
    d.text((884, 311), "Settings", fill=(255, 255, 255), font=font(19, bold=True))
    for i, label in enumerate(["Microphone permission", "Camera permission",
                               "Screen capture", "Voice cloning consent"]):
        y = 380 + i * 64
        d.text((892, y), label, fill=(35, 40, 55), font=font(18))
        # toggle
        on = i in (0, 2)
        rounded(d, [1140, y - 2, 1204, y + 28], 15,
                (46, 180, 100) if on else (180, 185, 195))
        knob_x = 1172 if on else 1144
        d.ellipse([knob_x, y + 1, knob_x + 24, y + 25], fill=(255, 255, 255))
    # Taskbar
    d.rectangle([0, 748, 1280, 800], fill=(18, 22, 34))
    rounded(d, [16, 758, 130, 790], 8, (46, 120, 220))
    d.text((42, 765), "Noema", fill=(255, 255, 255), font=font(18, bold=True))
    for i, label in enumerate(["Browser", "Files", "Settings"]):
        x = 160 + i * 150
        rounded(d, [x, 758, x + 132, 790], 8, (42, 50, 70))
        d.text((x + 18, 765), label, fill=(230, 235, 245), font=font(17))
    d.text((1150, 765), "11:36", fill=(255, 255, 255), font=font(18, bold=True))
    img.save(os.path.join(OUT, "desktop.png"))


def dialog():
    img = Image.new("RGB", (1024, 640), (52, 58, 74))
    d = ImageDraw.Draw(img)
    rounded(d, [212, 110, 812, 530], 14, (250, 250, 252), outline=(70, 70, 80), width=2)
    d.rectangle([212, 110, 812, 164], fill=(190, 50, 45))
    d.text((244, 126), "Sign-in failed", fill=(255, 255, 255), font=font(22, bold=True))
    d.text((244, 196), "The password for sush@example.com was incorrect.", fill=(40, 45, 60), font=font(19))
    d.text((244, 236), "Try again or reset your password.", fill=(40, 45, 60), font=font(19))
    d.text((244, 300), "Email", fill=(70, 75, 90), font=font(17, bold=True))
    rounded(d, [244, 330, 780, 376], 8, (255, 255, 255), outline=(170, 175, 185), width=2)
    d.text((260, 341), "sush@example.com", fill=(40, 45, 60), font=font(19))
    d.text((244, 396), "Password", fill=(70, 75, 90), font=font(17, bold=True))
    rounded(d, [244, 426, 780, 472], 8, (255, 255, 255), outline=(170, 175, 185), width=2)
    d.text((260, 437), "••••••••••", fill=(40, 45, 60), font=font(19))
    # Checkbox
    d.rectangle([244, 492, 266, 514], outline=(120, 125, 140), width=2, fill=(255, 255, 255))
    d.line([(248, 503), (254, 510), (263, 496)], fill=(46, 140, 220), width=3)
    d.text((278, 492), "Remember me", fill=(40, 45, 60), font=font(18))
    rounded(d, [470, 486, 610, 534], 10, (230, 232, 238), outline=(170, 175, 185), width=2)
    d.text((508, 499), "Cancel", fill=(40, 45, 60), font=font(19))
    rounded(d, [630, 486, 780, 534], 10, (46, 120, 220))
    d.text((672, 499), "Sign In", fill=(255, 255, 255), font=font(19, bold=True))
    img.save(os.path.join(OUT, "dialog.png"))


def code_editor():
    img = Image.new("RGB", (1280, 800), (30, 32, 40))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 1280, 44], fill=(22, 24, 32))
    d.text((20, 12), "main.rs - noema-kernel", fill=(220, 225, 235), font=font(18, bold=True))
    d.rectangle([0, 44, 240, 800], fill=(36, 38, 48))
    for i, name in enumerate(["src/main.rs", "src/scheduler.rs", "src/memory.rs",
                              "src/ipc.rs", "Cargo.toml", "README.md"]):
        y = 70 + i * 42
        if i == 0:
            d.rectangle([0, y - 6, 240, y + 28], fill=(52, 58, 78))
        d.text((24, y), name, fill=(200, 208, 224), font=font(17))
    lines = [
        ("fn main() {", (240, 200, 120)),
        ("    let kernel = Kernel::boot();", (220, 225, 235)),
        ("    kernel.init_memory();", (220, 225, 235)),
        ("    kernel.start_scheduler();", (220, 225, 235)),
        ("    // Phase 6: filesystem and storage", (130, 190, 130)),
        ("    kernel.mount_filesystem();", (220, 225, 235)),
        ("    loop { kernel.schedule(); }", (220, 225, 235)),
        ("}", (240, 200, 120)),
    ]
    for i, (line, color) in enumerate(lines):
        y = 84 + i * 44
        d.text((276, y), str(i + 1), fill=(110, 118, 140), font=font(18))
        d.text((330, y), line, fill=color, font=font(20))
    d.rectangle([0, 764, 1280, 800], fill=(36, 90, 160))
    d.text((20, 772), "Rust  UTF-8  Ln 1, Col 1  Noema Kernel", fill=(255, 255, 255), font=font(16))
    img.save(os.path.join(OUT, "code-editor.png"))


if __name__ == "__main__":
    desktop()
    dialog()
    code_editor()
    print("screen assets written to", OUT)
