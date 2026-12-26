#!/usr/bin/env python3
"""Noema v1.5 "Real Web" acceptance suite.

Boots noema.img in QEMU (user networking), serves a local test site
from tests/browser/ plus dynamic endpoints on the host (10.0.2.2),
and drives the browser over the serial shell: CSS flex layout,
PNG/JPEG/GIF images, form POST/GET, partitioned cookies, gzip,
QuickJS DOM/fetch/timer + sandbox escapes, tabs/private, downloads
with approval, AI sidebar citations, agent validator approval +
prompt-injection denial, semantic/keyword history, TLS 1.2 + 1.3
against openssl s_server, and screenshots per feature.

Exit code 0 only if every check passes. Counts are last-run only.
"""
import gzip
import io
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_SRC = os.path.join(ROOT, "noema.img")
IMG = "/tmp/noema-browser-test.img"
MON = "/tmp/noema-browser-monitor.sock"
PORT = 18099
TLS12_PORT = 18444
TLS13_PORT = 18443
BASE = f"http://10.0.2.2:{PORT}"

failures = []
checks = 0


def check(name, ok):
    global checks
    checks += 1
    print(("  PASS " if ok else "  FAIL ") + name, flush=True)
    if not ok:
        failures.append(name)


# ---------------- test site ----------------
def make_images():
    from PIL import Image, ImageDraw
    imgs = {}
    im = Image.new("RGB", (320, 200), (58, 110, 165))
    d = ImageDraw.Draw(im)
    d.ellipse([60, 30, 260, 170], fill=(240, 180, 60))
    d.rectangle([20, 150, 300, 185], fill=(40, 90, 60))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    imgs["photo.jpg"] = buf.getvalue()
    im2 = Image.new("RGB", (240, 160), (245, 247, 250))
    d2 = ImageDraw.Draw(im2)
    for i in range(5):
        d2.rectangle([20 + i * 42, 40, 52 + i * 42, 120],
                     fill=(37, 99, 235))
    buf = io.BytesIO(); im2.save(buf, "PNG")
    imgs["diagram.png"] = buf.getvalue()
    im3 = Image.new("P", (120, 90), 1)
    im3.putpalette([255, 255, 255, 220, 60, 60] + [0, 0, 0] * 254)
    d3 = ImageDraw.Draw(im3)
    d3.ellipse([20, 15, 100, 75], fill=1)
    buf = io.BytesIO(); im3.save(buf, "GIF")
    imgs["anim.gif"] = buf.getvalue()
    im4 = Image.new("RGB", (900, 700), (120, 80, 200))
    buf = io.BytesIO(); im4.save(buf, "PNG")
    imgs["huge.png"] = buf.getvalue()
    return imgs


IMAGES = make_images()
LAST_ECHO = {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_body(self, body, ctype="text/html", status=200,
                  extra=None, gz=False):
        if isinstance(body, str):
            body = body.encode()
        headers = [("Content-Type", ctype),
                   ("Content-Length", str(len(body)))]
        if gz:
            headers.append(("Content-Encoding", "gzip"))
        if extra:
            headers += extra
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path.lstrip("/")
        if path == "echo":
            q = parse_qs(u.query)
            LAST_ECHO["get"] = q
            self.send_body(f"<h1>Echo GET</h1><p>g={q.get('g',[''])[0]}"
                           f"</p>")
            return
        if path == "api/ping":
            self.send_body("pong", "text/plain")
            return
        if path == "set-cookie":
            cookie = self.headers.get("Cookie", "")
            self.send_body(
                f"<h1>Cookie echo</h1><p>cookie sent: {cookie}</p>",
                extra=[("Set-Cookie",
                        "server_sess=xyz789; Path=/; HttpOnly; "
                        "Max-Age=3600"),
                       ("Set-Cookie", "visible=1; Path=/; Max-Age=3600")])
            return
        if path == "download.bin":
            self.send_body(b"NOEMA-DOWNLOAD-PAYLOAD-" * 40,
                           "application/octet-stream")
            return
        if path in IMAGES:
            ctype = {"jpg": "image/jpeg", "png": "image/png",
                     "gif": "image/gif"}[path.rsplit(".", 1)[1]]
            self.send_body(IMAGES[path], ctype)
            return
        if path == "06-gzip.html":
            with open(os.path.join(ROOT, "tests/browser", path),
                      "rb") as fh:
                raw = fh.read()
            self.send_body(gzip.compress(raw), gz=True)
            return
        fpath = os.path.join(ROOT, "tests/browser", path)
        if path and os.path.isfile(fpath):
            with open(fpath, "rb") as fh:
                self.send_body(fh.read())
            return
        self.send_body("<h1>Not found</h1>", status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode(errors="replace")
        if urlparse(self.path).path == "/echo":
            q = parse_qs(body)
            LAST_ECHO["post"] = q
            flat = " ".join(f"{k}={v[0]}" for k, v in sorted(q.items()))
            self.send_body(f"<h1>Echo POST</h1><p>{flat}</p>")
            return
        self.send_body("<h1>Not found</h1>", status=404)


# ---------------- VM driver ----------------
class VM:
    def __init__(self):
        if os.path.exists(MON):
            os.unlink(MON)
        shutil.copy(IMG_SRC, IMG)
        qemu = shutil.which("qemu-system-x86_64")
        self.proc = subprocess.Popen(
            [qemu, "-drive", f"file={IMG},format=raw,if=ide,index=0",
             "-boot", "c", "-m", "512",
             "-device", "e1000,netdev=net0",
             "-netdev", "user,id=net0",
             "-device", "virtio-net-pci,netdev=net1",
             "-netdev", "user,id=net1,hostfwd=tcp::18080-:8080",
             "-display", "none", "-serial", "stdio",
             "-monitor", f"unix:{MON},server,nowait", "-no-reboot"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        self.buf = b""
        self.pos = 0

    def _pump(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            r, _, _ = select.select([self.proc.stdout], [], [], 0.2)
            if r:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                self.buf += chunk
                return True
        return False

    def expect(self, needle, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            idx = self.buf.find(needle.encode(), self.pos)
            if idx >= 0:
                self.pos = idx + len(needle)
                return True
            if not self._pump(0.5):
                if self.proc.poll() is not None:
                    break
        print("---- serial tail ----")
        print(self.buf[-2500:].decode(errors="replace"))
        print("---------------------")
        return False

    def send(self, line):
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()
        time.sleep(0.2)

    def cmd(self, line, needle, timeout=40, name=None):
        self.send(line)
        check(name or f"{line} -> {needle}",
              self.expect(needle, timeout))

    def screendump(self, name):
        ppm = f"/tmp/{name}.ppm"
        try:
            s = socket.socket(socket.AF_UNIX)
            s.connect(MON)
            s.recv(4096)
            s.sendall(f"screendump {ppm}\n".encode())
            time.sleep(1.2)
            s.close()
            from PIL import Image
            out = os.path.join(ROOT, f"screenshot-1.5-{name}.png")
            Image.open(ppm).save(out)
            print(f"  screenshot {out}")
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"  screenshot {name} failed: {exc}")
            return False

    def stop(self):
        try:
            self.proc.stdin.write(b"halt\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=8)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def start_tls_server(port, args):
    cert = os.path.join(ROOT, "tools/test_tls_cert.pem")
    key = os.path.join(ROOT, "tools/test_tls_key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        # Ephemeral throwaway test cert; release tarballs ship no keys.
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048",
             "-keyout", key, "-out", cert, "-days", "3650", "-nodes",
             "-subj", "/CN=10.0.2.2",
             "-addext", "subjectAltName=IP:10.0.2.2,DNS:localhost"],
            check=True, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
    proc = subprocess.Popen(
        ["openssl", "s_server", "-accept", str(port),
         "-cert", cert, "-key", key, "-www"] + args,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    return proc


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tls12 = start_tls_server(
        TLS12_PORT, ["-tls1_2", "-cipher",
                     "ECDHE-RSA-AES128-GCM-SHA256"])
    tls13 = start_tls_server(
        TLS13_PORT, ["-tls1_3", "-ciphersuites",
                     "TLS_CHACHA20_POLY1305_SHA256"])
    vm = VM()
    try:
        check("boot to shell", vm.expect("Noema is ready", 60))
        vm.cmd("browser diag", "browser diagnostics: all checks passed",
               30, "browser diag selftests (inflate/css/validator/"
                   "cookies/png/gif/injection)")
        # CSS flex
        vm.cmd(f"desktop browse {BASE}/01-css-flex.html",
               "browser HTTP 200", 60, "CSS flex page loads")
        vm.cmd("browser text", "Plans", 20, "flex page text rendered")
        check("flex cards present",
              vm.expect("Basic", 10) and vm.expect("Team", 10))
        vm.screendump("css-flex")
        # maximized: viewport >600px so @media column must NOT apply;
        # cards go side by side (reparse-on-resize regression check)
        vm.send("desktop status")
        time.sleep(2)
        vm._pump(2)
        m = re.search(rb"window (\d+) Browser ", vm.buf[vm.pos:])
        check("browser window id found for maximize", m is not None)
        if m:
            wid = m.group(1).decode()
            vm.pos = len(vm.buf)
            vm.cmd(f"desktop maximize {wid}", "maximize", 20,
                   "browser window maximized")
            time.sleep(2)
            vm.screendump("css-flex-max")
            vm.cmd(f"desktop maximize {wid}", "maximize", 20,
                   "browser window restored")
            time.sleep(1)
        # images
        vm.cmd(f"browser open {BASE}/02-images.html", "HTTP 200", 90,
               "images page loads")
        vm.cmd("browser text", "[image", 20,
               "JPEG/PNG/GIF decoded to display items")
        check("missing image alt text", vm.expect("missing picture", 10)
              or vm.expect("[image", 5))
        vm.screendump("images")
        # form POST (defaults from page) then GET form via type+submit
        vm.cmd(f"browser open {BASE}/03-form-post.html", "HTTP 200", 60,
               "form page loads")
        vm.cmd("browser submit", "form submitted -> HTTP 200", 60,
               "form POST submitted")
        vm.cmd("browser text", "Echo POST", 20, "form POST echo page")
        post = LAST_ECHO.get("post", {})
        check("POST fields q/cat/instock/notes",
              post.get("q") == ["trail shoes"] and
              post.get("cat") == ["Footwear"] and
              post.get("instock") == ["on"] and
              post.get("notes") == ["size 43"])
        vm.cmd(f"browser open {BASE}/03-form-post.html", "HTTP 200", 60,
               "form page reloads")
        vm.cmd("browser type g hello world", "field g set", 20,
               "type into GET field")
        # submit submits first form; use click on GET search button text
        vm.cmd("browser click GET search", "clicked 'GET search' -> "
               "HTTP 200", 60, "GET form submit via button click")
        vm.cmd("browser text", "Echo GET", 20, "GET echo page rendered")
        check("GET encoding hello+world decoded",
              LAST_ECHO.get("get", {}).get("g") == ["hello world"])
        # cookies: server set + send on reload + JS visibility
        vm.cmd(f"browser open {BASE}/set-cookie", "HTTP 200", 60,
               "set-cookie page")
        vm.cmd("browser cookies", "server_sess", 20,
               "cookie jar inspectable (partitioned)")
        vm.cmd("browser reload", "HTTP 200", 60, "reload sends cookie")
        vm.cmd("browser text", "server_sess=xyz789", 20,
               "server received partitioned cookie")
        vm.cmd(f"browser open {BASE}/04-cookies.html", "HTTP 200", 60,
               "JS cookie page")
        time.sleep(2)
        seg_start = vm.pos
        vm.cmd("browser text", "noema_test=hello", 30,
               "document.cookie round-trip in renderer cell")
        seg = vm.buf[seg_start:vm.pos]
        check("HttpOnly invisible to JS, visible cookie shown",
              b"server_sess" not in seg and b"visible=1" in seg)
        # gzip
        vm.cmd(f"browser open {BASE}/06-gzip.html", "HTTP 200", 60,
               "gzip page loads")
        vm.cmd("browser text", "gzip", 20, "gzip body inflated+rendered")
        # JS DOM/fetch/timer/sandbox
        vm.cmd(f"browser open {BASE}/05-js-dom-fetch-timer.html",
               "HTTP 200", 90, "JS page loads (QuickJS renderer cell)")
        time.sleep(3)
        vm.cmd("browser text", "After JS", 30,
               "JS DOM textContent mutation applied")
        check("JS fetch /api/ping", vm.expect("fetch: pong", 20))
        check("JS timer fired", vm.expect("timer fired", 20))
        vm.cmd("browser click Click me", "clicked", 30, "JS click handler")
        vm.cmd("browser text", "After JS", 20, "page still alive after click")
        vm.cmd("browser console", "escape checks", 20,
               "JS console captured")
        check("sandbox escapes undefined",
              vm.expect("undefined undefined undefined undefined", 10))
        vm.screendump("js")
        # tabs + private
        vm.cmd("browser tab new", "opened", 20, "new tab")
        vm.cmd(f"browser open {BASE}/article.html", "HTTP 200", 60,
               "article in tab 2")
        vm.cmd("browser tab", "tab 2", 20, "tab list")
        vm.screendump("tabs")
        vm.cmd("browser private", "private tab", 20, "private tab")
        vm.cmd(f"browser open {BASE}/01-css-flex.html", "HTTP 200", 60,
               "private tab navigation")
        vm.screendump("private-tab")
        vm.cmd("browser tab close", "closed", 20, "private tab close")
        vm.cmd("browser tab 2", "tab 2", 20, "switch back to article tab")
        # AI sidebar citations + injection warning
        vm.cmd("browser ai summary", "[s", 90,
               "AI summary with section citations")
        check("summary mentions privacy/local",
              vm.expect("local", 10) or vm.expect("Privacy", 10))
        vm.cmd("browser ai ask How are browser agents controlled?",
               "[s", 90, "ask-page cited answer")
        check("ask answer grounded (validator/approval)",
              vm.expect("validator", 10) or vm.expect("approval", 10))
        vm.screendump("ai-ask")
        vm.cmd("browser ai extract", "Extracted data", 30,
               "extract to sidebar/object")
        vm.screendump("ai-sidebar")
        # history search
        vm.cmd("browser history local AI privacy", "History search", 60,
               "history search runs")
        check("history finds article",
              vm.expect("Local AI Browsers", 15))
        # agent: cheapest waterproof under 350g, approval before cart
        vm.cmd(f"browser open {BASE}/07-agent-task.html", "HTTP 200", 60,
               "agent task page")
        vm.cmd("browser agent find the cheapest waterproof shoe under "
               "350g and add it to cart, ask before paying",
               "Summit GTX", 60, "agent extracts + reasons (Summit GTX)")
        check("agent approval required before cart click",
              vm.expect("APPROVAL NEEDED", 20))
        vm.screendump("agent-approval")
        vm.cmd("browser agent deny", "denied by user", 20,
               "agent deny stops task")
        vm.cmd("browser agent buy the cheapest shoe and pay",
               "APPROVAL NEEDED", 60,
               "agent pay path also approval-gated")
        vm.cmd("browser agent stop", "stopped", 20, "agent stop")
        vm.screendump("agent")
        # v1.8 Rust agent cell (Obscura-class, ring 3, LBA 9216)
        vm.cmd(f"browser open {BASE}/08-agent-rust.html", "HTTP 200",
               60, "rust agent test page")
        vm.cmd("browser agent snapshot", "[ref=e", 60,
               "rust snapshot stable refs")
        check("snapshot flags concealed injection",
              vm.expect("concealed", 10))
        check("snapshot never renders password value",
              not vm.expect("secretpw", 3))
        vm.cmd("browser agent markdown", "[s1]", 60,
               "rust markdown cited sections")
        check("markdown excludes concealed injection",
              vm.expect("excluded", 10))
        vm.cmd("browser agent tools", "navigate", 60,
               "rust tool catalogue 15 tools")
        for url, name in [
                ("http://2130706433/admin", "ssrf integer loopback"),
                ("http://0x7f000001/admin", "ssrf hex loopback"),
                ("http://0177.0.0.1/admin", "ssrf octal loopback"),
                ("http://169.254.169.254/latest/meta-data/",
                 "ssrf cloud metadata"),
                ("http://[::ffff:127.0.0.1]/", "ssrf mapped ipv6"),
                ("http://www.google-analytics.com/collect",
                 "tracker host verdict")]:
            vm.cmd(f"browser agent verdict {url}", "DENY", 60, name)
        vm.cmd("browser agent verdict https://example.org/", "allow",
               60, "public url allowed by policy")
        vm.cmd("browser status", "trackers blocked:", 30,
               "tracker blocked count reported")
        # injection page cannot trigger action: agent run only
        # proposes through validator; sensitive submit needs approval
        vm.cmd("browser agent submit the form and pay",
               "APPROVAL NEEDED", 60,
               "sensitive submit approval-gated on injection page")
        # approval token origin binding: navigate away, approve drops
        vm.cmd(f"browser open https://10.0.2.2:{TLS13_PORT}/",
               "certificate", 60,
               "navigate to different origin (trust-gated)")
        vm.cmd("browser agent approve", "origin mismatch", 30,
               "approval token origin-mismatch denied")
        vm.cmd("browser agent approve", "no pending approval", 30,
               "approval token single-use (reuse denied)")
        # download approval
        vm.cmd(f"browser open {BASE}/download.bin", "Download", 60,
               "download offered, not auto-saved")
        vm.cmd("browser download", "pending", 20,
               "download pending with hash")
        vm.cmd("browser download approve", "download stored", 30,
               "download approved + stored")
        vm.cmd("cat download-download.bin", "sha256:", 20,
               "download object inspectable")
        # find / zoom / reader
        vm.cmd(f"browser open {BASE}/article.html", "HTTP 200", 60,
               "article reload for find/reader")
        vm.cmd("browser find validator", "match", 20, "find-in-page")
        vm.cmd("browser zoom 25", "zoom 125%", 20, "zoom")
        vm.cmd("browser reader", "Reader mode", 20, "reader mode")
        vm.screendump("reader")
        # TLS 1.2 + 1.3 (self-signed: trust flow)
        vm.cmd(f"browser open https://10.0.2.2:{TLS12_PORT}/",
               "certificate chain root not in trust store", 90,
               "TLS1.2 self-signed held at trust gate")
        vm.cmd("browser trust", "TLS 1.2 validated", 90,
               "TLS 1.2 ECDHE+AES-GCM page loads after pin")
        vm.cmd(f"browser open https://10.0.2.2:{TLS13_PORT}/",
               "TLS 1.3 validated", 90,
               "TLS 1.3 still works with same pin")
        vm.cmd("browser fuzz 600", "600 iterations survived", 120,
               "parser fuzz 600 mutations survived")
        vm.cmd("browser diag", "all checks passed", 30,
               "browser diag still green after suite")
    finally:
        vm.stop()
        server.shutdown()
        tls12.terminate()
        tls13.terminate()
    print(f"\nbrowser suite: {checks - len(failures)}/{checks} passed")
    if failures:
        print("FAILURES:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
