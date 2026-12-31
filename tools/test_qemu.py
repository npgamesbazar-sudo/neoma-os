#!/usr/bin/env python3
"""End-to-end test: boot Noema in QEMU twice and drive the intent console
over the serial mirror. Verifies boot diagnostics, intent handling, the
capability gate (AI write held for approval, sandbox denied), scheduling,
e1000 ARP+ICMP, and object-store persistence across a reboot.
Also captures a screenshot via the QEMU monitor."""
import os, re, select, shutil, socket, ssl, struct, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_SRC = os.path.join(ROOT, "noema.img")
IMG = "/tmp/noema-test.img"
MON = "/tmp/noema-monitor.sock"
QEMU = shutil.which("qemu-system-x86_64") or shutil.which("qemu-system-i386")

failures = []
def check(name, ok):
    print(("  PASS " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)

class VM:
    def __init__(self, peer=False):
        if os.path.exists(MON):
            os.unlink(MON)
        net_args = (["-device", "virtio-net-pci,netdev=net1",
                     "-netdev", "socket,id=net1,connect=127.0.0.1:19001"]
                    if peer else
                    ["-device", "e1000,netdev=net0",
                     "-netdev", "user,id=net0",
                     "-device", "virtio-net-pci,netdev=net1",
                     "-netdev",
                     "user,id=net1,hostfwd=tcp::18080-:8080"])
        self.proc = subprocess.Popen(
            [QEMU, "-drive", f"file={IMG},format=raw,if=ide,index=0",
             "-boot", "c", "-m", "256"] + net_args +
            ["-display", "none", "-serial", "stdio",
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
    def expect(self, needle, timeout=15):
        """Wait until needle appears after the current read position."""
        end = time.time() + timeout
        while time.time() < end:
            idx = self.buf.find(needle.encode(), self.pos)
            if idx >= 0:
                self.pos = idx + len(needle)
                return True
            if not self._pump(0.5):
                if self.proc.poll() is not None:
                    break
        print("---- serial output so far (tail) ----")
        print(self.buf[-3000:].decode(errors="replace"))
        print("-------------------------------------")
        return False
    def send(self, line):
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()
        time.sleep(0.15)
    def cmd(self, line, needle, timeout=15, name=None):
        self.send(line)
        check(name or f"{line!r} -> {needle!r}", self.expect(needle, timeout))
    def screendump(self, ppm):
        s = socket.socket(socket.AF_UNIX)
        s.connect(MON)
        s.recv(4096)
        s.sendall(f"screendump {ppm}\n".encode())
        time.sleep(1.0)
        s.close()
    def mon(self, cmd):
        s = socket.socket(socket.AF_UNIX)
        s.connect(MON)
        s.recv(4096)
        s.sendall((cmd + "\n").encode())
        time.sleep(0.12)
        s.close()
    def capture(self, line, wait=0.5, timeout=None):
        start = len(self.buf)
        self.send(line)
        if timeout is None:
            time.sleep(wait)
            self._pump(1)
        else:
            end = time.time() + timeout
            while time.time() < end:
                self._pump(0.5)
                seg = self.buf[start:]
                echo = seg.find(line.encode())
                if echo >= 0 and b"noema> " in seg[echo + len(line):]:
                    break
        return self.buf[start:].decode(errors="replace")
    def desktop_status(self):
        return self.capture("desktop status", 0.4)
    def mouse_to(self, x, y):
        # Feedback loop with settle time: under host load the guest
        # compositor runs at a few fps and status replies lag the
        # real cursor, so small steps + waiting prevent overshoot.
        for _ in range(40):
            out = self.desktop_status()
            m = re.search(r"mouse (\d+),(\d+)", out)
            if not m:
                break
            cx, cy = int(m.group(1)), int(m.group(2))
            dx, dy = x - cx, y - cy
            if abs(dx) <= 3 and abs(dy) <= 3:
                return (cx, cy)
            dx = max(-60, min(60, dx))
            dy = max(-60, min(60, dy))
            self.mon(f"mouse_move {dx} {dy}")
            time.sleep(0.3)
        return None
    def click(self, x, y):
        self.mouse_to(x, y)
        self.mon("mouse_button 1")
        self.mon("mouse_button 0")
        time.sleep(0.3)
    def stop(self):
        try:
            self.send("halt")
            time.sleep(0.5)
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()

def host_http_server(stop):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 18082))
    s.listen(5)
    s.settimeout(1)
    while not stop[0]:
        try:
            c, _ = s.accept()
        except socket.timeout:
            continue
        try:
            c.settimeout(15)
            c.recv(4096)
            body = b"hello-noema-http"
            c.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: " +
                      str(len(body)).encode() + b"\r\n\r\n" + body)
        except OSError:
            pass
        finally:
            c.close()
    s.close()

def host_tls_server(stop):
    """TLS 1.3 peer with a self-signed test cert (SAN IP:10.0.2.2).
    The guest must reject it as untrusted, then accept after pinning."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    cert = os.path.join(ROOT, "tools", "test_tls_cert.pem")
    key = os.path.join(ROOT, "tools", "test_tls_key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        # Ephemeral throwaway test cert; never commit a private key.
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048",
             "-keyout", key, "-out", cert, "-days", "3650", "-nodes",
             "-subj", "/CN=10.0.2.2",
             "-addext", "subjectAltName=IP:10.0.2.2,DNS:localhost"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ctx.load_cert_chain(cert, key)
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 18443))
    s.listen(5)
    s.settimeout(1)
    while not stop[0]:
        try:
            c, _ = s.accept()
        except socket.timeout:
            continue
        try:
            c.settimeout(15)
            tls = ctx.wrap_socket(c, server_side=True)
            req = tls.recv(4096).decode("latin1")
            path = req.split(" ")[1] if " " in req else "/"
            if path == "/":
                tls.sendall(b"HTTP/1.1 302 Found\r\nLocation: /page\r\n"
                            b"Content-Length: 0\r\nConnection: close\r\n\r\n")
            else:
                body = (b"<html><head><title>Noema Web</title></head><body>"
                        b"<h1>hello-https-noema</h1><p>" +
                        b"This page arrived over TLS 1.3, through a "
                        b"redirect and chunked encoding, and was "
                        b"rendered by the native Noema Browser. " * 24 +
                        b"</p><a href=\"/page\">again</a></body></html>")
                chunks = b""
                for i in range(0, len(body), 251):
                    part = body[i:i + 251]
                    chunks += b"%x\r\n" % len(part) + part + b"\r\n"
                chunks += b"0\r\n\r\n"
                tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                            b"Transfer-Encoding: chunked\r\n"
                            b"Connection: close\r\n\r\n" + chunks)
            tls.close()
        except (OSError, ssl.SSLError):
            pass
    s.close()

def _csum(b):
    if len(b) % 2:
        b += b"\0"
    s = sum(struct.unpack(">%dH" % (len(b) // 2), b))
    while s >> 16:
        s = (s & 0xffff) + (s >> 16)
    return (~s) & 0xffff

class EthernetPeer:
    """DHCP/ARP/ICMP/UDP/DNS peer on QEMU socket netdev: verifies the
    guest stack on the wire without depending on host UDP egress."""
    MAC = bytes([0x52, 0x54, 0x00, 0x12, 0x34, 0x02])
    GW = (10, 0, 2, 2)
    DNS = (10, 0, 2, 3)
    GUEST = (10, 0, 2, 15)
    def __init__(self, port=19001):
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(1)
        self.conn = None
        self.stop = False
        self.guest_mac = None
    def _send(self, frame):
        self.conn.sendall(struct.pack(">I", len(frame)) + frame)
    def _eth(self, dst, etype, payload):
        self._send(dst + self.MAC + struct.pack(">H", etype) + payload)
    def _ip(self, src, dst, proto, payload):
        hdr = struct.pack(">BBHHHBBH4B4B", 0x45, 0, 20 + len(payload),
                          1, 0x4000, 64, proto, 0, *src, *dst)
        return hdr[:10] + struct.pack(">H", _csum(hdr)) + hdr[12:] + payload
    def _udp(self, src, dst, sp, dp, payload):
        seg = struct.pack(">HHHH", sp, dp, 8 + len(payload), 0) + payload
        pseudo = bytes(src) + bytes(dst) + bytes([0, 17]) + \
            struct.pack(">H", len(seg))
        seg = seg[:6] + struct.pack(">H", _csum(pseudo + seg) or 0xffff) + seg[8:]
        return self._ip(src, dst, 17, seg)
    def run(self):
        self.conn, _ = self.srv.accept()
        buf = b""
        while not self.stop:
            try:
                data = self.conn.recv(65536)
            except OSError:
                break
            if not data:
                break
            buf += data
            while len(buf) >= 4:
                ln = struct.unpack(">I", buf[:4])[0]
                if len(buf) < 4 + ln:
                    break
                frame, buf = buf[4:4 + ln], buf[4 + ln:]
                self.handle(frame)
    def handle(self, f):
        if len(f) < 14:
            return
        self.guest_mac = f[6:12]
        etype = struct.unpack(">H", f[12:14])[0]
        if etype == 0x0806:
            arp = f[14:42]
            if len(arp) < 28:
                return
            op = struct.unpack(">H", arp[6:8])[0]
            sender_ip, target_ip = tuple(arp[14:18]), tuple(arp[24:28])
            if op == 1 and target_ip in (self.GW, self.DNS):
                reply = struct.pack(">HHBBH", 1, 0x0800, 6, 4, 2) + \
                    self.MAC + bytes(target_ip) + self.guest_mac + \
                    bytes(sender_ip)
                self._eth(self.guest_mac, 0x0806, reply)
            return
        if etype != 0x0800:
            return
        ip = f[14:]
        ihl = (ip[0] & 15) * 4
        proto = ip[9]
        src, dst = tuple(ip[12:16]), tuple(ip[16:20])
        payload = ip[ihl:struct.unpack(">H", ip[2:4])[0]]
        if proto == 1 and payload and payload[0] == 8:
            reply = bytes([0, 0]) + b"\0\0" + payload[4:]
            reply = reply[:2] + struct.pack(">H", _csum(reply)) + reply[4:]
            self._eth(self.guest_mac, 0x0800, self._ip(dst, src, 1, reply))
        elif proto == 17 and len(payload) >= 8:
            sp, dp = struct.unpack(">HH", payload[:4])
            data = payload[8:struct.unpack(">H", payload[4:6])[0]]
            if dp == 67:
                self.dhcp(data)
            elif dp == 18081:
                self._eth(self.guest_mac, 0x0800,
                          self._udp(dst, src, dp, sp, b"udp-echo:" + data))
            elif dp == 53:
                i = 12
                while data[i]:
                    i += data[i] + 1
                question = data[12:i + 5]
                resp = data[:2] + b"\x81\x80\x00\x01\x00\x01" + \
                    b"\x00\x00\x00\x00" + question
                resp += b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x3c" + \
                    b"\x00\x04\x5d\xb8\xd8\x22"
                self._eth(self.guest_mac, 0x0800,
                          self._udp(dst, src, dp, sp, resp))
    def dhcp(self, data):
        if len(data) < 240:
            return
        msg, o = 1, 240
        while o < len(data):
            code = data[o]
            o += 1
            if code == 255:
                break
            if code == 0:
                continue
            ln = data[o]
            v = data[o + 1:o + 1 + ln]
            o += 1 + ln
            if code == 53:
                msg = v[0]
        pkt = bytearray(300)
        pkt[0], pkt[1], pkt[2] = 2, 1, 6
        pkt[4:8] = data[4:8]
        pkt[16:20] = bytes(self.GUEST)
        pkt[20:24] = bytes(self.GW)
        pkt[28:34] = self.guest_mac
        pkt[236:240] = b"\x63\x82\x53\x63"
        opts = bytes([53, 1, 2 if msg == 1 else 5])
        opts += bytes([54, 4]) + bytes(self.GW)
        opts += bytes([51, 4]) + struct.pack(">I", 86400)
        opts += bytes([1, 4, 255, 255, 255, 0])
        opts += bytes([3, 4]) + bytes(self.GW)
        opts += bytes([6, 4]) + bytes(self.DNS)
        opts += bytes([255])
        pkt[240:240 + len(opts)] = opts
        self._eth(b"\xff" * 6, 0x0800,
                  self._udp(self.GW, (255, 255, 255, 255), 67, 68,
                            bytes(pkt)))


def main():
    if not QEMU:
        print("qemu not found; install qemu-system-x86 to run tests")
        return 2
    if not os.path.exists(IMG_SRC):
        print("noema.img missing; run make first")
        return 2
    shutil.copyfile(IMG_SRC, IMG)

    print("== boot 1 ==")
    http_stop = [False]
    threading.Thread(target=host_http_server, args=(http_stop,),
                     daemon=True).start()
    threading.Thread(target=host_tls_server, args=(http_stop,),
                     daemon=True).start()
    vm = VM()
    check("boots to ready prompt", vm.expect("Noema is ready", 20))
    check("boot diagnostics passed",
          b"all checks passed" in vm.buf)
    check("graphical framebuffer up", b"VESA" in vm.buf)
    vm.cmd("help", "Intentions:")
    vm.cmd("ls", "welcome")
    vm.cmd("do find files about security", "security-model",
           name="intent: semantic search")
    vm.cmd("do summarize architecture", "summary of 'architecture'",
           name="intent: summarize")
    vm.cmd("do how healthy is the system", "score",
           name="intent: health report")
    vm.cmd("do create a note called shopping saying buy oat milk",
           "held for you", name="AI write held (no WRITE capability)")
    vm.cmd("approve", "note 'shopping' saved", name="user approval executes held action")
    vm.cmd("cat shopping", "buy oat milk")
    # approval expiry: ttl command governs held actions (tranche 2+3)
    vm.cmd("approval ttl 1", "approval ttl set to 1 s",
           name="approval ttl command")
    vm.cmd("do create a note called ttltest saying too late",
           "held for you", name="held action armed with 1s ttl")
    time.sleep(1.6)
    vm.cmd("approve", "approval expired/requester gone",
           name="expired approval dropped, nothing executed")
    vm.cmd("approval ttl 120", "approval ttl set to 120 s",
           name="approval ttl restored")
    vm.cmd("caps", "ai-agent", name="capability table")
    vm.cmd("sandbox", "DENIED by capability gate",
           name="sandbox app cell write denied", timeout=20)
    check("sandbox direct kernel-memory read page-faults (MMU isolation)",
          vm.expect("page fault at 0x100000", 20))
    check("isolation fault kills only the cell",
          vm.expect("cell killed, kernel and other cells unaffected", 5))
    vm.cmd("echo still-alive", "still-alive",
           name="shell survives user-cell fault")
    vm.cmd("audit", "DENIED", name="audit journal records denials")
    vm.cmd("spawn 3", "spawned worker cell", name="spawn worker cell with quota")
    # race: the worker cell's banner may print before the shell's
    # "spawned" line (already behind the read position) or after it
    check("worker runs in ring 3",
          b"worker started in ring 3" in vm.buf
          or vm.expect("worker started in ring 3", 10))
    vm.cmd("ps", "ring3", name="cell table shows ring-3 worker")
    vm.cmd("net ping", "Network path works",
           name="e1000 ARP + ICMP ping to gateway", timeout=20)
    vm.cmd("do ping the network", "does not hold the NET capability",
           name="AI network use denied without NET", timeout=20)
    vm.cmd("grant ai net 30", "granted net to ai-agent")
    vm.cmd("do ping the network", "Network path works",
           name="AI network use allowed after grant", timeout=20)
    vm.cmd("revoke ai net", "revoked net")
    vm.cmd("do automate a health check every 2 seconds", "automation set",
           name="automation created by intent")
    time.sleep(2.5)
    vm.cmd("automations", "runs so far", name="automation is running")
    vm.cmd("do stop automations", "stopped 1")
    vm.cmd("diag", "all checks passed", name="full diagnostics from shell", timeout=20)
    # ---- WASM runtime ----
    vm.cmd("wasm", "23 registered", name="wasm runtime status")
    vm.cmd("wasm list", "sysinfo", name="wasm app registry list")
    vm.cmd("wasm info sysinfo", "capabilities requested: read",
           name="wasm manifest info")
    vm.cmd("wasm load hello", "valid:", name="wasm valid module loads")
    vm.cmd("wasm load invalid", "invalid module",
           name="wasm corrupt module rejected")
    vm.cmd("wasm load rogue", "unauthorized import noema.delete_everything",
           name="wasm unauthorized import rejected")
    vm.cmd("wasm run hello", "fib(15) = 610",
           name="wasm hello executes in ring-3 cell")
    vm.cmd("wasm run sysinfo", "fuel remaining=",
           name="wasm sysinfo exercises host ABI")
    vm.cmd("wasm run intruder", "denied, as designed",
           name="wasm capability denials")
    vm.cmd("wasm run memhog", "memory trap",
           name="wasm memory limit traps")
    vm.cmd("wasm run spinner 100000", "fuel trap",
           name="wasm fuel exhaustion traps")
    vm.cmd("wasm start spinner 50000000", "started 'spinner' as cell",
           name="wasm background app starts")
    m = re.findall(rb"started 'spinner' as cell (\d+)", vm.buf)
    spin_pid = int(m[-1]) if m else -1
    vm.cmd("wasm run hello", "fib(15) = 610",
           name="second wasm app runs concurrently")
    vm.cmd(f"wasm stop {spin_pid}", "stopped wasm-spinner",
           name="wasm app terminated by pid")
    vm.cmd("wasm diag", "wasm diagnostics: all checks passed",
           name="wasm runtime diagnostics", timeout=30)
    vm.cmd("echo after-wasm", "after-wasm",
           name="shell alive after wasm traps and crashes")
    # ---- WASM 0.4: tables, memory, input, IPC ----
    vm.cmd("wasm run dispatch", "total=54",
           name="call_indirect through function table")
    vm.cmd("wasm run badcall", "signature mismatch",
           name="indirect call signature mismatch traps")
    vm.cmd("wasm run tableoob", "table index out of bounds",
           name="table index out of bounds traps")
    vm.cmd("wasm run bigmem", "grow past cap returned -1",
           name="multi-page memory grow to 256 KiB")
    vm.cmd("wasm memory", "runtime cap: 256 KiB", name="wasm memory accounting")
    vm.cmd("wasm tables dispatch", "table 4 entries", name="wasm tables info")
    vm.cmd("wasm ipc", "IPC right: withheld", name="wasm ipc status")
    vm.cmd("wasm run greeter", "input denied",
           name="unauthorized keyboard input denied")
    vm.cmd("wasm run ipc-client", "ipc denied",
           name="unauthorized IPC denied")
    vm.cmd("grant app input 60", "granted input", name="grant INPUT capability")
    vm.cmd("grant app ipc 120", "granted ipc", name="grant IPC capability")
    vm.send("wasm run greeter")
    check("greeter prompts for input", vm.expect("what is your name?", 10))
    vm.send("Sush")
    check("greeter reads keyboard input", vm.expect("hello, Sush", 10))
    vm.expect("noema> ", 10)
    vm.send("wasm run calculator")
    vm.expect("calc> ", 10)
    vm.send("6*7")
    check("calculator evaluates via function table", vm.expect("= 42", 10))
    vm.expect("calc> ", 10)
    vm.send("quit")
    vm.expect("bye", 10)
    vm.expect("noema> ", 10)
    vm.send("wasm run input-demo")
    vm.expect("input> ", 10)
    vm.send("hello noema")
    check("input-demo echoes uppercased", vm.expect("echo(11): HELLO NOEMA", 10))
    vm.expect("input> ", 10)
    vm.send("quit")
    vm.expect("bye", 10)
    vm.expect("noema> ", 10)
    vm.cmd("wasm start ipc-server", "waiting for messages",
           name="ipc server starts", timeout=15)
    vm.cmd("wasm run ipc-client", "pong: ping from client",
           name="two wasm apps communicate over IPC", timeout=15)
    vm.cmd("wasm run ipcbad", "queue accepted 8",
           name="ipc oversized/dead-endpoint/queue-full", timeout=15)
    vm.cmd("wasm run sysmonitor", "roadmap object readable: yes",
           name="system monitor app", timeout=15)
    # ---- local AI service ----
    vm.cmd("ai status", "noema-mind", name="ai service status with BPE model")
    vm.cmd("ai models", "noema-mind", name="ai model discovery (disk store)")
    # ---- v1.4 Open Mind + v1.6 Many Minds catalogue (core image) ----
    vm.cmd("ai models", "smollm2-135m-q8",
           name="open-model catalogue listed")
    vm.cmd("ai route chat", "core fallback",
           name="router falls back to core without packs")
    vm.cmd("ai route transcribe", "unavailable",
           name="router reports missing ASR runtime honestly")
    vm.cmd("ai info all-minilm-l6-v2", "apache-2.0",
           name="catalogue info shows licence/provenance")
    vm.cmd("ai models", "qwen3-0.6b-q4",
           name="v1.6 Many Minds catalogue listed (Qwen3/Coder/bge)")
    vm.cmd("ai info bge-small-en-v1.5", "licence      mit",
           name="bge catalogue info shows MIT licence")
    vm.cmd("ai pull smollm2-135m-q8", "Nothing downloaded",
           name="ai pull requires explicit confirm (approval gate)")
    vm.cmd("ai search security permissions", "[object:security-model]",
           name="ai search keyword fallback without embed pack")
    vm.cmd("ai quota me 1", "ai quota:",
           name="per-cell AI token quota set")
    vm.cmd("ai ask hello there", "token quota exceeded",
           name="AI request over quota refused", timeout=20)
    vm.cmd("ai quota me off", "unlimited",
           name="AI quota cleared")
    vm.cmd("ai load corrupt", "failed to load",
           name="corrupt model rejected, service kept", timeout=20)
    vm.cmd('ai ask "Noema is"', "tokens in",
           name="local LLM generation streams", timeout=40)
    vm.cmd("ai context", "service context:", name="ai context inspection")
    vm.cmd("ai memory", "KV cache", name="ai memory accounting")
    vm.cmd("wasm run ai-hello", "ai denied",
           name="unauthorized wasm AI request denied", timeout=20)
    vm.cmd("grant app ai 60", "granted ai", name="grant AI capability")
    vm.cmd("wasm run ai-hello", "generation complete",
           name="wasm app streams AI response", timeout=40)
    vm.cmd("ai diag", "ai diagnostics: all checks passed",
           name="ai diagnostics incl crash recovery", timeout=90)
    vm.cmd("ai unload", "service stopped", name="ai unload model")
    vm.cmd("ai load noema-tiny", "loaded in service cell",
           name="ai reload char model (v1 format still loads)", timeout=20)
    vm.cmd("ai load noema-mind", "loaded in service cell",
           name="ai load BPE model from disk store", timeout=30)
    vm.cmd("ai status", "bpe", name="BPE tokenizer active in service")
    vm.cmd('ai ask "User: What is a cell? Noema:"', "tokens in",
           name="BPE model generates streamed answer", timeout=60)
    vm.cmd("write launch-notes the launch is scheduled for friday morning",
           "saved 'launch-notes'", name="plant retrieval source object")
    out = vm.capture("ai ask when is the launch scheduled", timeout=90)
    check("grounded ai ask cites retrieved object",
          "[object:launch-notes]" in out)
    out = vm.capture("ai ask what is the capital of the moon", timeout=90)
    check("unanswerable ai ask admits no source", "sources: none" in out)
    vm.cmd("ai remember the launch code is orbit-7", "remembered as ai-memory-",
           name="explicit AI memory remember")
    vm.cmd("ai memories", "orbit-7", name="AI memories listed")
    out = vm.capture("ai memories")
    m = re.search(r"(ai-memory-\d+):", out)
    if m:
        vm.cmd(f"ai forget {m.group(1)}", "forgot",
               name="explicit AI memory forget")
    vm.cmd("ai plan find my security notes", "ai plan (model):",
           name="model plan proposal validated or safely rejected",
           timeout=90)
    vm.cmd("ai plan cancel", "held step",
           name="held plan steps cancellable")
    vm.cmd("echo plan-survives", "plan-survives",
           name="shell survives plan handling")
    vm.cmd("do what is the meaning of life", "local model suggestion",
           name="hybrid broker falls back to local model", timeout=40)
    # ---- graphical desktop ----
    vm.cmd("desktop status", "PS/2 present",
           name="desktop boots with framebuffer + PS/2 mouse")
    out = vm.desktop_status()
    check("clean desktop at boot (no auto-opened windows)",
          "windows 0" in out and "launcher closed" in out)
    # Floating bottom dock at 1024x768 (tokens v2): dock x=271,y=700,
    # w=481; launcher button centre (299,728), calculator (586,728).
    vm.click(299, 728)
    out = vm.desktop_status()
    check("dock launcher button opens launcher", "launcher open" in out)
    vm.click(299, 728)   # outside the panel: closes it
    out = vm.desktop_status()
    check("click outside launcher closes it", "launcher closed" in out)
    vm.cmd("desktop diag", "desktop diagnostics: all checks passed",
           name="desktop diagnostics (WM, WASM ABI, cleanup)", timeout=30)
    vm.cmd("desktop ui-tree ai", "ui-tree ai",
           name="semantic ui tree ai snapshot")
    vm.cmd("desktop ui-tree files", "ui-tree files",
           name="semantic ui tree files snapshot")
    vm.cmd("desktop ui-invoke files e3", "ui-invoke:",
           name="semantic ui invoke files row")
    vm.click(586, 728)   # dock calculator icon
    out = vm.desktop_status()
    m = re.search(r"window (\d+) Calculator .*x=(\d+) y=(\d+) w=(\d+) h=(\d+)", out)
    check("mouse click on dock launches calculator", m is not None)
    if m:
        calc_id, cx, cy, cw, ch = map(int, m.groups())
        vm.mouse_to(cx + 120, cy + 15)
        vm.mon("mouse_button 1")
        time.sleep(0.4)
        vm.mon("mouse_move 30 20")
        time.sleep(0.4)
        vm.mon("mouse_move 30 20")
        time.sleep(0.6)
        vm.mon("mouse_button 0")
        time.sleep(0.4)
        out = vm.desktop_status()
        m2 = re.search(r"window \d+ Calculator .*x=(\d+) y=(\d+) w=(\d+) h=(\d+)", out)
        check("mouse drag moves window +60,+40",
              m2 is not None and int(m2.group(1)) == cx + 60
              and int(m2.group(2)) == cy + 40)
        if m2:
            cx, cy, cw, ch = map(int, m2.groups())
            vm.mouse_to(cx + cw - 9, cy + ch - 9)
            vm.mon("mouse_button 1")
            time.sleep(0.4)
            vm.mon("mouse_move 20 15")
            time.sleep(0.4)
            vm.mon("mouse_move 20 15")
            time.sleep(0.6)
            vm.mon("mouse_button 0")
            time.sleep(0.4)
            out = vm.desktop_status()
            m3 = re.search(r"window \d+ Calculator .*x=(\d+) y=(\d+) w=(\d+) h=(\d+)", out)
            check("mouse drag resizes window",
                  m3 is not None and int(m3.group(3)) > cw
                  and int(m3.group(4)) > ch)
            cx, cy, cw, ch = map(int, m3.groups()) if m3 else (cx, cy, cw, ch)
        vm.click(cx + 100, cy + 60)
        for key in ["backspace", "backspace", "backspace",
                    "9", "minus", "4", "ret"]:
            vm.mon(f"sendkey {key}")
            time.sleep(0.15)
        out = ""
        for _ in range(10):      # poll: compositor may lag under load
            out = vm.desktop_status()
            if "expr='9-4' result='= 5'" in out:
                break
            time.sleep(0.5)
        check("keyboard input reaches focused app (9-4=5)",
              "expr='9-4' result='= 5'" in out)
        vm.cmd(f"desktop minimize {calc_id}", "minimize",
               name="window minimize command")
        out = vm.desktop_status()
        check("minimized state in status", "Calculator" in out
              and "minimized" in out)
        vm.cmd(f"desktop focus {calc_id}", "focus",
               name="window focus restores minimized")
        vm.cmd(f"desktop maximize {calc_id}", "maximize",
               name="window maximize command")
        out = vm.desktop_status()
        check("maximized state in status", "maximized" in out)
        vm.cmd(f"desktop maximize {calc_id}", "maximize",
               name="window restore command")
    for app, title in [("terminal", "Terminal"), ("ai", "AI Assistant"),
                       ("files", "Files"), ("editor", "Text Editor"),
                       ("settings", "Settings"), ("monitor", "System Monitor")]:
        vm.cmd(f"desktop open {app}", f"{title} window",
               name=f"native app launches: {app}")
    out = vm.desktop_status()
    check("multiple native windows coexist",
          all(t in out for t in ["Terminal", "AI Assistant", "Calculator",
                                 "Files", "Text Editor", "Settings",
                                 "System Monitor"]))
    m = re.search(r"window (\d+) Text Editor", out)
    if m:
        vm.cmd(f"desktop close {m.group(1)}", "close",
               name="window close command")
        out = vm.desktop_status()
        check("closed window removed", "Text Editor" not in out)
    # ---- v1.2 Aurora themes ----
    vm.cmd("desktop theme aurora", "theme: aurora (Aurora) applied",
           name="theme set aurora")
    vm.cmd("desktop theme list", "daylight",
           name="theme list shows all themes incl. light")
    vm.cmd("desktop theme next", "theme: daylight (Daylight) applied",
           name="theme next cycles to daylight")
    out = vm.desktop_status()
    check("status reports active theme daylight",
          "theme daylight" in out)
    vm.cmd("desktop theme graphite", "theme: graphite (Graphite) applied",
           name="theme set graphite")
    vm.cmd("desktop theme bogus", "unknown theme 'bogus'",
           name="unknown theme rejected")
    # Settings Appearance: click the Daylight preview card (card 1).
    # Card geometry mirrors kernel/gui.c: content offset (20,56),
    # sidebar main x=192, card w=(cw-192-16)/3, y=64, h=112.
    out = vm.desktop_status()
    m = re.search(r"window (\d+) Settings .*x=(\d+) y=(\d+) w=(\d+) h=(\d+)", out)
    check("settings window present for appearance click", m is not None)
    if m:
        sid, sx, sy, sw, sh = map(int, m.groups())
        vm.cmd(f"desktop focus {sid}", "focus",
               name="focus settings for appearance")
        cw = sw - 40
        card_w = (cw - 192 - 24) // 4
        click_x = sx + 20 + 192 + (card_w + 8) + card_w // 2
        click_y = sy + 56 + 64 + 40
        vm.click(click_x, click_y)
        out = vm.desktop_status()
        check("settings appearance card applies daylight",
              "theme daylight" in out)
    vm.cmd("desktop theme aurora", "theme: aurora (Aurora) applied",
           name="theme restored to aurora")
    vm.cmd("desktop ask open calculator", "AI assistant handling",
           name="AI assistant natural-language launch")
    vm.cmd("desktop ask hello noema", "AI assistant handling",
           name="AI assistant asks local model")
    # Poll to a deadline, not a fixed count: on slow CI hosts the
    # local model plus a full desktop redraw takes far longer than
    # locally. The assertion is unchanged (busy must clear).
    ai_done = False
    deadline = time.time() + 120
    while time.time() < deadline:
        out = vm.desktop_status()
        if "ai_busy=0" in out:
            ai_done = True
            break
        time.sleep(0.5)
    check("AI assistant response streamed from local service", ai_done)
    vm.cmd("wasm run gui-hello", "gui denied",
           name="unauthorized WASM GUI window denied", timeout=20)
    vm.cmd("grant app gui 180", "granted gui", name="grant GUI capability")
    vm.send("wasm start gui-hello")
    check("WASM app creates desktop window",
          vm.expect("window created", 20))
    out = vm.desktop_status()
    m = re.search(r"window \d+ gui-hello \(WASM\).*x=(\d+) y=(\d+)"
                  r" w=(\d+) h=(\d+).*owner=(\d+)", out)
    check("WASM window tracked by window manager", m is not None)
    if m:
        gx, gy, gw, gh, gpid = map(int, m.groups())
        vm.click(gx + 80, gy + 80)
        check("WASM window receives real mouse click",
              vm.expect("[gui-hello] click at", 30))
        vm.cmd(f"wasm stop {gpid}", "stopped wasm-gui-hello",
               name="WASM GUI app terminated", timeout=15)
        # Cleanup runs in the GUI task; poll until a real status
        # reply shows the window gone (an empty/stale reply must
        # not satisfy this), with a CI-slow deadline.
        cleaned = False
        deadline = time.time() + 30
        while time.time() < deadline:
            out = vm.desktop_status()
            if "windows" in out and "gui-hello (WASM)" not in out:
                cleaned = True
                break
            time.sleep(0.5)
        check("window cleaned up after app death", cleaned)
    vm.cmd("echo desktop-survives", "desktop-survives",
           name="desktop/kernel survive WASM app termination")
    # ---- networking subsystem ----
    time.sleep(1)
    vm.cmd("net status", "virtio0",
           name="virtio-net device detected")
    vm.cmd("net status", "dhcp         bound",
           name="DHCP lease acquired via net service")
    vm.cmd("net interfaces", "virtio-net",
           name="network interfaces listed with MAC")
    vm.cmd("net ip", "gateway 10.0.2.2",
           name="IPv4/gateway/DNS configuration")
    vm.cmd("net dhcp", "dhcp: bound", name="DHCP renewal", timeout=30)
    vm.cmd("net ping 10.0.2.2", "reply in",
           name="ARP + ICMP ping host", timeout=20)
    vm.cmd("net tcp 10.0.2.2 18082", "tcp: connected",
           name="TCP connection to host server", timeout=30)
    vm.cmd("net http 10.0.2.2 18082 /", "hello-noema-http",
           name="HTTP GET response received", timeout=30)
    vm.cmd("net sockets", "sockets:", name="socket table utility")
    vm.cmd("net routes", "default via", name="routing table utility")
    vm.cmd("net arp", "at 52:", name="ARP cache utility")
    vm.cmd("desktop open network", "Network window",
           name="native Network app launches")
    out = vm.desktop_status()
    check("Network window tracked by window manager",
          "type=network" in out)
    vm.cmd("wasm run browser-demo", "network denied",
           name="unauthorized WASM network access denied", timeout=30)
    vm.cmd("grant app network 240", "granted net",
           name="grant network capability (alias)")
    vm.cmd("wasm run browser-demo", "HTTP complete",
           name="WASM browser-demo DNS+HTTP fetch", timeout=60)
    vm.send("wasm start tcp-server")
    check("WASM TCP server listening", vm.expect("listening on 8080", 20))
    time.sleep(0.5)
    echo_ok = False
    try:
        c = socket.create_connection(("127.0.0.1", 18080), timeout=5)
        c.sendall(b"ping-from-host")
        data = b""
        c.settimeout(10)
        while b"ping-from-host" not in data:
            chunk = c.recv(4096)
            if not chunk:
                break
            data += chunk
        echo_ok = b"echo from Noema tcp-server: ping-from-host" in data
        c.close()
    except OSError:
        echo_ok = False
    check("host connects through hostfwd to WASM TCP server", echo_ok)
    check("WASM TCP server completed", vm.expect("tcp-server] done", 20))
    vm.cmd("net restart", "service restarted",
           name="network service restart")
    time.sleep(2)
    vm.cmd("net status", "dhcp         bound",
           name="DHCP re-acquired after service restart", timeout=20)
    vm.cmd("net ping 10.0.2.2", "reply in",
           name="network works after service restart", timeout=20)
    # ---- TLS 1.3 + browser ----
    vm.cmd("net tlsdiag", "tls diagnostics: all checks passed",
           name="TLS crypto known-answer tests", timeout=30)
    vm.send("net https 10.0.2.2 18443 /")
    check("untrusted certificate rejected with fingerprint",
          vm.expect("trust it explicitly", 30))
    m = re.findall(rb"leaf fingerprint ([0-9a-f]{64})", vm.buf)
    tls_fp = m[-1].decode() if m else ""
    check("certificate fingerprint reported", len(tls_fp) == 64)
    vm.cmd(f"net tls-trust 10.0.2.2 {tls_fp}", "pinned certificate",
           name="explicit certificate pinning")
    vm.cmd("net https 10.0.2.2 18443 /", "hello-https-noema",
           name="HTTPS fetch over TLS 1.3 (redirect + chunked + large body)",
           timeout=60)
    vm.cmd("desktop browse https://10.0.2.2:18443/", "browser HTTP 200",
           name="graphical Browser renders HTTPS page", timeout=60)
    out = vm.desktop_status()
    check("Browser window tracked by window manager",
          "Browser" in out and "type=browser" in out)
    vm.cmd("revoke app net", "revoked net", name="revoke NET capability")
    vm.cmd("wasm run https-demo", "network denied",
           name="unauthorized WASM HTTPS denied", timeout=30)
    vm.cmd("grant app network 120", "granted net",
           name="grant NET for HTTPS app")
    vm.cmd("wasm run https-demo", "HTTPS complete",
           name="WASM HTTPS fetch over TLS 1.3", timeout=60)
    vm.cmd("update status", "version 1.00",
           name="signed-update status (Ed25519 key present)")
    vm.cmd("hw diag", "hw diagnostics: all checks passed",
           name="hardware diagnostics (ACPI + HID parser)")
    vm.cmd("install", "no target disk",
           name="installer refuses without target disk")
    vm.cmd("write persist-test survived the reboot", "saved 'persist-test'")
    vm.cmd("sync", "synced to disk", name="object store sync")

    vm.send("desktop demo")
    vm.expect("demo layout ready", 15)
    vm.send("desktop browse https://10.0.2.2:18443/")
    vm.expect("browser HTTP 200", 30)
    vm.send("ai status")
    vm.expect("app access", 15)
    time.sleep(0.8)
    try:
        vm.screendump("/tmp/noema.ppm")
        from PIL import Image
        Image.open("/tmp/noema.ppm").save(os.path.join(ROOT, "screenshot.png"))
        check("screenshot captured", os.path.exists(os.path.join(ROOT, "screenshot.png")))
    except Exception as e:
        check(f"screenshot captured ({e})", False)
    vm.stop()

    print("== boot 2 (persistence) ==")
    vm = VM()
    check("reboots to ready prompt", vm.expect("Noema is ready", 20))
    check("object store loaded from disk", b"loaded from disk" in vm.buf)
    vm.cmd("cat persist-test", "survived the reboot",
           name="user object persisted across reboot")
    vm.cmd("cat shopping", "buy oat milk",
           name="AI-approved note persisted across reboot")
    vm.stop()
    http_stop[0] = True

    print("== boot 3 (ethernet peer: DHCP/DNS/UDP on the wire) ==")
    peer = EthernetPeer()
    threading.Thread(target=peer.run, daemon=True).start()
    vm = VM(peer=True)
    check("peer boot reaches ready prompt",
          vm.expect("Noema is ready", 25))
    time.sleep(1.5)
    vm.cmd("net status", "dhcp         bound",
           name="DHCP lease from ethernet peer", timeout=20)
    vm.cmd("net dns example.com", "93.184.216.34",
           name="DNS resolution over UDP wire", timeout=20)
    vm.cmd("net udp 10.0.2.2 18081 hello-udp", "udp-echo:hello-udp",
           name="UDP datagram echo over wire", timeout=20)
    vm.cmd("net ping 10.0.2.2", "reply in",
           name="ICMP echo via ethernet peer", timeout=20)
    vm.cmd("net diag", "network diagnostics: all checks passed",
           name="network diagnostics (virtio/DHCP/DNS/UDP/TCP)",
           timeout=60)
    vm.stop()
    peer.stop = True

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S): {failures}")
        return 1
    print("ALL TESTS PASSED")
    return 0

if __name__ == "__main__":
    sys.exit(main())
