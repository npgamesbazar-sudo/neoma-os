#!/usr/bin/env python3
"""Robot cell end-to-end test: boot Noema in QEMU, drive `robot ...`
over the COM1 serial console.

Phase 1 (virtual body, default): sense ungated, motion held for
approval (negative control: status shows motors stopped before
approve), obstacle refusal, ESTOP latch, unknown-command refusal,
approval expiry dropping a held drive, diag safety check, caps/audit.

Phase 2 (serial body): QEMU's second serial port (COM2) is a unix
socket; this script plays the Uno firmware on the other end. That
exercises the real kernel->cell->COM2 serial path end to end, but it
is a QEMU socket loopback, NOT a physical Uno - labelled as such.

Usage: python3 tools/test_robot.py [image]   (default: noema.img)
"""
import os, select, shutil, socket, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "noema.img")
TAG = f"noema-robot-{os.getpid()}"
IMG = f"/tmp/{TAG}.img"
COM2_SOCK = f"/tmp/{TAG}-com2.sock"
QEMU = shutil.which("qemu-system-x86_64") or shutil.which("qemu-system-i386")

failures = []
checks = 0
def check(name, ok):
    global checks
    checks += 1
    print(("  PASS " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)

class UnoSimulator(threading.Thread):
    """Minimal Robert firmware stand-in on the COM2 socket."""
    def __init__(self):
        super().__init__(daemon=True)
        self.received = []
        self.estop = False
        self.sock = None
    def run(self):
        # QEMU creates the listening socket; connect as the body.
        for _ in range(100):
            try:
                self.sock = socket.socket(socket.AF_UNIX)
                self.sock.connect(COM2_SOCK)
                break
            except OSError:
                time.sleep(0.1)
        if not self.sock:
            return
        buf = b""
        self.sock.settimeout(0.5)
        while True:
            try:
                chunk = self.sock.recv(4096)
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.handle(line.decode(errors="replace").strip())
    def handle(self, line):
        if not line:
            return
        self.received.append(line)
        verb = line.split()[0]
        if verb == "PING":
            reply = "PONG ROBERT 1.0"
        elif verb == "ESTOP":
            self.estop = True
            reply = "OK ESTOP latched"
        elif verb == "RESET":
            self.estop = False
            reply = "OK RESET estop cleared, motors stopped"
        elif verb == "DRIVE" and self.estop:
            reply = "ERR ESTOP latched, send RESET first"
        elif verb == "DRIVE":
            _, l, r, ms = line.split()
            reply = f"OK DRIVE left={l} right={r} ms={ms}"
        elif verb == "STATUS":
            reply = f"STATUS estop={int(self.estop)} left=0 right=0 servo=90 dist_cm=120"
        elif verb == "STOP":
            reply = "OK STOP"
        else:
            reply = f"ERR UNKNOWN {verb}"
        self.sock.sendall((reply + "\r\n").encode())

class VM:
    def __init__(self):
        shutil.copyfile(IMG_SRC, IMG)
        if os.path.exists(COM2_SOCK):
            os.unlink(COM2_SOCK)
        self.proc = subprocess.Popen(
            [QEMU, "-drive", f"file={IMG},format=raw,if=ide,index=0",
             "-boot", "c", "-m", "256",
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0",
             "-display", "none",
             "-serial", "stdio",
             "-chardev", f"socket,id=com2,path={COM2_SOCK},server=on,wait=off",
             "-serial", "chardev:com2",
             "-no-reboot"],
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
        print(self.buf[-3000:].decode(errors="replace"))
        print("---------------------")
        return False
    def cmd(self, line, needle, name=None, timeout=30):
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()
        time.sleep(0.15)
        check(name or f"{line!r} -> {needle!r}", self.expect(needle, timeout))
    def stop(self):
        try:
            self.proc.stdin.write(b"halt\n")
            self.proc.stdin.flush()
            time.sleep(0.5)
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        for path in (IMG, COM2_SOCK):
            try:
                os.unlink(path)
            except OSError:
                pass

def main():
    uno = UnoSimulator()
    vm = VM()
    uno.start()
    try:
        check("boot to shell", vm.expect("Noema is ready", 60))

        print("== virtual body (default) ==")
        vm.cmd("robot ping", "PONG ROBERT 1.0 (virtual body)",
               "ping answers, labelled virtual")
        vm.cmd("robot forward", "held for approval",
               "motion held without approval")
        vm.cmd("robot status", "left=0 right=0",
               "negative control: not moved before approve")
        vm.cmd("robot approve", "OK DRIVE left=140 right=140 ms=1200 (virtual body)",
               "approved drive executes as bounded lease")
        vm.cmd("robot stop", "OK STOP (virtual body)", "stop ungated")
        vm.cmd("robot simdist 10", "OK SIMDIST cm=10", "virtual obstacle set")
        vm.cmd("robot forward", "held for approval", "forward held again")
        vm.cmd("robot approve", "ERR OBSTACLE dist_cm=10",
               "obstacle refuses forward drive")
        vm.cmd("robot simdist 120", "OK SIMDIST cm=120", "obstacle cleared")
        vm.cmd("robot estop", "OK ESTOP latched", "estop ungated, latches")
        vm.cmd("robot forward", "held for approval", "forward held under estop")
        vm.cmd("robot approve", "ERR ESTOP", "estop refuses approved drive")
        vm.cmd("robot reset", "held for approval", "reset is gated")
        vm.cmd("robot approve", "OK RESET", "approved reset clears estop")
        vm.cmd("robot fly", "refused, nothing sent",
               "unknown command refused")
        vm.cmd("approval ttl 1", "approval ttl set to 1", "ttl shortened")
        vm.cmd("robot forward", "held for approval", "drive held, will expire")
        time.sleep(2.5)
        vm.cmd("robot approve", "approval expired, held motion dropped",
               "expired approval dropped, not executed stale")
        vm.cmd("robot status", "left=0 right=0",
               "negative control: expired drive never moved")
        vm.cmd("approval ttl 120", "approval ttl set to 120", "ttl restored")
        vm.cmd("caps", "robot-cell", "caps lists robot principal")
        vm.cmd("audit 30", "robot", "audit journal has robot entries")
        vm.cmd("diag", "robot cell safety (virtual body lease/estop/obstacle)",
               "diag includes robot safety check", timeout=60)
        check("diag all checks passed", vm.expect("all checks passed", 30))

        print("== serial body (QEMU COM2 socket loopback, not a physical Uno) ==")
        vm.cmd("robot serial", "held for approval",
               "switching to real body is gated")
        vm.cmd("robot approve", "PONG ROBERT 1.0 (serial COM2)",
               "serial ping reaches body over COM2")
        check("body received PING line", "PING" in uno.received)
        vm.cmd("robot forward", "held for approval", "serial drive held")
        vm.cmd("robot approve", "OK DRIVE left=140 right=140 ms=1200 (serial COM2)",
               "serial drive executed by body")
        check("body received bounded DRIVE line",
              "DRIVE 140 140 1200" in uno.received)
        vm.cmd("robot estop", "OK ESTOP latched (serial COM2)",
               "serial estop ungated")
        vm.cmd("robot virtual", "PONG ROBERT 1.0 (virtual body)",
               "back to virtual body")
    finally:
        log = os.environ.get("ROBOT_TEST_SERIAL_LOG")
        if log:
            with open(log, "wb") as fh:
                fh.write(vm.buf)
        vm.stop()
    print(f"robot tests: {checks - len(failures)}/{checks} passed")
    if failures:
        print("FAILURES:", failures)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
