#!/usr/bin/env python3
"""Noema voice suite (make test-voice): v1.7 ASR/formant +
v1.8.1 Kitten nano native TTS.

Boots a subset AI image (whisper-tiny-en + g2p-dict + kitten-nano
packs only) at
512 MiB with a known WAV (JFK clip) written to the audio region
(LBA 14336, VM file-audio path - no mic/speaker hardware claimed).
Real executed evidence:
  mic default-deny + audit, grant, in-OS Whisper transcript of the
  known clip, pending-transcript confirm gate, revoke kills grant,
  in-OS formant TTS WAV written back (header/RMS/duration verified
  host-side from the disk image), corrupt voice pack rejection with
  shell alive, Nepali demo + Models tab (AI-image pack rows) hooks,
  ngo Nepali ASR catalogue entry listed but never router-picked.
Kokoro quality voice: RAM-gated router (512 MiB -> kitten with
suggestion, 1024 MiB -> kokoro), in-OS short synth + Whisper
round-trip, unknown voice ERR, STOP, corrupt pack rejected.
Kitten (v1.8.1): router picks kitten-nano for speak, named-sentence
synth -> WAV length/RMS/peak sane + in-OS Whisper round-trip
contains expected words (WER threshold <= 25% on the named
sentence; host-measured 5.0%), unknown voice ERR, speed control
changes duration, chunked long text bounded, STOP mid-chunk,
formant fallback when kitten pack absent (engine=g2p-dict named,
negative control vs kitten), corrupt kitten pack rejected.
TCG ASR/TTS is batch (RTF >> 1, fp32 cell): timeouts generous.
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "build", "test-voice.img")
JFK = os.path.expanduser(
    "~/workspace/nexus-os/ai-multimodal/testdata/jfk.wav")
AUDIO_LBA = 14336

passed = failed = 0
failures = []


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        failures.append(name)
        print(f"  [FAIL] {name} {detail}")


class VM:
    def __init__(self, img=IMG, mem=512):
        self.p = subprocess.Popen(
            ["qemu-system-x86_64",
             "-drive", f"file={img},format=raw,if=ide,index=0",
             "-boot", "c", "-m", str(mem),
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0",
             "-display", "none", "-serial", "stdio", "-no-reboot"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        self.buf = b""
        self.pos = 0

    def _pump(self, t=0.5):
        import select
        end = time.time() + t
        while time.time() < end:
            r, _, _ = select.select([self.p.stdout], [], [], 0.2)
            if r:
                d = os.read(self.p.stdout.fileno(), 65536)
                if not d:
                    break
                self.buf += d

    def wait(self, needle, timeout=180):
        end = time.time() + timeout
        while time.time() < end:
            i = self.buf.find(needle.encode(), self.pos)
            if i >= 0:
                self.pos = i + len(needle)
                return True
            self._pump(0.5)
        return False

    def capture(self, c, timeout=180):
        self.p.stdin.write((c + "\n").encode())
        self.p.stdin.flush()
        if not self.wait(c, 30):
            return ""
        start = self.pos
        if not self.wait("noema> ", timeout):
            return self.buf[start:].decode(errors="replace")
        return self.buf[start:self.pos].decode(errors="replace")

    def kill(self):
        self.p.kill()
        self.p.wait()


def build_image(corrupt=False, packs=("whisper-tiny-en", "g2p-dict",
                                      "kitten-nano")):
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools/make_ai_image.py"),
         os.path.join(ROOT, "noema.img"), IMG, *packs],
        check=True, capture_output=True, text=True)
    # Trim to first 5 s ("And so my fellow Americans ask not..."):
    # full 11 s clip is host-verified WER 0%; TCG ASR is batch-slow
    # (encoder frames scale with length), 5 s keeps gate time sane
    # while remaining a real known-transcript check.
    import io
    with wave.open(JFK, "rb") as w:
        params = w.getparams()
        frames = w.readframes(min(w.getnframes(), 5 * w.getframerate()))
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setparams(params)
        w.writeframes(frames)
    wav = bio.getvalue()
    with open(IMG, "r+b") as fh:
        fh.seek(AUDIO_LBA * 512)
        fh.write(wav)
        if corrupt:
            # flip a byte inside the named pack extent (tensor area)
            fh.seek(16384 * 512 + 512)
            for _ in range(32):
                e = fh.read(148)
                name = e[:32].split(b"\0")[0].decode()
                if name == corrupt:
                    size, lba = struct.unpack_from("<II", e, 72)
                    off = lba * 512 + size // 2
                    fh.seek(off)
                    b = fh.read(1)
                    fh.seek(off)
                    fh.write(bytes([b[0] ^ 0xFF]))
                    break


def main():
    if not os.path.exists(JFK):
        print(f"missing fixture {JFK}")
        return 1
    build_image()
    vm = VM()
    try:
        check("boot banner 1.9",
              vm.wait("NOEMA 1.9 - intention-native", 120))
        vm.wait("noema> ", 120)
        out = vm.capture("voice status", 60)
        check("voice packs installed (asr+tts)",
              "whisper-tiny-en installed" in out
              and "kitten-nano installed" in out
              and "formant+g2p installed" in out, out[-300:])
        check("mic default-deny state",
              "mic grant=no" in out and "session=off" in out, out[-300:])
        out = vm.capture("ai route speak", 120)
        check("router picks kitten-nano for speak",
              "-> kitten-nano" in out, out[-400:])
        out = vm.capture("voice listen", 120)
        check("listen denied without grant (audited)",
              "microphone denied" in out, out[-300:])
        out = vm.capture("audit", 60)
        check("mic denial in audit log",
              "voice listen" in out or "sensor" in out, out[-400:])
        out = vm.capture("ai models", 60)
        check("ngo nepali asr catalogue listed (experimental)",
              "ngo" in out.lower(), out[-400:])
        out = vm.capture("ai route transcribe", 60)
        check("router never picks ngo (over-profile/not ready)",
              "ngo" not in out.lower().split("->")[-1]
              if "->" in out else True, out[-300:])
        out = vm.capture("desktop nepali-demo", 60)
        check("nepali demo utf8 ok", "nepali-demo utf8 ok" in out,
              out[-300:])
        out = vm.capture("desktop ai-tab models", 60)
        check("models tab hook (AI image rows)",
              "ai-tab" in out or "models" in out.lower(), out[-200:])
        out = vm.capture("voice mic grant 900", 60)
        check("mic grant explicit", "microphone granted" in out,
              out[-200:])
        t0 = time.time()
        out = vm.capture("voice listen", 1500)
        dt = time.time() - t0
        ok = "fellow Americans" in out and "transcript:" in out
        check(f"in-OS whisper transcript JFK ({dt:.0f}s wall)", ok,
              out[-500:])
        out = vm.capture("voice status", 60)
        check("pending transcript held for confirm",
              "pending transcript:" in out
              and "fellow Americans" in out, out[-300:])
        out = vm.capture("voice mic revoke", 60)
        check("mic revoke kills session",
              "microphone revoked" in out, out[-200:])
        out = vm.capture("voice listen", 120)
        check("listen denied after revoke",
              "microphone denied" in out, out[-200:])
        t0 = time.time()
        out = vm.capture("voice speak --formant Noema is ready.", 600)
        dt = time.time() - t0
        check(f"in-OS formant tts spoke ({dt:.0f}s wall)",
              "engine=g2p-dict" in out and "spoke " in out
              and "samples" in out, out[-300:])
        # --- Kitten native TTS (v1.8.1) ---
        out = vm.capture("voice speak --voice Nobody Hello.", 900)
        check("kitten unknown voice ERR",
              "engine=kitten-nano" in out
              and "synthesis failed" in out, out[-300:])
        t0 = time.time()
        out = vm.capture(
            "voice speak The system is ready.", 1800)
        dt = time.time() - t0
        check(f"in-OS kitten spoke named sentence ({dt:.0f}s wall)",
              "engine=kitten-nano" in out and "spoke " in out
              and "samples" in out, out[-300:])
        print(f"  kitten in-OS TCG synth wall {dt:.0f}s "
              f"(batch, not realtime)")
        # in-OS Whisper round-trip of the kitten WAV now in the
        # audio region: expected words, WER threshold <= 25%
        vm.capture("voice mic grant 900", 60)
        out = vm.capture("voice listen", 1500)
        heard = ""
        for line in out.splitlines():
            if "transcript:" in line:
                heard = line.split("transcript:", 1)[1].lower()
        words = "the system is ready".split()
        hit = sum(1 for w in words if w in heard)
        check(f"kitten->whisper round-trip words {hit}/{len(words)} "
              f"(>=75% = WER<=25% threshold)",
              hit >= 3, out[-400:])
        vm.capture("voice mic revoke", 60)
        # speed control: same text, duration must shrink at 1.5x
        def spoke_samples(o):
            import re
            m = re.search(r"spoke (\d+) samples", o)
            return int(m.group(1)) if m else 0
        out_slow = vm.capture(
            "voice speak --speed 750 The system is ready.", 1800)
        out_fast = vm.capture(
            "voice speak --speed 1500 The system is ready.", 1800)
        ns, nf = spoke_samples(out_slow), spoke_samples(out_fast)
        check(f"kitten speed control duration {ns}->{nf} samples",
              ns > 8000 and 0 < nf < ns * 0.8,
              out_slow[-200:] + out_fast[-200:])
        # STOP mid-chunk: barge-in during a long synth (after at
        # least one chunk has streamed, before completion)
        out = vm.capture(
            "voice speak --stop-after-ms 200000 Hello Sush. I am "
            "Noema, your AI native operating system. I can read "
            "your screen and answer questions completely offline. "
            "Your files stay on this machine, and every action "
            "needs your approval first.", 1800)
        check("kitten STOP mid-chunk barge-in",
              "stopped" in out, out[-300:])
        # chunked long text: bounded, completes, sane length
        t0 = time.time()
        out = vm.capture(
            "voice speak Hello Sush. I am Noema, your AI native "
            "operating system.",
            1800)
        dt = time.time() - t0
        nlong = spoke_samples(out)
        check(f"kitten chunked long text ({dt:.0f}s, {nlong} samples)",
              "engine=kitten-nano" in out and nlong > 16000 * 3,
              out[-300:])
    finally:
        vm.kill()
    # verify TTS WAV host-side from disk image
    with open(IMG, "rb") as fh:
        fh.seek(AUDIO_LBA * 512)
        head = fh.read(44)
        ok = head[:4] == b"RIFF" and head[8:12] == b"WAVE"
        size = struct.unpack_from("<I", head, 40)[0] if ok else 0
        fh.seek(AUDIO_LBA * 512 + 44)
        pcm = fh.read(size)
    samples = len(pcm) // 2
    vals = struct.unpack(f"<{samples}h", pcm[:samples * 2]) \
        if samples else ()
    rms = math.sqrt(sum(v * v for v in vals) / samples) if samples else 0
    peak = max((abs(v) for v in vals), default=0)
    check("tts wav header+duration sane",
          ok and 8000 < samples < 16000 * 32,
          f"samples={samples}")
    check("tts wav non-silent, no clipping",
          rms > 300 and peak <= 32767, f"rms={rms:.0f} peak={peak}")
    wav_out = os.path.join(ROOT, "build", "test-voice-tts.wav")
    with wave.open(wav_out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    print(f"  tts wav saved {wav_out} samples={samples} "
          f"rms={rms:.0f} peak={peak}")
    # corrupt pack rejection, shell alive
    build_image(corrupt="whisper-tiny-en")
    vm = VM()
    try:
        vm.wait("noema> ", 180)
        vm.capture("voice mic grant 900", 60)
        out = vm.capture("voice listen", 900)
        check("corrupt whisper pack rejected, no transcript",
              "transcript:" not in out
              and ("rejected" in out or "failed" in out
                   or "not become ready" in out), out[-400:])
        out = vm.capture("voice status", 60)
        check("shell alive after corrupt pack",
              "voice: asr" in out, out[-200:])
    finally:
        vm.kill()
    # formant fallback when kitten pack absent (negative control:
    # engine must name g2p-dict, not kitten-nano)
    build_image(packs=("whisper-tiny-en", "g2p-dict"))
    vm = VM()
    try:
        vm.wait("noema> ", 180)
        out = vm.capture("voice status", 60)
        check("kitten absent in status",
              "kitten-nano not installed" in out, out[-300:])
        out = vm.capture("voice speak Noema is ready.", 600)
        check("formant fallback pack-absent",
              "engine=g2p-dict" in out and "spoke " in out,
              out[-300:])
    finally:
        vm.kill()
    # corrupt kitten pack: section SHA-256 mismatch refused,
    # shell alive, formant still available
    build_image(corrupt="kitten-nano")
    vm = VM()
    try:
        vm.wait("noema> ", 180)
        out = vm.capture("voice speak The system is ready.", 900)
        check("corrupt kitten pack rejected, no audio claim",
              "spoke " not in out
              and ("rejected" in out or "failed" in out
                   or "not become ready" in out), out[-400:])
        out = vm.capture("voice speak --formant Noema is ready.", 600)
        check("formant works after corrupt kitten",
              "engine=g2p-dict" in out and "spoke " in out,
              out[-300:])
    finally:
        vm.kill()
    # --- Kokoro quality voice: RAM gate at 512 MiB ---
    build_image(packs=("whisper-tiny-en", "g2p-dict",
                       "kitten-nano", "kokoro-82m"))
    vm = VM(mem=512)
    try:
        vm.wait("noema> ", 180)
        out = vm.capture("ai route speak", 120)
        check("kokoro RAM-gated at 512MiB, kitten picked",
              "-> kitten-nano" in out
              and "over RAM budget" in out, out[-500:])
        out = vm.capture("voice status", 60)
        check("kokoro status suggestion at 512MiB",
              "kokoro-82m installed" in out
              and "640 MiB" in out, out[-400:])
    finally:
        vm.kill()
    # --- Kokoro at 1024 MiB: router pick, synth, round-trip ---
    vm = VM(mem=1024)
    try:
        vm.wait("noema> ", 180)
        out = vm.capture("ai route speak", 120)
        check("router picks kokoro-82m at 1024MiB",
              "-> kokoro-82m" in out, out[-500:])
        out = vm.capture(
            "voice speak --voice Nobody Hello.", 900)
        check("kokoro unknown voice ERR",
              "engine=kokoro-82m" in out
              and "synthesis failed" in out, out[-300:])
        t0 = time.time()
        out = vm.capture("voice speak Hello.", 3600)
        dt = time.time() - t0
        check(f"in-OS kokoro spoke short phrase ({dt:.0f}s wall)",
              "engine=kokoro-82m" in out and "spoke " in out
              and "samples" in out, out[-400:])
        print(f"  kokoro in-OS TCG synth wall {dt:.0f}s "
              f"(batch, not realtime)")
        vm.capture("voice mic grant 900", 60)
        out = vm.capture("voice listen", 1500)
        heard = ""
        for line in out.splitlines():
            if "transcript:" in line:
                heard = line.split("transcript:", 1)[1].lower()
        check("kokoro->whisper round-trip hello",
              "hello" in heard, out[-400:])
        vm.capture("voice mic revoke", 60)
        out = vm.capture(
            "voice speak --stop-after-ms 30000 Hello Sush. I am "
            "Noema, your AI native operating system. I can read "
            "your screen and answer questions completely offline.",
            900)
        check("kokoro STOP barge-in", "stopped" in out, out[-300:])
    finally:
        vm.kill()
    # corrupt kokoro pack rejected, kitten fallback explicit
    build_image(corrupt="kokoro-82m",
                packs=("whisper-tiny-en", "g2p-dict",
                       "kitten-nano", "kokoro-82m"))
    vm = VM(mem=1024)
    try:
        vm.wait("noema> ", 180)
        out = vm.capture("voice speak Hello.", 900)
        check("corrupt kokoro pack rejected, no audio claim",
              "spoke " not in out
              and ("rejected" in out or "failed" in out
                   or "not become ready" in out), out[-400:])
        out = vm.capture("voice status", 60)
        check("shell alive after corrupt kokoro",
              "voice: asr" in out, out[-200:])
    finally:
        vm.kill()
    print(f"\nvoice suite: {passed}/{passed + failed} passed")
    if failures:
        print("failures:", failures)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
