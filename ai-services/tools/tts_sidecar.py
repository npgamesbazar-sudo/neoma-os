#!/usr/bin/env python3
"""NOEMA Phase 19C TTS sidecar: Piper, fully offline synthesis.

Persistent protocol (with src/voice.rs PiperBackend):
  stdin : repeated frames: u32le payload_len, then payload =
          "voice_id\\tspeed\\n" + UTF-8 text (one sentence)
  stdout: per frame: u32le payload_len, then payload =
          u32le sample_rate + i16 PCM samples.
          sample_rate 0 = error frame, rest is a UTF-8 message.
  stderr: diagnostics only

Voices are local .onnx files in --voices-dir, loaded once and kept
resident. A missing voice is an error frame, never a silent download.
Speed maps to Piper length_scale = 1/speed.
"""
import argparse
import os
import struct
import sys
import warnings

warnings.filterwarnings("ignore")


def send(payload: bytes) -> None:
    sys.stdout.buffer.write(struct.pack("<I", len(payload)))
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def send_error(message: str) -> None:
    send(struct.pack("<I", 0) + message.encode("utf-8", "replace"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voices-dir", default=".models/voices")
    args = parser.parse_args()

    from piper import PiperVoice, SynthesisConfig

    voices = {}

    def get_voice(voice_id: str):
        if voice_id not in voices:
            path = os.path.join(args.voices_dir, f"{voice_id}.onnx")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"voice not installed: {path}")
            voices[voice_id] = PiperVoice.load(path)
            print(f"tts sidecar loaded voice {voice_id}", file=sys.stderr, flush=True)
        return voices[voice_id]

    stdin = sys.stdin.buffer
    while True:
        header = stdin.read(4)
        if len(header) < 4:
            return 0
        (payload_len,) = struct.unpack("<I", header)
        payload = b""
        while len(payload) < payload_len:
            chunk = stdin.read(payload_len - len(payload))
            if not chunk:
                return 0
            payload += chunk
        try:
            head, _, text = payload.decode("utf-8").partition("\n")
            voice_id, _, speed_str = head.partition("\t")
            speed = float(speed_str) if speed_str else 1.0
            voice = get_voice(voice_id.strip())
            config = SynthesisConfig(length_scale=1.0 / max(0.1, speed))
            pcm = bytearray()
            sample_rate = 22050
            for chunk in voice.synthesize(text, syn_config=config):
                sample_rate = chunk.sample_rate
                pcm.extend(chunk.audio_int16_bytes)
            if not pcm:
                send_error(f"synthesis produced no audio for: {text[:80]!r}")
            else:
                send(struct.pack("<I", sample_rate) + bytes(pcm))
        except Exception as exc:  # one bad frame must not kill the session
            send_error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
