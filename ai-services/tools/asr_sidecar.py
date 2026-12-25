#!/usr/bin/env python3
"""NOEMA Phase 19B ASR sidecar: faster-whisper, fully offline inference.

Persistent protocol (with src/speech.rs SubprocessBackend):
  stdin : repeated frames: u32le payload_len, then payload =
          2-byte language code ("en"/"ne"/"--" for auto) + WAV bytes
          (16 kHz mono 16-bit PCM). EOF ends the sidecar.
  stdout: per frame, one JSON object per segment line:
          {"start": sec, "end": sec, "text": str,
           "language": "en"|"ne"|..., "confidence": 0..1}
          terminated by {"done": true}
  stderr: diagnostics only

The model loads once and stays resident — reloading per segment made
real-time factor worse than 1.0 in testing. The model is a local
directory; local_files_only=True means a missing model is a loud
error, never a silent network download at inference time.
"""
import argparse
import io
import json
import math
import os
import struct
import sys
import wave

import numpy as np


def decode_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"sidecar expects 16-bit PCM, got sample width {width}")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        target = int(len(audio) * 16000 / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--model-dir", default=".models")
    args = parser.parse_args()

    from faster_whisper import WhisperModel

    # Prefer an explicitly downloaded local copy (checksum-verified at
    # install time) over the HF cache layout.
    local_copy = os.path.join(args.model_dir, f"{args.model}-local")
    model_ref = local_copy if os.path.isdir(local_copy) else args.model
    try:
        model = WhisperModel(
            model_ref,
            device="cpu",
            compute_type="int8",
            download_root=args.model_dir,
            local_files_only=True,
        )
    except Exception as exc:
        print(
            f"ASR model '{args.model}' not present in {args.model_dir} "
            f"(offline mode refuses to download silently): {exc}",
            file=sys.stderr,
        )
        return 2
    print(f"sidecar ready: model={model_ref}", file=sys.stderr, flush=True)

    stdin = sys.stdin.buffer
    while True:
        header = stdin.read(4)
        if len(header) < 4:
            return 0  # EOF: parent closed the session
        (payload_len,) = struct.unpack("<I", header)
        payload = b""
        while len(payload) < payload_len:
            chunk = stdin.read(payload_len - len(payload))
            if not chunk:
                return 0
            payload += chunk
        lang_code = payload[:2].decode("ascii", "replace")
        language = None if lang_code == "--" else lang_code
        try:
            audio = decode_wav(payload[2:])
            if len(audio) > 0:
                segments, info = model.transcribe(
                    audio,
                    language=language,
                    beam_size=5,
                    vad_filter=False,  # Rust pipeline already VAD-segments
                    word_timestamps=False,
                )
                for seg in segments:
                    # Confidence estimate: exp(mean token logprob).
                    confidence = float(min(1.0, max(0.0, math.exp(seg.avg_logprob))))
                    print(
                        json.dumps(
                            {
                                "start": round(seg.start, 3),
                                "end": round(seg.end, 3),
                                "text": seg.text.strip(),
                                "language": info.language,
                                "confidence": round(confidence, 4),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        except Exception as exc:  # one bad frame must not kill the session
            print(f"frame error: {exc}", file=sys.stderr, flush=True)
        print(json.dumps({"done": True}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
