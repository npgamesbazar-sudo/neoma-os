#!/usr/bin/env python3
"""NOEMA Phase 19G image sidecar: CLIP + captioning, offline ONNX.

Protocol (with src/image_intel.rs OnnxImageIntelBackend):
  stdin : frames u32le len + "task\\narg\\n" + PPM bytes
          task = embed-image | embed-text (arg=text, no PPM) | caption
  stdout: frames u32le len + lines:
          EMB <512 floats> | CAP <text> | ERR <msg> | END
  stderr: diagnostics only

Models (local, lazy-loaded, never downloaded):
  clip-vision-quantized.onnx / clip-text-quantized.onnx
      CLIP ViT-B/32 (MIT), 512-dim joint embedding space
  caption-encoder-quantized.onnx / caption-decoder-merged-quantized.onnx
      ViT-GPT2 image captioning (Apache-2.0), greedy decoding
"""
import argparse
import io
import os
import struct
import sys

import numpy as np
from PIL import Image


def send(text: str) -> None:
    payload = text.encode("utf-8", "replace")
    sys.stdout.buffer.write(struct.pack("<I", len(payload)))
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


class ImageSidecar:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.sessions = {}
        self.clip_tokenizer = None
        self.caption_tokenizer = None

    def session(self, filename: str):
        if filename not in self.sessions:
            import onnxruntime as ort

            path = os.path.join(self.models_dir, filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"image model not installed: {path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
            opts.log_severity_level = 3
            self.sessions[filename] = ort.InferenceSession(
                path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            print(f"image sidecar loaded {filename}", file=sys.stderr, flush=True)
        return self.sessions[filename]

    # ---------------------------------------------------------------- CLIP
    def embed_image(self, image: Image.Image):
        session = self.session("clip-vision-quantized.onnx")
        # CLIP preprocessing: resize shortest side 224, center crop.
        w, h = image.size
        scale = 224 / min(w, h)
        resized = image.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
        left = (resized.width - 224) // 2
        top = (resized.height - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(cropped).astype(np.float32) / 255.0
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        arr = (arr - mean) / std
        embeds = session.run(None, {"pixel_values": arr.transpose(2, 0, 1)[None]})[0][0]
        return self._emb_line(embeds)

    def embed_text(self, text: str):
        if self.clip_tokenizer is None:
            from tokenizers import Tokenizer

            self.clip_tokenizer = Tokenizer.from_file(
                os.path.join(self.models_dir, "clip-tokenizer.json")
            )
        session = self.session("clip-text-quantized.onnx")
        encoding = self.clip_tokenizer.encode(text)
        ids = encoding.ids[:77]
        # CLIP tokenizer.json includes BOS/EOS via post-processor; if a
        # variant does not, add them (49406/49407).
        if not ids or ids[0] != 49406:
            ids = [49406] + ids + [49407]
        input_ids = np.array([ids], dtype=np.int64)
        embeds = session.run(None, {"input_ids": input_ids})[0][0]
        return self._emb_line(embeds)

    @staticmethod
    def _emb_line(embeds) -> str:
        norm = np.linalg.norm(embeds)
        if norm > 0:
            embeds = embeds / norm
        return "EMB " + " ".join(f"{float(v):.6f}" for v in embeds) + "\nEND\n"

    # ------------------------------------------------------------ captioning
    def caption(self, image: Image.Image):
        if self.caption_tokenizer is None:
            from tokenizers import Tokenizer

            self.caption_tokenizer = Tokenizer.from_file(
                os.path.join(self.models_dir, "caption-tokenizer.json")
            )
        encoder = self.session("caption-encoder-quantized.onnx")
        decoder = self.session("caption-decoder-merged-quantized.onnx")
        resized = image.resize((224, 224), Image.BICUBIC)
        arr = np.asarray(resized).astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        hidden = encoder.run(None, {"pixel_values": arr.transpose(2, 0, 1)[None]})[0]

        eos = 50256
        generated = [eos]  # decoder_start_token_id
        past = None
        input_names = [i.name for i in decoder.get_inputs()]
        for step in range(28):
            feeds = {
                "input_ids": np.array(
                    [generated if past is None else generated[-1:]], dtype=np.int64
                ),
                "encoder_hidden_states": hidden,
            }
            for name in input_names:
                if name.startswith("past_key_values"):
                    if past is None:
                        feeds[name] = np.zeros((1, 12, 0, 64), dtype=np.float32)
                    else:
                        feeds[name] = past[name.replace("past_key_values", "present")]
                elif name == "use_cache_branch":
                    feeds[name] = np.array([past is not None])
            outputs = decoder.run(None, feeds)
            output_names = [o.name for o in decoder.get_outputs()]
            logits = outputs[output_names.index("logits")][0, -1].copy()
            past = {
                name: outputs[output_names.index(name)]
                for name in output_names
                if name.startswith("present")
            }
            # Mild repetition penalty keeps greedy decoding sane.
            for token in set(generated[1:]):
                if logits[token] > 0:
                    logits[token] /= 1.3
                else:
                    logits[token] *= 1.3
            next_token = int(np.argmax(logits))
            if next_token == eos:
                break
            generated.append(next_token)
        text = self.caption_tokenizer.decode(generated[1:], skip_special_tokens=True)
        text = " ".join(text.split()).strip()
        if not text:
            raise RuntimeError("caption model produced empty text")
        return f"CAP {text}\nEND\n"

    def handle(self, task: str, arg: str, ppm_bytes: bytes) -> str:
        if task == "embed-text":
            return self.embed_text(arg)
        image = Image.open(io.BytesIO(ppm_bytes)).convert("RGB")
        if task == "embed-image":
            return self.embed_image(image)
        if task == "caption":
            return self.caption(image)
        raise ValueError(f"unknown image task: {task}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default=".models/image")
    args = parser.parse_args()
    sidecar = ImageSidecar(args.models_dir)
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
            head, _, rest = payload.partition(b"\n")
            arg, _, ppm = rest.partition(b"\n")
            send(
                sidecar.handle(
                    head.decode("utf-8", "replace"),
                    arg.decode("utf-8", "replace"),
                    ppm,
                )
            )
        except Exception as exc:
            send(f"ERR {exc}\nEND\n")


if __name__ == "__main__":
    raise SystemExit(main())
