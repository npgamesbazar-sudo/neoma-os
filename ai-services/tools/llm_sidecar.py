#!/usr/bin/env python3
"""NOEMA Phase 19I LLM sidecar: SmolLM2-135M-Instruct, offline ONNX.

Protocol (with src/multimodal.rs OnnxLlmBackend):
  stdin : frames u32le len + "max_tokens\\n<system prompt>\\n<user prompt>"
          (system/user separated by the first newline after max_tokens;
          user prompt may contain newlines)
  stdout: frames u32le len + "GEN <text>\\nEND\\n" | "ERR <msg>\\nEND\\n"
  stderr: diagnostics only

Greedy decoding with KV cache. The model is advisory only: the Rust
deterministic router/validator remains authoritative for actions.
"""
import argparse
import os
import struct
import sys

import numpy as np


def send(text: str) -> None:
    payload = text.encode("utf-8", "replace")
    sys.stdout.buffer.write(struct.pack("<I", len(payload)))
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


class LlmSidecar:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.session = None
        self.tokenizer = None

    def ensure_loaded(self):
        if self.session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = os.path.join(self.models_dir, "smollm2-135m-quantized.onnx")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"LLM model not installed: {path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(
            os.path.join(self.models_dir, "tokenizer.json")
        )
        print("llm sidecar loaded SmolLM2-135M quantized", file=sys.stderr, flush=True)

    def generate(self, system: str, user: str, max_tokens: int) -> str:
        self.ensure_loaded()
        prompt = (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        ids = self.tokenizer.encode(prompt).ids
        input_names = [i.name for i in self.session.get_inputs()]
        output_names = [o.name for o in self.session.get_outputs()]
        past = None
        generated = []
        total_len = len(ids)
        for step in range(max_tokens):
            current = ids if past is None else [generated[-1]]
            feeds = {
                "input_ids": np.array([current], dtype=np.int64),
                "attention_mask": np.ones((1, total_len), dtype=np.int64),
                "position_ids": np.array(
                    [list(range(total_len - len(current), total_len))], dtype=np.int64
                ),
            }
            for name in input_names:
                if name.startswith("past_key_values"):
                    if past is None:
                        feeds[name] = np.zeros((1, 3, 0, 64), dtype=np.float32)
                    else:
                        feeds[name] = past[name.replace("past_key_values", "present")]
            outputs = self.session.run(None, feeds)
            logits = outputs[output_names.index("logits")][0, -1]
            past = {
                name: outputs[output_names.index(name)]
                for name in output_names
                if name.startswith("present")
            }
            next_token = int(np.argmax(logits))
            if next_token == 2:  # <|im_end|> / eos
                break
            generated.append(next_token)
            total_len += 1
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return " ".join(text.split()).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default=".models/llm")
    args = parser.parse_args()
    sidecar = LlmSidecar(args.models_dir)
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
            text = payload.decode("utf-8", "replace")
            max_tokens_text, _, rest = text.partition("\n")
            system, _, user = rest.partition("\n")
            max_tokens = max(1, min(512, int(max_tokens_text.strip() or "128")))
            generated = sidecar.generate(system, user, max_tokens)
            if not generated:
                raise RuntimeError("LLM produced empty text")
            send(f"GEN {generated}\nEND\n")
        except Exception as exc:
            send(f"ERR {exc}\nEND\n")


if __name__ == "__main__":
    raise SystemExit(main())
