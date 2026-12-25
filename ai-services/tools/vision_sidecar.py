#!/usr/bin/env python3
"""NOEMA Phase 19E vision sidecar: offline ONNX models, persistent.

Protocol (with src/vision.rs OnnxVisionBackend):
  stdin : frames u32le len + "flags\\n" + PPM bytes
          flags: comma list of detect,classify,faces,codes,ocr
  stdout: frames u32le len + lines:
          DET label\\tconf\\tx\\ty\\tw\\th   (normalized xywh)
          CLS label\\tconf
          FACE conf\\tx\\ty\\tw\\th
          QR text | BAR text | OCR conf\\ttext
          NOTE task failed: ...   (per-task failure, others continue)
          ERR message             (fatal for this frame)
          END
  stderr: diagnostics only

Models (local files in --models-dir, loaded lazily, never downloaded):
  detr-resnet50-int8.onnx   COCO object detection (Apache-2.0 DETR)
  mobilenetv2-12.onnx       ImageNet classification (ONNX zoo)
  ultraface-rfb320.onnx     face detection only, no identity (MIT)
QR/barcode via OpenCV; OCR via RapidOCR (PP-OCR, Apache-2.0).
Face identity recognition is intentionally absent.
"""
import argparse
import io
import json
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


class VisionSidecar:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.sessions = {}
        self.detr_labels = None
        self.imagenet_labels = None
        self.ocr_engine = None

    def session(self, filename: str):
        if filename not in self.sessions:
            import onnxruntime as ort

            path = os.path.join(self.models_dir, filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"vision model not installed: {path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
            opts.log_severity_level = 3  # errors only; warnings flood stderr
            self.sessions[filename] = ort.InferenceSession(
                path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            print(f"vision sidecar loaded {filename}", file=sys.stderr, flush=True)
        return self.sessions[filename]

    # ---------------------------------------------------------- detection
    def detect(self, image: Image.Image):
        if self.detr_labels is None:
            with open(os.path.join(self.models_dir, "detr-config.json")) as fh:
                config = json.load(fh)
            self.detr_labels = config["id2label"]
        session = self.session("detr-resnet50-int8.onnx")
        # DETR preprocessing: shortest side 800, longest capped 1333.
        w, h = image.size
        scale = 800 / min(w, h)
        if max(w, h) * scale > 1333:
            scale = 1333 / max(w, h)
        resized = image.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
        arr = np.asarray(resized).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        pixel_values = arr.transpose(2, 0, 1)[None]
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: pixel_values})
        names = [o.name for o in session.get_outputs()]
        logits = outputs[names.index("logits")][0]       # [100, 92]
        boxes = outputs[names.index("pred_boxes")][0]    # [100, 4] cxcywh
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        lines = []
        for i in range(len(boxes)):
            class_id = int(np.argmax(probs[i, :-1]))  # last = no-object
            confidence = float(probs[i, class_id])
            if confidence < 0.65:
                continue
            label = self.detr_labels.get(str(class_id), f"class-{class_id}")
            if label == "N/A":
                continue
            cx, cy, bw, bh = [float(v) for v in boxes[i]]
            x = min(max(cx - bw / 2, 0.0), 1.0)
            y = min(max(cy - bh / 2, 0.0), 1.0)
            lines.append((label, confidence, x, y, bw, bh))
        # Same-label NMS: int8 DETR emits near-duplicate boxes with
        # saturated confidence (7 vases in one room photo).
        lines.sort(key=lambda d: -d[1])
        kept = []
        for det in lines:
            def iou(a, b):
                x1, y1 = max(a[2], b[2]), max(a[3], b[3])
                x2 = min(a[2] + a[4], b[2] + b[4])
                y2 = min(a[3] + a[5], b[3] + b[5])
                if x2 <= x1 or y2 <= y1:
                    return 0.0
                inter = (x2 - x1) * (y2 - y1)
                return inter / max(a[4] * a[5] + b[4] * b[5] - inter, 1e-9)

            def duplicate(a, b):
                if iou(a, b) >= 0.4:
                    return True
                # Tiny duplicate boxes can have low IoU while sharing
                # a center (DETR int8 vase spam in the room photo).
                ca = (a[2] + a[4] / 2, a[3] + a[5] / 2)
                cb = (b[2] + b[4] / 2, b[3] + b[5] / 2)
                center_dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
                area_ratio = min(a[4] * a[5], b[4] * b[5]) / max(a[4] * a[5], b[4] * b[5], 1e-9)
                return center_dist < 0.035 and area_ratio > 0.35

            if all(det[0] != other[0] or not duplicate(det, other) for other in kept):
                kept.append(det)
        return [
            f"DET {label}\t{conf:.3f}\t{x:.4f}\t{y:.4f}\t{bw:.4f}\t{bh:.4f}"
            for label, conf, x, y, bw, bh in kept
        ]

    # ------------------------------------------------------- classification
    def classify(self, image: Image.Image):
        if self.imagenet_labels is None:
            with open(os.path.join(self.models_dir, "imagenet-classes.txt")) as fh:
                self.imagenet_labels = [line.strip() for line in fh if line.strip()]
        session = self.session("mobilenetv2-12.onnx")
        resized = image.resize((256, 256), Image.BILINEAR).crop((16, 16, 240, 240))
        arr = np.asarray(resized).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        input_name = session.get_inputs()[0].name
        logits = session.run(None, {input_name: arr.transpose(2, 0, 1)[None]})[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        top = np.argsort(probs)[::-1][:5]
        return [
            f"CLS {self.imagenet_labels[i]}\t{float(probs[i]):.3f}" for i in top
        ]

    # ---------------------------------------------------------------- faces
    def faces(self, image: Image.Image):
        session = self.session("ultraface-rfb320.onnx")
        resized = image.resize((320, 240), Image.BILINEAR)
        arr = np.asarray(resized).astype(np.float32)
        arr = (arr - 127.0) / 128.0
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: arr.transpose(2, 0, 1)[None]})
        names = [o.name for o in session.get_outputs()]
        scores = outputs[names.index("scores")][0]  # [N, 2]
        boxes = outputs[names.index("boxes")][0]    # [N, 4] x1y1x2y2
        candidates = []
        for i in range(len(boxes)):
            confidence = float(scores[i, 1])
            if confidence >= 0.7:
                candidates.append((confidence, [float(v) for v in boxes[i]]))
        # Non-maximum suppression.
        candidates.sort(key=lambda c: -c[0])
        kept = []
        for confidence, box in candidates:
            def iou(a, b):
                x1, y1 = max(a[0], b[0]), max(a[1], b[1])
                x2, y2 = min(a[2], b[2]), min(a[3], b[3])
                if x2 <= x1 or y2 <= y1:
                    return 0.0
                inter = (x2 - x1) * (y2 - y1)
                area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
                return inter / max(area(a) + area(b) - inter, 1e-9)

            if all(iou(box, kept_box) < 0.3 for _, kept_box in kept):
                kept.append((confidence, box))
        return [
            f"FACE {conf:.3f}\t{box[0]:.4f}\t{box[1]:.4f}\t{box[2]-box[0]:.4f}\t{box[3]-box[1]:.4f}"
            for conf, box in kept
        ]

    # ---------------------------------------------------------------- codes
    def codes(self, image: Image.Image):
        import cv2

        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        lines = []
        detector = cv2.QRCodeDetector()
        ok, decoded, _points, _ = detector.detectAndDecodeMulti(bgr)
        if ok:
            for text in decoded:
                if text:
                    lines.append(f"QR {text}")
        try:
            barcode_detector = cv2.barcode.BarcodeDetector()
            ok, decoded, _types, _points = barcode_detector.detectAndDecodeMulti(bgr)
            if ok:
                for text in decoded:
                    if text:
                        lines.append(f"BAR {text}")
        except Exception as exc:
            lines.append(f"NOTE barcode failed: {exc}")
        return lines

    # ------------------------------------------------------------------ ocr
    def ocr(self, image: Image.Image):
        if self.ocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self.ocr_engine = RapidOCR()
            print("vision sidecar loaded RapidOCR", file=sys.stderr, flush=True)
        result, _elapse = self.ocr_engine(np.asarray(image))
        lines = []
        if result:
            img_w, img_h = image.size
            for box, text, confidence in result:
                text = text.replace("\t", " ").replace("\n", " ").strip()
                confidence = float(confidence)
                # Hallucination filter: PP-OCR invents single CJK
                # characters on portraits/QR codes at conf ~0.5-0.7.
                if text and confidence >= 0.6 and (len(text) > 1 or confidence >= 0.9):
                    xs = [p[0] / img_w for p in box]
                    ys = [p[1] / img_h for p in box]
                    x, y = min(xs), min(ys)
                    lines.append(
                        f"OCR {confidence:.3f}\t{x:.4f}\t{y:.4f}\t"
                        f"{max(xs)-x:.4f}\t{max(ys)-y:.4f}\t{text}"
                    )
        return lines

    def analyze(self, flags: str, ppm_bytes: bytes) -> str:
        image = Image.open(io.BytesIO(ppm_bytes)).convert("RGB")
        wanted = {flag.strip() for flag in flags.split(",") if flag.strip()}
        lines = []
        for task in ["detect", "classify", "faces", "codes", "ocr"]:
            if task not in wanted:
                continue
            try:
                lines.extend(getattr(self, task)(image))
            except Exception as exc:  # one task must not kill the rest
                lines.append(f"NOTE {task} failed: {exc}")
        lines.append("END")
        return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default=".models/vision")
    args = parser.parse_args()
    sidecar = VisionSidecar(args.models_dir)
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
            flags, _, ppm = payload.partition(b"\n")
            send(sidecar.analyze(flags.decode("utf-8", "replace"), ppm))
        except Exception as exc:
            send(f"ERR {exc}\nEND\n")


if __name__ == "__main__":
    raise SystemExit(main())
