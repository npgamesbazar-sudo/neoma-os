#!/usr/bin/env python3
"""Build the kokoro-82m quality-voice pack (NKOK1) for Noema.

Extracts weights from the Kokoro-82M int8 ONNX release
(Apache-2.0, hexgrad), dequantizes them with the same node-trace
logic as the verified numpy reference (~/workspace/noema-kokoro-
prep/*_ref.py), transforms each tensor into the C runtime layout
(matmul [in][out], conv [in][k][out]), and requantizes large
tensors to int8 with per-output-column scales (small tensors
fp16). Voices: 8-voice English subset of voices-v1.0.bin
(510x256 style rows, fp16). G2P section copied from the
kitten-nano pack (own CMUdict G2P, BSD dict).

Container NKOK1: sections model NKTP2 / voices NKTV1 / g2p
NKTG1, each SHA-256 in the header, verified by the voice cell
before dequantizing. Whole-pack SHA-256 pinned in
models/kokoro-82m.pack.json. Weights never in git/tarball;
catalogue-optional quality pack only, never the base image.

Also emits user/kokoro/kokoro_weights.h (offsets only, no
weights) so the C modules and the pack cannot drift.

Requires: onnx, numpy (pip install onnx).
Usage: make_kokoro_pack.py [onnx] [voices.bin] [kitten_pack]
                           [out_pack] [out_header]
"""
import hashlib
import os
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

HOME = os.path.expanduser("~")
ONNX = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HOME, "workspace/noema-v16-prep/tts/kokoro-v1.0.int8.onnx")
VOICES = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    HOME, "workspace/noema-v16-prep/tts/voices-v1.0.bin")
KITTEN_PACK = sys.argv[3] if len(sys.argv) > 3 else os.path.join(
    HOME, "workspace/noema-voice-packs/kitten-nano.noemvoice")
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(
    HOME, "workspace/noema-voice-packs/kokoro-82m.noemvoice")
HEADER = sys.argv[5] if len(sys.argv) > 5 else os.path.join(
    HOME, "workspace/noema-os/user/kokoro/kokoro_weights.h")

VOICE_SUBSET = ["af_heart", "af_bella", "af_nicole", "af_sarah",
                "am_adam", "am_michael", "bf_emma", "bm_george"]

m = onnx.load(ONNX)
init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
nodes = {n.name: n for n in m.graph.node}
prod = {}
for n in m.graph.node:
    for o in n.output:
        prod[o] = n
ZP = init["onnx::LSTM_6930_zero_point"].astype(np.float32)


def dq_named(qname):
    base = qname[:-len("_quantized")]
    q = init[qname].astype(np.float32)
    s = init[base + "_scale"].astype(np.float32)
    z = (init[base + "_zero_point"].astype(np.float32)
         if base + "_zero_point" in init else 0.0)
    return (q - z) * s


def dq_dir(qname):
    base = qname[:-len("_quantized")]
    q = init[qname].astype(np.float32)
    s = init[base + "_scale"].astype(np.float32)
    return (q - ZP[:, None, None]) * s[:, None, None]


def dq_node(node_name):
    n = nodes[node_name]
    cand = [i for i in n.input if i.endswith("_quantized") and i in init]
    if not cand:
        return init[n.input[1]].astype(np.float32)
    wq = cand[0]
    base = wq[:-len("_quantized")]
    q = init[wq].astype(np.float32)
    if base + "_scale" in init:
        s = init[base + "_scale"].astype(np.float32)
    else:
        sm = nodes[node_name.replace(
            "Conv_quant", "Conv_quant_scales_mul").replace(
            "Gemm_MatMul_quant", "Gemm_MatMul_quant_scales_mul")]
        sname = [i for i in sm.input if i in init][0]
        s = init[sname].astype(np.float32)
    zp = [i for i in n.input if i.endswith("_zero_point") and i in init]
    z = init[zp[-1]].astype(np.float32) if zp else 0.0
    return (q - z) * s


def matmul_weight(add_out):
    add = prod[add_out]
    if add.op_type == "FastGelu":
        mul = add.input[0]
    else:
        mul = [i for i in add.input if i in prod][0]
    cast = prod[mul].input[0]
    mm = prod[prod[cast].input[0]]
    wq = [i for i in mm.input if i.endswith("_quantized") and i in init][0]
    base = wq[:-len("_quantized")]
    q = init[wq].astype(np.float32)
    s = init[base + "_scale"].astype(np.float32)
    zp = [i for i in mm.input if i.endswith("_zero_point")]
    z = init[zp[-1]].astype(np.float32) if zp else 0.0
    return (q - z) * s


def bias(name):
    return init[name].astype(np.float32)


def conv_layout(w):
    """[cout][cin][k] -> [cin][k][cout] (C conv layout)."""
    return np.ascontiguousarray(w.transpose(1, 2, 0))


# ---- module tensor lists: (name, fp32 array in C layout) ----
def albert_tensors():
    B = "encoder.bert."
    L = B + "encoder.albert_layer_groups.0.albert_layers.0."
    A = "/encoder/bert/encoder/albert_layer_groups.0/albert_layers.0/"
    return [
        ("word_emb", dq_named(B + "embeddings.word_embeddings.weight_quantized")),
        ("pos_emb", dq_named(B + "embeddings.position_embeddings.weight_quantized")),
        ("tok_emb", dq_named(B + "embeddings.token_type_embeddings.weight_quantized")),
        ("emb_ln_w", bias(B + "embeddings.LayerNorm.weight")),
        ("emb_ln_b", bias(B + "embeddings.LayerNorm.bias")),
        ("map_w", matmul_weight("/encoder/bert/encoder/embedding_hidden_mapping_in/Add_output_0")),
        ("map_b", bias(B + "encoder.embedding_hidden_mapping_in.bias")),
        ("q_w", matmul_weight(A + "attention/query/Add_output_0")),
        ("q_b", bias(L + "attention.query.bias")),
        ("k_w", matmul_weight(A + "attention/key/Add_output_0")),
        ("k_b", bias(L + "attention.key.bias")),
        ("v_w", matmul_weight(A + "attention/value/Add_output_0")),
        ("v_b", bias(L + "attention.value.bias")),
        ("dense_w", matmul_weight(A + "attention/dense/Add_output_0")),
        ("dense_b", bias(L + "attention.dense.bias")),
        ("attn_ln_w", bias(L + "attention.LayerNorm.weight")),
        ("attn_ln_b", bias(L + "attention.LayerNorm.bias")),
        ("ffn_w", matmul_weight(A + "activation/Mul_3_output_0")),
        ("ffn_b", bias(L + "ffn.bias")),
        ("ffn_out_w", matmul_weight(A + "ffn_output/Add_output_0")),
        ("ffn_out_b", bias(L + "ffn_output.bias")),
        ("full_ln_w", bias(L + "full_layer_layer_norm.weight")),
        ("full_ln_b", bias(L + "full_layer_layer_norm.bias")),
        ("proj_w", matmul_weight("/encoder/bert_encoder/Add_output_0")),
        ("proj_b", bias("encoder.bert_encoder.bias")),
    ]


def textenc_tensors():
    out = [("emb", dq_named(
        "encoder.text_encoder.embedding.weight_quantized"))]
    for i in range(3):
        out.append((f"cnn{i}_w", conv_layout(dq_named(
            f"/encoder/text_encoder/cnn.{i}/Mul_output_0_quantized"))))
        out.append((f"cnn{i}_b", bias(
            f"encoder.text_encoder.cnn.{i}.0.bias")))
        out.append((f"cnn{i}_g", bias(
            f"encoder.text_encoder.cnn.{i}.1.gamma")))
        out.append((f"cnn{i}_beta", bias(
            f"encoder.text_encoder.cnn.{i}.1.beta")))
    out.append(("lstm_w", dq_dir("onnx::LSTM_6930_quantized")))
    out.append(("lstm_r", dq_dir("onnx::LSTM_6931_quantized")))
    out.append(("lstm_b", bias("onnx::LSTM_6929")))
    return out


def predictor_tensors():
    out = []
    for idx, (wn, rn, bn) in enumerate([
            ("onnx::LSTM_6749", "onnx::LSTM_6750", "onnx::LSTM_6748"),
            ("onnx::LSTM_6794", "onnx::LSTM_6795", "onnx::LSTM_6793"),
            ("onnx::LSTM_6839", "onnx::LSTM_6840", "onnx::LSTM_6838"),
            ("onnx::LSTM_6884", "onnx::LSTM_6885", "onnx::LSTM_6883")]):
        out.append((f"lstm{idx}_w", dq_dir(wn + "_quantized")))
        out.append((f"lstm{idx}_r", dq_dir(rn + "_quantized")))
        out.append((f"lstm{idx}_b", bias(bn)))
    for i in (1, 3, 5):
        # dq_col semantics from predictor_ref: zp may be borrowed
        qname = f"encoder.predictor.text_encoder.lstms.{i}.fc.weight_quantized"
        base = qname[:-len("_quantized")]
        q = init[qname].astype(np.float32)
        s = init[base + "_scale"].astype(np.float32)
        if base + "_zero_point" in init:
            z = init[base + "_zero_point"].astype(np.float32)
        else:
            z = 0.0
            for n in m.graph.node:
                if qname in n.input:
                    zps = [x for x in n.input
                           if x.endswith("_zero_point") and x in init]
                    if zps:
                        z = init[zps[-1]].astype(np.float32)
                    break
        out.append((f"adaln{i}_w", (q - z) * s))
        out.append((f"adaln{i}_b", bias(
            f"encoder.predictor.text_encoder.lstms.{i}.fc.bias")))
    add = prod["/encoder/predictor/duration_proj/linear_layer/Add_output_0"]
    mul = [i for i in add.input if i in prod][0]
    cast = prod[mul].input[0]
    mm = prod[prod[cast].input[0]]
    wq = [i for i in mm.input if i.endswith("_quantized") and i in init][0]
    base = wq[:-len("_quantized")]
    q = init[wq].astype(np.float32)
    s = init[base + "_scale"].astype(np.float32)
    zp = [i for i in mm.input if i.endswith("_zero_point")]
    z = init[zp[-1]].astype(np.float32) if zp else 0.0
    out.append(("dur_w", (q - z) * s))
    out.append(("dur_b", bias(
        "encoder.predictor.duration_proj.linear_layer.bias")))
    return out


def adain_block_tensors(node_blk, init_blk, tag, pool=False):
    """One AdaIN ResNet block (f0n/decoder): norm1/2 fc, conv1x1,
    optional depthwise pool, conv1, conv2. node_blk/init_blk are
    full prefixes, e.g. /encoder/F0.0 and encoder.predictor.F0.0."""
    out = []
    for norm in ("norm1", "norm2"):
        out.append((f"{tag}_{norm}_fc_w", dq_node(
            f"{node_blk}/{norm}/fc/Gemm_MatMul_quant")))
        out.append((f"{tag}_{norm}_fc_b", bias(
            f"{init_blk}.{norm}.fc.bias")))
    if f"{node_blk}/conv1x1/Conv_quant" in nodes:
        out.append((f"{tag}_conv1x1_w", conv_layout(dq_node(
            f"{node_blk}/conv1x1/Conv_quant"))))
        cb = f"{init_blk}.conv1x1.bias"
        out.append((f"{tag}_conv1x1_b",
                    bias(cb) if cb in init else np.zeros(1, np.float32)))
    if pool:
        pw = dq_node(f"{node_blk}/pool/ConvTranspose")
        out.append((f"{tag}_pool_w",
                    np.ascontiguousarray(pw[:, 0, :])))  # [C][3]
        out.append((f"{tag}_pool_b", bias(f"{init_blk}.pool.bias")))
    for conv in ("conv1", "conv2"):
        out.append((f"{tag}_{conv}_w", conv_layout(dq_node(
            f"{node_blk}/{conv}/Conv_quant"))))
        out.append((f"{tag}_{conv}_b", bias(f"{init_blk}.{conv}.bias")))
    return out


def f0n_tensors():
    out = [("shared_w", dq_dir("onnx::LSTM_6981_quantized")),
           ("shared_r", dq_dir("onnx::LSTM_6982_quantized")),
           ("shared_b", bias("onnx::LSTM_6980"))]
    for stream in ("F0", "N"):
        for blk in range(3):
            out += adain_block_tensors(
                f"/encoder/{stream}.{blk}",
                f"encoder.predictor.{stream}.{blk}",
                f"{stream.lower()}{blk}", pool=(blk == 1))
        pw = dq_node(f"/encoder/{stream}_proj/Conv_quant")
        out.append((f"{stream.lower()}_proj_w",
                    np.ascontiguousarray(pw[0, :, 0])))
        out.append((f"{stream.lower()}_proj_b", bias(
            f"encoder.predictor.{stream}_proj.bias")))
    return out


def decoder_tensors():
    out = []
    out.append(("asr_res_w", conv_layout(dq_node(
        "/decoder/decoder/asr_res/asr_res.0/Conv_quant"))))
    out.append(("asr_res_b", bias("decoder.decoder.asr_res.0.bias")))
    for blk in ("F0_conv", "N_conv"):
        w = dq_node(f"/decoder/decoder/{blk}/Conv_quant")
        out.append((f"{blk.lower()}_w",
                    np.ascontiguousarray(w[0, 0, :])))
        out.append((f"{blk.lower()}_b", bias(f"decoder.decoder.{blk}.bias")))
    for blk in ("encode", "decode.0", "decode.1", "decode.2", "decode.3"):
        tag = blk.replace(".", "")
        out += adain_block_tensors(
            f"/decoder/decoder/{blk}", f"decoder.decoder.{blk}",
            tag, pool=(blk == "decode.3"))
    return out


def generator_tensors():
    out = []
    blocks = ["noise_res.0", "noise_res.1"] + \
             [f"resblocks.{i}" for i in range(6)]
    for blk in blocks:
        tag = blk.replace(".", "")
        for j in range(3):
            for side in ("1", "2"):
                out.append((f"{tag}_adain{side}_{j}_fc_w", dq_node(
                    f"/decoder/decoder/generator/{blk}/adain{side}.{j}"
                    "/fc/Gemm_MatMul_quant")))
                out.append((f"{tag}_adain{side}_{j}_fc_b", bias(
                    f"decoder.decoder.generator.{blk}.adain{side}.{j}"
                    ".fc.bias")))
                out.append((f"{tag}_alpha{side}_{j}", np.ascontiguousarray(
                    bias(f"decoder.decoder.generator.{blk}"
                         f".alpha{side}.{j}")[0, :, 0])))
                out.append((f"{tag}_convs{side}_{j}_w", conv_layout(
                    dq_node(f"/decoder/decoder/generator/{blk}"
                            f"/convs{side}.{j}/Conv_quant"))))
                out.append((f"{tag}_convs{side}_{j}_b", bias(
                    f"decoder.decoder.generator.{blk}.convs{side}.{j}"
                    ".bias")))
    # ups: ConvTranspose weights [cin][cout][k] -> [k][cin][cout]
    # (per-tap contiguous so C can int8-matmul each tap)
    for i, mul in enumerate(("Mul_output_0", "Mul_1_output_0")):
        w = init[f"/decoder/decoder/generator/{mul}"].astype(np.float32)
        out.append((f"ups{i}_w", np.ascontiguousarray(w.transpose(2, 0, 1))))
        out.append((f"ups{i}_b", bias(
            f"decoder.decoder.generator.ups.{i}.bias")))
    for i in range(2):
        out.append((f"noise_conv{i}_w", conv_layout(dq_node(
            f"/decoder/decoder/generator/noise_convs.{i}/Conv_quant"))))
        out.append((f"noise_conv{i}_b", bias(
            f"decoder.decoder.generator.noise_convs.{i}.bias")))
    w = init["/decoder/decoder/generator/Mul_2_output_0"].astype(np.float32)
    out.append(("conv_post_w", conv_layout(w)))
    out.append(("conv_post_b", bias(
        "decoder.decoder.generator.conv_post.bias")))
    lw = init["onnx::MatMul_6993"].astype(np.float32)
    out.append(("msource_w", np.ascontiguousarray(lw.reshape(-1))))
    out.append(("msource_b", bias(
        "decoder.decoder.generator.m_source.l_linear.bias")))
    ib = bias("decoder.decoder.generator.stft.istft.stft.inverse_basis")
    out.append(("inverse_basis", np.ascontiguousarray(ib[:, 0, :])))
    return out


MODULES = [
    ("albert", "KA", albert_tensors),
    ("textenc", "KT", textenc_tensors),
    ("predictor", "KP", predictor_tensors),
    ("f0n", "KF", f0n_tensors),
    ("decoder", "KD", decoder_tensors),
    ("generator", "KG", generator_tensors),
]


def quantize(arr):
    """Return (dtype, payload bytes). dtype3 int8 per-column,
    dtype1 fp16. Column = last axis."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.size >= 4096 and a.ndim >= 2 and a.shape[-1] >= 16:
        cols = a.shape[-1]
        flat = a.reshape(-1, cols)
        mx = np.abs(flat).max(axis=0)
        scale = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float32)
        q = np.round(flat / scale).clip(-127, 127).astype(np.int8)
        return 3, struct.pack("<I", cols) + scale.tobytes() + q.tobytes()
    return 1, a.astype(np.float16).tobytes()


def build_model():
    body = b"NKTP2\0\0\0" + struct.pack("<I", len(MODULES))
    header = []
    counts = []
    for mod_name, prefix, fn in MODULES:
        tensors = fn()
        total = sum(int(np.prod(a.shape)) for _, a in tensors)
        counts.append(total)
        body += struct.pack("<B", len(mod_name)) + mod_name.encode()
        body += struct.pack("<II", total, len(tensors))
        off = 0
        for name, arr in tensors:
            cnt = int(np.prod(arr.shape))
            dtype, payload = quantize(arr)
            body += struct.pack("<IIB", off, cnt, dtype) + payload
            header.append(f"#define {prefix}_{name.upper()} {off}")
            off += cnt
        print(f"module {mod_name}: {len(tensors)} tensors, "
              f"{total} floats")
    return body, header, counts


def build_voices():
    data = np.load(VOICES)
    body = b"NKTV1\0\0\0" + struct.pack("<I", len(VOICE_SUBSET))
    for name in VOICE_SUBSET:
        rows = data[name][:, 0, :].astype(np.float32)
        assert rows.shape == (510, 256), (name, rows.shape)
        body += struct.pack("<B", len(name)) + name.encode()
        body += struct.pack("<II", 510, 256)
        body += rows.astype(np.float16).tobytes()
    return body


def extract_g2p():
    pack = open(KITTEN_PACK, "rb").read()
    assert pack[:5] == b"NKIT1", pack[:5]
    nsec = struct.unpack_from("<I", pack, 8)[0]
    for i in range(nsec):
        e = pack[12 + i * 56:12 + (i + 1) * 56]
        name = e[:16].split(b"\0")[0].decode()
        off, slen = struct.unpack_from("<II", e, 16)
        if name == "g2p":
            return pack[off:off + slen]
    raise SystemExit("no g2p section in kitten pack")


def main():
    model, header, counts = build_model()
    voices = build_voices()
    g2p = extract_g2p()
    sections = [("model", model), ("voices", voices), ("g2p", g2p)]
    header_len = 12 + len(sections) * 56
    off = header_len
    entries = b""
    body = b""
    for name, data in sections:
        entries += struct.pack("<16sII32s", name.encode(), off,
                               len(data), hashlib.sha256(data).digest())
        body += data
        off += len(data)
    pack = b"NKOK1\0\0\0" + struct.pack("<I", len(sections)) + entries + body
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as fh:
        fh.write(pack)
    print(f"{OUT}: {len(pack)} bytes")
    print(f"sha256 {hashlib.sha256(pack).hexdigest()}")
    for name, data in sections:
        print(f"  {name}: {len(data)} bytes "
              f"sha256 {hashlib.sha256(data).hexdigest()}")
    # offsets header (no weights)
    lines = [
        "/* Generated by tools/voice/make_kokoro_pack.py - offsets",
        " * only, no weights. Do not edit by hand. */",
        "#ifndef NOEMA_KOKORO_WEIGHTS_H",
        "#define NOEMA_KOKORO_WEIGHTS_H",
        "static const unsigned kokoro_mod_floats[6] = {",
        "    " + ", ".join(f"{c}u" for c in counts) + "};",
    ] + header + ["#endif"]
    os.makedirs(os.path.dirname(HEADER), exist_ok=True)
    with open(HEADER, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"header {HEADER}: {len(header)} tensor offsets, "
          f"total floats {sum(counts)}")


if __name__ == "__main__":
    main()
