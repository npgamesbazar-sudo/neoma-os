#!/usr/bin/env python3
"""Train Noema's tiny local language model and export it quantized.

No torch on this machine, so this file carries a small reverse-mode
autograd over numpy plus a decoder-only transformer (token+position
embeddings, multi-head causal attention, ReLU feed-forward, tied output
head). The trained weights are quantized per output channel to int8 and
written in the .noem format the in-OS inference engine (user/ai_service.c)
loads. The corpus is the project documentation plus models/corpus.txt:
a small, honest, char-level model of Noema's own domain.
"""
import argparse, gc, json, math, os, pickle, re, struct, sys, time
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = "\n abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;!?'-()/%\"=<>+*#@_"
STOI = {c: i for i, c in enumerate(VOCAB)}

# ---------------- tiny autograd ----------------
class T:
    __slots__ = ("data", "grad", "_bw", "_prev")
    def __init__(self, data, prev=(), bw=None):
        self.data = data
        self.grad = None          # lazy: allocated on first accumulation
        self._prev = prev
        self._bw = bw or (lambda: None)
    @property
    def shape(self): return self.data.shape
    def backward(self):
        topo, seen = [], set()
        def build(t):
            if id(t) in seen: return
            seen.add(id(t))
            for p in t._prev: build(p)
            topo.append(t)
        build(self)
        self.grad = np.ones_like(self.data)
        for t in reversed(topo):
            t._bw()

def accum(t, g):
    if t.grad is None:
        t.grad = np.array(g, dtype=np.float32, copy=True)
    else:
        t.grad += g

def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)

def add(a, b):
    out = T(a.data + b.data, (a, b))
    def bw():
        accum(a, _unbroadcast(out.grad, a.shape))
        accum(b, _unbroadcast(out.grad, b.shape))
    out._bw = bw
    return out

def mul(a, b):
    out = T(a.data * b.data, (a, b))
    def bw():
        accum(a, _unbroadcast(out.grad * b.data, a.shape))
        accum(b, _unbroadcast(out.grad * a.data, b.shape))
    out._bw = bw
    return out

def matmul(a, b):
    # (B,T,D) @ (D,F) flattens to a single 2D BLAS call
    if a.data.ndim == 3 and b.data.ndim == 2:
        B, Tm, D = a.data.shape
        a2 = a.data.reshape(B * Tm, D)
        out = T((a2 @ b.data).reshape(B, Tm, b.data.shape[1]), (a, b))
        def bw():
            g2 = out.grad.reshape(B * Tm, b.data.shape[1])
            accum(a, (g2 @ b.data.T).reshape(a.shape))
            accum(b, a2.T @ g2)
        out._bw = bw
        return out
    out = T(np.matmul(a.data, b.data), (a, b))
    def bw():
        accum(a, np.matmul(out.grad, np.swapaxes(b.data, -1, -2)))
        gb = np.matmul(np.swapaxes(a.data, -1, -2), out.grad)
        accum(b, _unbroadcast(gb, b.shape))
    out._bw = bw
    return out

def transpose(a, axes):
    out = T(np.transpose(a.data, axes), (a,))
    inv = np.argsort(axes)
    out._bw = lambda: accum(a, np.transpose(out.grad, inv))
    return out

def reshape(a, shape):
    out = T(a.data.reshape(shape), (a,))
    out._bw = lambda: accum(a, out.grad.reshape(a.shape))
    return out

def relu(a):
    mask = a.data > 0
    out = T(a.data * mask, (a,))
    out._bw = lambda: accum(a, out.grad * mask)
    return out

def scale(a, s):
    out = T(a.data * s, (a,))
    out._bw = lambda: accum(a, out.grad * s)
    return out

def embed(weight, ids):
    out = T(weight.data[ids], (weight,))
    def bw():
        if weight.grad is None:
            weight.grad = np.zeros_like(weight.data)
        np.add.at(weight.grad, ids, out.grad)
    out._bw = bw
    return out

def layernorm(x, w, b, eps=1e-5):
    mu = x.data.mean(axis=-1, keepdims=True)
    xc = x.data - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = xc * inv
    out = T(xhat * w.data + b.data, (x, w, b))
    def bw():
        g = out.grad
        accum(w, (g * xhat).sum(axis=tuple(range(g.ndim - 1))))
        accum(b, g.sum(axis=tuple(range(g.ndim - 1))))
        dxhat = g * w.data
        d = x.shape[-1]
        dx = inv / d * (d * dxhat - dxhat.sum(axis=-1, keepdims=True)
                        - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True))
        accum(x, dx)
    out._bw = bw
    return out

def softmax(x):
    m = x.data.max(axis=-1, keepdims=True)
    e = np.exp(x.data - m)
    p = e / e.sum(axis=-1, keepdims=True)
    out = T(p, (x,))
    def bw():
        g = out.grad
        accum(x, p * (g - (g * p).sum(axis=-1, keepdims=True)))
    out._bw = bw
    return out

def cross_entropy(logits, targets):
    # logits (N,V), targets (N,)
    n = logits.shape[0]
    m = logits.data.max(axis=-1, keepdims=True)
    e = np.exp(logits.data - m)
    p = e / e.sum(axis=-1, keepdims=True)
    loss = -np.log(p[np.arange(n), targets] + 1e-12).mean()
    out = T(np.array(loss, dtype=np.float32), (logits,))
    def bw():
        g = p.copy()
        g[np.arange(n), targets] -= 1.0
        accum(logits, g / n)
    out._bw = bw
    return out

# ---------------- model ----------------
class Model:
    def __init__(self, cfg, rng):
        self.cfg = cfg
        V, D, L, H, C, F = cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], cfg["ffn"]
        def p(*shape, std=0.02):
            return T((rng.standard_normal(shape) * std).astype(np.float32))
        self.params = {}
        self.params["tok"] = p(V, D)
        self.params["pos"] = p(C, D)
        for i in range(L):
            q = f"l{i}."
            self.params[q+"ln1w"] = T(np.ones(D, np.float32))
            self.params[q+"ln1b"] = T(np.zeros(D, np.float32))
            for n in ("wq", "wk", "wv"):
                self.params[q+n] = p(D, D)
                self.params[q+"b"+n[1]] = T(np.zeros(D, np.float32))
            self.params[q+"wo"] = p(D, D, std=0.02/math.sqrt(2*L))
            self.params[q+"bo"] = T(np.zeros(D, np.float32))
            self.params[q+"ln2w"] = T(np.ones(D, np.float32))
            self.params[q+"ln2b"] = T(np.zeros(D, np.float32))
            self.params[q+"w1"] = p(D, F)
            self.params[q+"b1"] = T(np.zeros(F, np.float32))
            self.params[q+"w2"] = p(F, D, std=0.02/math.sqrt(2*L))
            self.params[q+"b2"] = T(np.zeros(D, np.float32))
        self.params["lnfw"] = T(np.ones(D, np.float32))
        self.params["lnfb"] = T(np.zeros(D, np.float32))

    def forward(self, ids):
        cfg = self.cfg
        B, Tm = ids.shape
        D, H = cfg["d"], cfg["heads"]
        Dh = D // H
        P = self.params
        pos = P["pos"]
        pos_slice = T(pos.data[:Tm].copy(), (pos,))
        def _bw(pos_slice=pos_slice, pos=pos, Tm=Tm):
            accum(pos, np.pad(pos_slice.grad, ((0, pos.data.shape[0]-Tm), (0, 0))))
        pos_slice._bw = _bw
        x = add(embed(P["tok"], ids), reshape(pos_slice, (1, Tm, D)))
        if getattr(self, "_mask_tm", None) != Tm:
            self._mask = np.triu(np.full((Tm, Tm), -1e9, np.float32), k=1)
            self._mask_tm = Tm
        mask = self._mask
        for i in range(cfg["layers"]):
            q = f"l{i}."
            h = layernorm(x, P[q+"ln1w"], P[q+"ln1b"])
            def proj(name, bias):
                y = add(matmul(h, P[q+name]), P[q+bias])
                y = reshape(y, (B, Tm, H, Dh))
                return transpose(y, (0, 2, 1, 3))
            qq, kk, vv = proj("wq", "bq"), proj("wk", "bk"), proj("wv", "bv")
            att = matmul(qq, transpose(kk, (0, 1, 3, 2)))
            att = scale(att, 1.0 / math.sqrt(Dh))
            att = add(att, T(mask[None, None, :, :]))
            att = softmax(att)
            y = matmul(att, vv)
            y = reshape(transpose(y, (0, 2, 1, 3)), (B, Tm, D))
            x = add(x, add(matmul(y, P[q+"wo"]), P[q+"bo"]))
            h = layernorm(x, P[q+"ln2w"], P[q+"ln2b"])
            h = relu(add(matmul(h, P[q+"w1"]), P[q+"b1"]))
            x = add(x, add(matmul(h, P[q+"w2"]), P[q+"b2"]))
        x = layernorm(x, P["lnfw"], P["lnfb"])
        logits = matmul(x, transpose(P["tok"], (1, 0)))
        return logits

    def param_count(self):
        return sum(p.data.size for p in self.params.values())

def load_corpus_text():
    parts = []
    for rel in ("models/corpus.txt", "README.md", "docs/ARCHITECTURE.md",
                "sdk/README.md", "docs/ROADMAP.md"):
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            parts.append(open(path, encoding="utf-8", errors="ignore").read())
    text = "\n".join(parts)
    # weight the curated corpus by repeating it
    return (parts[0] + "\n") * 6 + text

def load_corpus():
    text = load_corpus_text()
    return np.array([STOI.get(c, STOI[" "]) for c in text], dtype=np.int64)

# ---------------- BPE tokenizer (byte fallback) ----------------
PRETOKEN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")

def train_bpe(text, num_merges):
    """Word-level BPE over pretokens; base vocab is all 256 bytes."""
    counts = Counter(PRETOKEN.findall(text))
    words = {w: (list(w.encode("utf-8")), c) for w, c in counts.items()}
    merges = []
    for i in range(num_merges):
        pairs = Counter()
        for ids, c in words.values():
            for a, b in zip(ids, ids[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best, best_count = pairs.most_common(1)[0]
        if best_count < 2:
            break
        new_id = 256 + len(merges)
        merges.append(best)
        for w, (ids, c) in list(words.items()):
            if len(ids) < 2:
                continue
            out, j = [], 0
            while j < len(ids):
                if j < len(ids) - 1 and (ids[j], ids[j + 1]) == best:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(ids[j])
                    j += 1
            words[w] = (out, c)
        if (i + 1) % 128 == 0:
            print(f"bpe merges {i + 1}/{num_merges}", flush=True)
    return merges

def encode_bpe(text, merges, cache=None):
    ranks = {pair: i for i, pair in enumerate(merges)}
    out = []
    for piece in PRETOKEN.findall(text):
        if cache is not None and piece in cache:
            out.extend(cache[piece])
            continue
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i < 0:
                break
            ids = (ids[:best_i] + [256 + best_rank] + ids[best_i + 2:])
        if cache is not None:
            cache[piece] = ids
        out.extend(ids)
    return out

def decode_bpe(ids, merges):
    table = {i: bytes([i]) for i in range(256)}
    for i, (a, b) in enumerate(merges):
        table[256 + i] = table[a] + table[b]
    return b"".join(table[i] for i in ids).decode("utf-8", errors="replace")

def generate(model, prompt, n=160, temp=0.7, rng=None, merges=None):
    cfg = model.cfg
    if merges is not None:
        ids = encode_bpe(prompt, merges)
    else:
        ids = [STOI.get(c, STOI[" "]) for c in prompt]
    out = []
    for _ in range(n):
        window = ids[-cfg["ctx"]:]
        logits = model.forward(np.array([window])).data[0, -1]
        if temp <= 0:
            nxt = int(np.argmax(logits))
        else:
            z = logits / temp
            z = z - z.max()
            p = np.exp(z); p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
        ids.append(nxt)
        out.append(nxt)
    if merges is not None:
        return decode_bpe(out, merges)
    return "".join(VOCAB[i] for i in out)

# ---------------- export ----------------
def quantize(w):
    # per output channel (columns): scale[j] = max|w[:,j]| / 127
    scale = np.maximum(np.abs(w).max(axis=0) / 127.0, 1e-12).astype(np.float32)
    q = np.clip(np.round(w / scale[None, :]), -127, 127).astype(np.int8)
    return q, scale

def fnv1a(data):
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h

def export(model, path, merges=None):
    cfg = model.cfg
    P = {k: v.data for k, v in model.params.items()}
    payload = bytearray()
    def qmat(w):
        # stored transposed [out][in], one scale per output row, so the
        # in-OS matvec walks contiguous int8 rows
        wt = w.T
        s = np.maximum(np.abs(wt).max(axis=1) / 127.0, 1e-12).astype(np.float32)
        q = np.clip(np.round(wt / s[:, None]), -127, 127).astype(np.int8)
        payload.extend(q.tobytes())
        payload.extend(s.astype("<f4").tobytes())
    def fvec(v):
        payload.extend(v.astype("<f4").tobytes())
    # embeddings quantized per row instead: transpose trick
    def qrows(w):
        q, s = quantize(w.T)
        payload.extend(q.T.copy().tobytes())
        payload.extend(s.astype("<f4").tobytes())
    qrows(P["tok"])
    qrows(P["pos"])
    for i in range(cfg["layers"]):
        q = f"l{i}."
        fvec(P[q+"ln1w"]); fvec(P[q+"ln1b"])
        qmat(P[q+"wq"]); fvec(P[q+"bq"])
        qmat(P[q+"wk"]); fvec(P[q+"bk"])
        qmat(P[q+"wv"]); fvec(P[q+"bv"])
        qmat(P[q+"wo"]); fvec(P[q+"bo"])
        fvec(P[q+"ln2w"]); fvec(P[q+"ln2b"])
        qmat(P[q+"w1"]); fvec(P[q+"b1"])
        qmat(P[q+"w2"]); fvec(P[q+"b2"])
    fvec(P["lnfw"]); fvec(P["lnfb"])
    if merges is not None:
        merge_bytes = b"".join(struct.pack("<HH", a, b) for a, b in merges)
        body = merge_bytes + bytes(payload)
        header = struct.pack("<4s8I", b"NOEM", 2, cfg["vocab"], cfg["d"],
                             cfg["layers"], cfg["heads"], cfg["ctx"],
                             cfg["ffn"], model.param_count())
        header += struct.pack("<III", fnv1a(body), 1, len(merges))
        header = header.ljust(64, b"\0")
        with open(path, "wb") as f:
            f.write(header + body)
    else:
        header = struct.pack("<4s8I", b"NOEM", 1, cfg["vocab"], cfg["d"],
                             cfg["layers"], cfg["heads"], cfg["ctx"],
                             cfg["ffn"], model.param_count())
        header += struct.pack("<I", fnv1a(bytes(payload)))
        header = header.ljust(64, b"\0")
        vocab_bytes = VOCAB.encode().ljust(128, b"\0")
        with open(path, "wb") as f:
            f.write(header + vocab_bytes + bytes(payload))
    return os.path.getsize(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="noema-tiny")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=96)
    ap.add_argument("--ffn", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bpe", type=int, default=0,
                    help="number of BPE merges (0 = char tokenizer)")
    ap.add_argument("--init", default=None,
                    help="npz of float weights to continue training from")
    ap.add_argument("--merges-from", default=None,
                    help=".noem file whose BPE merges to reuse")
    ap.add_argument("--checkpoint-every", type=int, default=100,
                    help="save resumable checkpoint every N steps (0=off)")
    ap.add_argument("--resume", action="store_true",
                    help="resume from models/checkpoints/<name>/latest.npz")
    ap.add_argument("--no-sample", action="store_true",
                    help="skip end-of-training sample generation")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    merges = None
    if args.bpe > 0:
        text = load_corpus_text()
        if args.merges_from:
            raw = open(args.merges_from, "rb").read()
            count = struct.unpack_from("<I", raw, 44)[0]
            merges = [struct.unpack_from("<HH", raw, 64 + i * 4)
                      for i in range(count)]
            print(f"reusing {count} merges from {args.merges_from}")
        else:
            merges = train_bpe(text, args.bpe)
        data = np.array(encode_bpe(text, merges, cache={}), dtype=np.int64)
        vocab = 256 + len(merges)
        probe = "Hello, Noema! Cells + IPC = 42. \x00\xff bytes"
        assert decode_bpe(encode_bpe(probe, merges), merges) == probe
        print(f"bpe vocab {vocab} ({len(merges)} merges), "
              f"round-trip ok")
    else:
        data = load_corpus()
        vocab = len(VOCAB)
    cfg = dict(vocab=vocab, d=args.d, layers=args.layers,
               heads=args.heads, ctx=args.ctx, ffn=args.ffn)
    print(f"corpus {len(data)} tokens, vocab {vocab}, cfg {cfg}")
    model = Model(cfg, rng)
    if args.init:
        saved = np.load(args.init)
        for k in model.params:
            model.params[k].data = saved[k].astype(np.float32)
        print(f"initialized from {args.init}")
    print(f"params {model.param_count()}")
    params = list(model.params.values())
    param_names = list(model.params.keys())
    m_adam = [np.zeros_like(p.data) for p in params]
    v_adam = [np.zeros_like(p.data) for p in params]
    ckpt_dir = os.path.join(ROOT, "models", "checkpoints", args.name)
    start_step = 1
    if args.resume:
        ckpt_path = os.path.join(ckpt_dir, "latest.npz")
        saved = np.load(ckpt_path, allow_pickle=False)
        saved_cfg = json.loads(str(saved["cfg_json"]))
        if saved_cfg != cfg:
            raise SystemExit(f"checkpoint cfg {saved_cfg} != requested {cfg}")
        for name in param_names:
            model.params[name].data = saved["w:" + name].astype(np.float32)
        m_adam = [saved["m:" + n].astype(np.float32) for n in param_names]
        v_adam = [saved["v:" + n].astype(np.float32) for n in param_names]
        start_step = int(saved["step"]) + 1
        rng.bit_generator.state = pickle.loads(bytes(saved["rng_state"]))
        print(f"resumed from {ckpt_path} at step {start_step}")
    def save_checkpoint(step):
        os.makedirs(ckpt_dir, exist_ok=True)
        payload = {"cfg_json": json.dumps(cfg), "step": step,
                   "rng_state": np.frombuffer(
                       pickle.dumps(rng.bit_generator.state), dtype=np.uint8)}
        for name in param_names:
            payload["w:" + name] = model.params[name].data
        for i, name in enumerate(param_names):
            payload["m:" + name] = m_adam[i]
            payload["v:" + name] = v_adam[i]
        tmp = os.path.join(ckpt_dir, "latest.tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, os.path.join(ckpt_dir, "latest.npz"))
        print(f"checkpoint saved at step {step} -> {ckpt_dir}/latest.npz",
              flush=True)
    t0 = time.time()
    split = int(len(data) * 0.9)
    train_data, val_data = data[:split], data[split:]
    print(f"train {len(train_data)} tokens, validation {len(val_data)}")
    def val_loss():
        losses = []
        for _ in range(4):
            starts = rng.integers(0, len(val_data) - args.ctx - 1, size=4)
            xb = np.stack([val_data[s:s+args.ctx] for s in starts])
            yb = np.stack([val_data[s+1:s+args.ctx+1] for s in starts])
            logits = model.forward(xb)
            losses.append(float(cross_entropy(
                reshape(logits, (-1, cfg["vocab"])), yb.reshape(-1)).data))
        return sum(losses) / len(losses)
    for step in range(start_step, args.steps + 1):
        starts = rng.integers(0, len(train_data) - args.ctx - 1,
                              size=args.batch)
        data = train_data
        xb = np.stack([data[s:s+args.ctx] for s in starts])
        yb = np.stack([data[s+1:s+args.ctx+1] for s in starts])
        logits = model.forward(xb)
        loss = cross_entropy(reshape(logits, (-1, cfg["vocab"])), yb.reshape(-1))
        for p in params:
            p.grad = None
        loss.backward()
        # grad clip
        for p in params:
            if p.grad is None:
                p.grad = np.zeros_like(p.data)
        norm = math.sqrt(sum(float((p.grad**2).sum()) for p in params))
        if norm > 1.0:
            for p in params:
                p.grad *= 1.0 / norm
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for i, p in enumerate(params):
            m_adam[i] = 0.9 * m_adam[i] + 0.1 * p.grad
            v_adam[i] = 0.999 * v_adam[i] + 0.001 * p.grad**2
            mh = m_adam[i] / (1 - 0.9**step)
            vh = v_adam[i] / (1 - 0.999**step)
            p.data -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        if step % 100 == 0 or step == start_step:
            print(f"step {step}/{args.steps} loss {float(loss.data):.3f} "
                  f"val {val_loss():.3f} ({time.time()-t0:.0f}s)",
                  flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_checkpoint(step)
            # autograd graphs form reference cycles holding numpy
            # arrays; collect explicitly or RSS grows until OOM
            del logits, loss
            gc.collect()
    if not args.no_sample:
        print("--- sample (temp 0.7) ---")
        print("Noema is" + generate(model, "Noema is", 200, 0.7, rng, merges))
        print("--- sample (greedy) ---")
        print("User: What is a cell?\nNoema:" +
              generate(model, "User: What is a cell?\nNoema:", 160, 0.0,
                       rng, merges))
    os.makedirs(ckpt_dir, exist_ok=True)
    np.savez(os.path.join(ckpt_dir, "final-floats.npz"),
             **{k: v.data for k, v in model.params.items()})
    save_checkpoint(args.steps)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    path = os.path.join(ROOT, "models", args.name + ".noem")
    size = export(model, path, merges)
    print(f"exported {path}: {size} bytes, {model.param_count()} params int8")
    manifest = os.path.join(ROOT, "models", args.name + ".manifest")
    with open(manifest, "w") as f:
        f.write(f"name={args.name}\nversion=1.0\n")
        desc = ("BPE transformer trained on the Noema corpus" if merges
                else "Tiny char transformer trained on the Noema corpus")
        f.write(f"description={desc}\n")
        f.write(f"file={args.name}.noem\nparams={model.param_count()}\n")
        f.write(f"context={args.ctx}\nvocab={vocab}\n")
        f.write(f"tokenizer={'bpe' if merges else 'char'}\n")
        f.write(f"d_model={args.d}\nlayers={args.layers}\nheads={args.heads}\n")
        f.write(f"memory_kb={size//1024 + 512}\n")

if __name__ == "__main__":
    main()
