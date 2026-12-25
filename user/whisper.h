/* Noema v1.7 ASR engine: Whisper-tiny.en inference, single-header
 * freestanding C for a ring-3 SSE cell (i686, no libc/libm).
 *
 * Weights arrive as one read-only "NOEMVOIC" v1 pack blob (see
 * docs/VOICE_ASR.md; built by tools/voice/convert_whisper.py from
 * openai/whisper-tiny.en, MIT). All mutable state lives in a caller
 * arena (whisper_arena_needed() bytes, 64 MiB); no malloc, no libc,
 * no math.h. All symbols are whisper_/w_ prefixed so this header can
 * be included alongside user/packrt.h without collisions.
 *
 * Model: d_model 384, 4 encoder + 4 decoder layers, 6 heads, mel 80,
 * vocab 51864 (english-only layout: <|endoftext|>=50256,
 * <|startoftranscript|>=50257, <|notimestamps|>=50362; the .en
 * prompt is [sot, notimestamps] per config forced_decoder_ids --
 * there are no <|en|>/<|transcribe|> prompt tokens in this layout).
 * Greedy decode, config suppress_tokens honoured, deterministic.
 * English only; Nepali is not supported by this model.
 *
 * API:
 *   unsigned whisper_arena_needed(void);
 *   int whisper_init(Whisper **out, const void *pack,
 *                    unsigned pack_len, void *arena, unsigned arena_len);
 *   int whisper_transcribe(Whisper *w, const float *samples16k,
 *                          unsigned n_samples,
 *                          char *out_text, unsigned out_cap);
 *   int whisper_transcribe_ex(..., unsigned flags); // WHISPER_F_PAD30
 *   const int *whisper_last_token_ids(Whisper *w, int *n_out);
 * samples16k: mono float PCM at 16 kHz, nominal [-1,1] (clamped,
 * NaN treated as 0). Max 480000 samples (30 s); longer input is
 * rejected (WHISPER_ERR_TOO_LONG) for the caller to chunk.
 * out_text: NUL-terminated UTF-8, leading space stripped.
 * Returns WHISPER_OK (0) or a negative WHISPER_ERR_* code. */
#ifndef NOEMA_WHISPER_H
#define NOEMA_WHISPER_H

#define WHISPER_OK            0
#define WHISPER_ERR_ARG      (-1)
#define WHISPER_ERR_PACK     (-2)  /* magic/version/header */
#define WHISPER_ERR_CONFIG   (-3)  /* not the tiny.en configuration */
#define WHISPER_ERR_CRC      (-4)  /* tensor CRC32 mismatch */
#define WHISPER_ERR_TENSOR   (-5)  /* directory/shape/overlap */
#define WHISPER_ERR_TOK      (-6)  /* tokenizer section */
#define WHISPER_ERR_ARENA    (-7)
#define WHISPER_ERR_AUDIO    (-8)  /* too short / empty */
#define WHISPER_ERR_TOO_LONG (-9)  /* > 30 s */
#define WHISPER_ERR_OUTPUT   (-10) /* out_cap too small (text truncated) */

#define WHISPER_F_PAD30 1u  /* pad log-mel to 3000 frames (30 s) with
                               silence level before the encoder, as
                               upstream Whisper does; default off:
                               variable-length encoder input */

typedef unsigned char w_u8;
typedef unsigned int w_u32;
typedef unsigned long long w_u64;
typedef signed char w_i8;

#define W_D 384
#define W_FFN 1536
#define W_HEADS 6
#define W_HDIM 64
#define W_MEL 80
#define W_VOCAB 51864
#define W_SRC_POS 1500
#define W_TGT_POS 448
#define W_FRAMES 3000
#define W_SOT 50257
#define W_EOT 50256
#define W_NOTS 50362
#define W_MAX_TENSORS 256
#define W_ARENA_BYTES (64u * 1024u * 1024u)  /* 61.8 MiB carved */

typedef struct {
    char name[32];
    w_u32 dims[4];
    int ndims, dtype;             /* 0=Q8_0 1=F32 2=Q4_0 */
    const w_u8 *data;
    w_u64 len;
} w_tensor;

typedef struct {
    const w_tensor *q_w, *q_b, *k_w, *v_w, *v_b, *o_w, *o_b;
    const w_tensor *ln1_w, *ln1_b;          /* pre self-attn */
    const w_tensor *x_q_w, *x_q_b, *x_k_w, *x_v_w, *x_v_b;
    const w_tensor *x_o_w, *x_o_b;
    const w_tensor *ln2_w, *ln2_b;          /* pre cross-attn (dec) */
    const w_tensor *fc1_w, *fc1_b, *fc2_w, *fc2_b;
    const w_tensor *ln3_w, *ln3_b;          /* pre MLP */
} w_layer;

typedef struct Whisper {
    const w_u8 *pack;
    w_u32 pack_len;
    w_tensor tensors[W_MAX_TENSORS];
    int n_tensors;
    const w_u32 *tok_offsets;
    const w_u8 *tok_blob;
    const w_u32 *suppress;
    int n_suppress;
    w_u32 crc_table[256];
    const w_tensor *mel_fb, *hann, *dft_cos, *dft_sin;
    const w_tensor *conv1_w, *conv1_b, *conv2_w, *conv2_b;
    const w_tensor *enc_pos, *enc_ln_w, *enc_ln_b;
    const w_tensor *tok_emb, *dec_pos, *dec_ln_w, *dec_ln_b;
    w_layer enc[4], dec[4];
    /* arena buffers (sized for 30 s / 1500 encoder positions) */
    float *mel;        /* [3000][80]   */
    float *win;        /* [3000][400] windowed frames, then conv1 out */
    float *re, *im;    /* [3000][201] DFT power / imag */
    float *col;        /* [1500][1152] conv im2col */
    float *x, *xn, *q, *k, *v, *att;  /* [1500][384] each */
    float *mlp;        /* [1500][1536] */
    float *cross_k, *cross_v;         /* [4][1500][384] */
    float *self_k, *self_v;           /* [4][448][384] */
    float *logits;     /* [51864] */
    float *scores;     /* [1500] */
    float *wblock;     /* [16][1536] dequantized weight rows */
    float *dec_x, *dec_xn, *dec_q, *dec_att, *dec_mlp;
    int t_enc;
    int last_ids[W_TGT_POS];
    int last_n_ids;
} Whisper;

/* ---- own memory/math (no libc/libm in ring 3) ---- */
static void *w_memcpy(void *d, const void *s, unsigned n) {
    w_u8 *dd = (w_u8 *)d; const w_u8 *ss = (const w_u8 *)s;
    for (unsigned i = 0; i < n; i++) dd[i] = ss[i];
    return d;
}
static void *w_memset(void *d, int v, unsigned n) {
    w_u8 *dd = (w_u8 *)d;
    for (unsigned i = 0; i < n; i++) dd[i] = (w_u8)v;
    return d;
}
static int w_memcmp(const void *a, const void *b, unsigned n) {
    const w_u8 *x = (const w_u8 *)a, *y = (const w_u8 *)b;
    for (unsigned i = 0; i < n; i++)
        if (x[i] != y[i]) return x[i] - y[i];
    return 0;
}
static unsigned w_strlen(const char *s) {
    unsigned n = 0; while (s[n]) n++; return n;
}
static float w_fabsf(float x) { return x < 0 ? -x : x; }
static float w_sqrtf(float x) {
#if defined(__i386__) || defined(__x86_64__)
    float r; __asm__("sqrtss %1,%0" : "=x"(r) : "x"(x)); return r;
#else
    if (!(x > 0)) return 0;
    union { w_u32 u; float f; } v; v.f = x;
    v.u = (v.u >> 1) + 0x1FC00000u;
    float y = v.f;
    for (int i = 0; i < 4; i++) y = 0.5f * (y + x / y);
    return y;
#endif
}
static float w_expf(float x) {
    if (x < -30.0f) return 0.0f;
    if (x > 30.0f) x = 30.0f;
    float kf = x * 1.4426950408889634f;
    int k = (int)(kf + (kf >= 0 ? 0.5f : -0.5f));
    float r = x - (float)k * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.008333334f +
              r * (0.0013888889f + r * 0.0001984127f))))));
    union { w_u32 u; float f; } v;
    v.u = (w_u32)(k + 127) << 23;
    return p * v.f;
}
static float w_logf(float x) {  /* x > 0 */
    union { w_u32 u; float f; } v; v.f = x;
    int e = (int)((v.u >> 23) & 0xFF) - 127;
    v.u = (v.u & 0x7FFFFFu) | 0x3F800000u;
    float m = v.f;
    float t = (m - 1.0f) / (m + 1.0f), t2 = t * t;
    float s = t * (1.0f + t2 * (0.33333333f + t2 * (0.2f +
              t2 * (0.14285714f + t2 * 0.11111111f))));
    return (float)e * 0.6931471805599453f + 2.0f * s;
}
static float w_erf(float x) {   /* Abramowitz-Stegun 7.1.26 */
    float sign = x < 0 ? -1.0f : 1.0f;
    float ax = w_fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    /* P = a1 t + a2 t^2 + a3 t^3 + a4 t^4 + a5 t^5 (Horner) */
    float y = t * (0.254829592f + t * (-0.284496736f +
              t * (1.421413741f + t * (-1.453152027f +
              t * 1.061405429f))));
    return sign * (1.0f - y * w_expf(-ax * ax));
}
static float w_gelu(float x) {
    return 0.5f * x * (1.0f + w_erf(x * 0.7071067811865476f));
}

/* ---- little-endian readers / f16 (packrt.h conventions) ---- */
static w_u32 w_rd32(const w_u8 *p) { w_u32 v; w_memcpy(&v, p, 4); return v; }
static w_u64 w_rd64(const w_u8 *p) { w_u64 v; w_memcpy(&v, p, 8); return v; }
static float w_f16_to_f32(unsigned h) {
    w_u32 sign = (w_u32)(h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1F;
    if (exp != 0 && exp != 31) {
        w_u32 bits = sign | ((w_u32)(exp + 112) << 23) |
                     ((w_u32)(h & 0x3FF) << 13);
        float f; w_memcpy(&f, &bits, 4); return f;
    }
    w_u32 frac = h & 0x3FF, bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = 1;
            while (!(frac & 0x400)) { frac <<= 1; exp--; }
            frac &= 0x3FF;
            bits = sign | ((w_u32)(exp + 112) << 23) | (frac << 13);
        }
    } else bits = sign | 0x7F800000u | (frac << 13);
    float f; w_memcpy(&f, &bits, 4); return f;
}

/* ---- pack validation (overflow-safe, packrt.h hardening style) ---- */
static int w_range_ok(w_u64 off, w_u64 len, w_u64 size) {
    return off <= size && len <= size - off;
}
static int w_overlap(w_u64 a_off, w_u64 a_len, w_u64 b_off, w_u64 b_len) {
    if (!a_len || !b_len) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}
static const w_tensor *w_find(const Whisper *w, const char *name) {
    for (int i = 0; i < w->n_tensors; i++) {
        const char *a = w->tensors[i].name, *b = name;
        while (*a && *a == *b) { a++; b++; }
        if (*a == *b) return &w->tensors[i];
    }
    return 0;
}
static const w_tensor *w_expect(const Whisper *w, const char *name,
                                int rows, int cols, int dtype) {
    const w_tensor *t = w_find(w, name);
    if (!t || t->dtype != dtype) return 0;
    if (cols > 0) {
        if (t->ndims != 2 || (int)t->dims[0] != rows ||
            (int)t->dims[1] != cols) return 0;
    } else {
        if (t->ndims != 1 || (int)t->dims[0] != rows) return 0;
    }
    return t;
}
/* build "enc.l3.attn.q.w" style names without libc */
static void w_name(char *buf, const char *pre, int layer, const char *suf) {
    int i = 0;
    while (pre[i]) { buf[i] = pre[i]; i++; }
    buf[i++] = 'l'; buf[i++] = (char)('0' + layer); buf[i++] = '.';
    int j = 0;
    while (suf[j]) buf[i++] = suf[j++];
    buf[i] = 0;
}
#define W_REQ(ptr, expr) do { (ptr) = (expr); if (!(ptr)) return WHISPER_ERR_TENSOR; } while (0)
static int w_resolve_layer(const Whisper *w, w_layer *L,
                           const char *pre, int layer, int cross) {
    char n[32];
    w_name(n, pre, layer, "attn.q.w"); W_REQ(L->q_w, w_expect(w, n, W_D, W_D, 0));
    w_name(n, pre, layer, "attn.q.b"); W_REQ(L->q_b, w_expect(w, n, W_D, 0, 1));
    w_name(n, pre, layer, "attn.k.w"); W_REQ(L->k_w, w_expect(w, n, W_D, W_D, 0));
    w_name(n, pre, layer, "attn.v.w"); W_REQ(L->v_w, w_expect(w, n, W_D, W_D, 0));
    w_name(n, pre, layer, "attn.v.b"); W_REQ(L->v_b, w_expect(w, n, W_D, 0, 1));
    w_name(n, pre, layer, "attn.o.w"); W_REQ(L->o_w, w_expect(w, n, W_D, W_D, 0));
    w_name(n, pre, layer, "attn.o.b"); W_REQ(L->o_b, w_expect(w, n, W_D, 0, 1));
    w_name(n, pre, layer, "ln1.w");    W_REQ(L->ln1_w, w_expect(w, n, W_D, 0, 1));
    w_name(n, pre, layer, "ln1.b");    W_REQ(L->ln1_b, w_expect(w, n, W_D, 0, 1));
    if (cross) {
        w_name(n, pre, layer, "xattn.q.w"); W_REQ(L->x_q_w, w_expect(w, n, W_D, W_D, 0));
        w_name(n, pre, layer, "xattn.q.b"); W_REQ(L->x_q_b, w_expect(w, n, W_D, 0, 1));
        w_name(n, pre, layer, "xattn.k.w"); W_REQ(L->x_k_w, w_expect(w, n, W_D, W_D, 0));
        w_name(n, pre, layer, "xattn.v.w"); W_REQ(L->x_v_w, w_expect(w, n, W_D, W_D, 0));
        w_name(n, pre, layer, "xattn.v.b"); W_REQ(L->x_v_b, w_expect(w, n, W_D, 0, 1));
        w_name(n, pre, layer, "xattn.o.w"); W_REQ(L->x_o_w, w_expect(w, n, W_D, W_D, 0));
        w_name(n, pre, layer, "xattn.o.b"); W_REQ(L->x_o_b, w_expect(w, n, W_D, 0, 1));
        w_name(n, pre, layer, "ln2.w");     W_REQ(L->ln2_w, w_expect(w, n, W_D, 0, 1));
        w_name(n, pre, layer, "ln2.b");     W_REQ(L->ln2_b, w_expect(w, n, W_D, 0, 1));
    }
    w_name(n, pre, layer, "fc1.w"); W_REQ(L->fc1_w, w_expect(w, n, W_FFN, W_D, 0));
    w_name(n, pre, layer, "fc1.b"); W_REQ(L->fc1_b, w_expect(w, n, W_FFN, 0, 1));
    w_name(n, pre, layer, "fc2.w"); W_REQ(L->fc2_w, w_expect(w, n, W_D, W_FFN, 0));
    w_name(n, pre, layer, "fc2.b"); W_REQ(L->fc2_b, w_expect(w, n, W_D, 0, 1));
    w_name(n, pre, layer, "ln3.w"); W_REQ(L->ln3_w, w_expect(w, n, W_D, 0, 1));
    w_name(n, pre, layer, "ln3.b"); W_REQ(L->ln3_b, w_expect(w, n, W_D, 0, 1));
    return WHISPER_OK;
}

static __attribute__((unused)) unsigned whisper_arena_needed(void) { return W_ARENA_BYTES; }

static __attribute__((unused)) int whisper_init(Whisper **out, const void *pack,
                        unsigned pack_len, void *arena, unsigned arena_len) {
    if (!out || !pack || !arena) return WHISPER_ERR_ARG;
    *out = 0;
    if (arena_len < W_ARENA_BYTES) return WHISPER_ERR_ARENA;
    /* align arena base to 16 (arena_len has slack for this) */
    w_u64 base = (w_u64)(unsigned long)arena;
    unsigned char *mem = (unsigned char *)(unsigned long)
        ((base + 15) & ~(w_u64)15);
    Whisper *w = (Whisper *)mem;
    unsigned off = (unsigned)sizeof(Whisper);
    w_memset(w, 0, sizeof *w);
#define W_CARVE(ptr, floats) do { \
        off = (off + 15) & ~15u; \
        (ptr) = (float *)(mem + off); \
        off += (unsigned)(floats) * 4u; \
        if (off > W_ARENA_BYTES) return WHISPER_ERR_ARENA; \
    } while (0)
    W_CARVE(w->mel, W_FRAMES * W_MEL);
    W_CARVE(w->win, W_FRAMES * 400);
    W_CARVE(w->re, W_FRAMES * 201);
    W_CARVE(w->im, W_FRAMES * 201);
    W_CARVE(w->col, W_SRC_POS * (W_D * 3));
    W_CARVE(w->x, W_SRC_POS * W_D);
    W_CARVE(w->xn, W_SRC_POS * W_D);
    W_CARVE(w->q, W_SRC_POS * W_D);
    W_CARVE(w->k, W_SRC_POS * W_D);
    W_CARVE(w->v, W_SRC_POS * W_D);
    W_CARVE(w->att, W_SRC_POS * W_D);
    W_CARVE(w->mlp, W_SRC_POS * W_FFN);
    W_CARVE(w->cross_k, 4 * W_SRC_POS * W_D);
    W_CARVE(w->cross_v, 4 * W_SRC_POS * W_D);
    W_CARVE(w->self_k, 4 * W_TGT_POS * W_D);
    W_CARVE(w->self_v, 4 * W_TGT_POS * W_D);
    W_CARVE(w->logits, W_VOCAB);
    W_CARVE(w->scores, W_SRC_POS);
    W_CARVE(w->wblock, 16 * W_FFN);
    W_CARVE(w->dec_x, W_D);
    W_CARVE(w->dec_xn, W_D);
    W_CARVE(w->dec_q, W_D);
    W_CARVE(w->dec_att, W_D);
    W_CARVE(w->dec_mlp, W_FFN);
#undef W_CARVE

    const w_u8 *p = (const w_u8 *)pack;
    w->pack = p;
    w->pack_len = pack_len;
    if (pack_len < 128 || w_memcmp(p, "NOEMVOIC", 8) != 0)
        return WHISPER_ERR_PACK;
    if (w_rd32(p + 8) != 1 || w_rd32(p + 12) != 128 ||
        w_rd32(p + 120) != 0 || w_rd32(p + 124) != 0)
        return WHISPER_ERR_PACK;
    /* exact tiny.en configuration; anything else is refused, never
     * silently run through fixed-size buffers */
    if (w_rd32(p + 16) != W_D || w_rd32(p + 20) != 4 ||
        w_rd32(p + 24) != 4 || w_rd32(p + 28) != W_HEADS ||
        w_rd32(p + 32) != W_FFN || w_rd32(p + 36) != W_MEL ||
        w_rd32(p + 40) != W_VOCAB || w_rd32(p + 44) != W_SRC_POS ||
        w_rd32(p + 48) != W_TGT_POS || w_rd32(p + 52) != W_SOT ||
        w_rd32(p + 56) != W_EOT || w_rd32(p + 60) != W_NOTS ||
        w_rd32(p + 76) != 0)
        return WHISPER_ERR_CONFIG;
    w_u64 dir_off = w_rd64(p + 64);
    w_u32 n_tensors = w_rd32(p + 72);
    w_u64 tok_off = w_rd64(p + 80), tok_len = w_rd64(p + 88);
    w_u64 man_off = w_rd64(p + 96), man_len = w_rd64(p + 104);
    if (n_tensors < 1 || n_tensors > W_MAX_TENSORS)
        return WHISPER_ERR_TENSOR;
    w_u64 dir_len = (w_u64)n_tensors * 80;
    if (dir_off < 128 || tok_off < 128 || tok_off % 4 != 0 ||
        !w_range_ok(dir_off, dir_len, pack_len) ||
        !w_range_ok(tok_off, tok_len, pack_len) ||
        !w_range_ok(man_off, man_len, pack_len) ||
        (man_len && man_off < 128) ||
        w_overlap(dir_off, dir_len, tok_off, tok_len) ||
        w_overlap(dir_off, dir_len, man_off, man_len) ||
        w_overlap(tok_off, tok_len, man_off, man_len))
        return WHISPER_ERR_TENSOR;
    w->n_tensors = (int)n_tensors;
    for (w_u32 i = 0; i < 256; i++) {
        w_u32 c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        w->crc_table[i] = c;
    }
    {
        /* header slots 112/116: CRC32 of tokenizer / manifest
         * sections, so a flipped byte anywhere in the pack is
         * caught (tensor data has per-tensor CRCs) */
        const w_u8 *secs[2] = {p + tok_off, p + man_off};
        w_u64 lens[2] = {tok_len, man_len};
        for (int s2 = 0; s2 < 2; s2++) {
            w_u32 c = 0xFFFFFFFFu;
            for (w_u64 k = 0; k < lens[s2]; k++)
                c = w->crc_table[(c ^ secs[s2][k]) & 0xFF] ^ (c >> 8);
            if ((c ^ 0xFFFFFFFFu) != w_rd32(p + 112 + 4 * s2))
                return WHISPER_ERR_CRC;
        }
    }
    for (w_u32 i = 0; i < n_tensors; i++) {
        const w_u8 *e = p + dir_off + (w_u64)i * 80;
        w_tensor *t = &w->tensors[i];
        w_memcpy(t->name, e, 32);
        t->name[31] = 0;
        unsigned name_len = w_strlen(t->name);
        int name_ok = name_len > 0 && name_len < 32;
        for (unsigned k = 0; k < name_len && name_ok; k++)
            if (t->name[k] < 0x21 || t->name[k] > 0x7E) name_ok = 0;
        for (int d = 0; d < 4; d++) t->dims[d] = w_rd32(e + 32 + 4 * d);
        t->ndims = e[48];
        t->dtype = e[49];
        w_u64 toff = w_rd64(e + 52), tlen = w_rd64(e + 60);
        w_u32 crc = w_rd32(e + 68);
        int pad_ok = e[50] == 0 && e[51] == 0;
        for (int k = 72; k < 80; k++) if (e[k]) pad_ok = 0;
        for (int d = t->ndims; d < 4; d++) if (t->dims[d]) pad_ok = 0;
        if (!name_ok || !pad_ok || t->ndims < 1 || t->ndims > 2 ||
            t->dtype > 2 ||
            toff < 128 || !w_range_ok(toff, tlen, pack_len) ||
            (t->dtype == 1 && toff % 4 != 0) ||
            w_overlap(toff, tlen, dir_off, dir_len) ||
            w_overlap(toff, tlen, tok_off, tok_len) ||
            w_overlap(toff, tlen, man_off, man_len))
            return WHISPER_ERR_TENSOR;
        for (int d = 0; d < t->ndims; d++)
            if (t->dims[d] < 1 || t->dims[d] > W_VOCAB)
                return WHISPER_ERR_TENSOR;
        w_u64 expect;
        if (t->dtype == 1) {
            w_u64 elems = t->dims[0];
            if (t->ndims == 2) elems *= t->dims[1];
            expect = elems * 4;
        } else {
            if (t->ndims != 2 || t->dims[1] % 32 != 0)
                return WHISPER_ERR_TENSOR;
            expect = (w_u64)t->dims[0] * (t->dims[1] / 32) *
                     (t->dtype == 0 ? 34 : 18);
        }
        if (tlen != expect) return WHISPER_ERR_TENSOR;
        for (w_u32 j = 0; j < i; j++) {
            const w_tensor *o = &w->tensors[j];
            if (w_memcmp(o->name, t->name, 32) == 0)
                return WHISPER_ERR_TENSOR;  /* duplicate */
            if (w_overlap(toff, tlen,
                          (w_u64)(o->data - p), o->len))
                return WHISPER_ERR_TENSOR;
        }
        t->data = p + toff;
        t->len = tlen;
        w_u32 c = 0xFFFFFFFFu;
        for (w_u64 k = 0; k < tlen; k++)
            c = w->crc_table[(c ^ t->data[k]) & 0xFF] ^ (c >> 8);
        if ((c ^ 0xFFFFFFFFu) != crc) return WHISPER_ERR_CRC;
    }
    /* tokenizer section: u32 vocab, u32 n_suppress, 2 reserved,
     * (vocab+1) u32 offsets, byte blob, n_suppress u32 ids */
    const w_u8 *tok = p + tok_off;
    if (tok_len < 16 + (w_u64)(W_VOCAB + 1) * 4 ||
        w_rd32(tok) != W_VOCAB || w_rd32(tok + 8) != 0 ||
        w_rd32(tok + 12) != 0)
        return WHISPER_ERR_TOK;
    w_u32 n_suppress = w_rd32(tok + 4);
    if (n_suppress > 1024) return WHISPER_ERR_TOK;
    w->tok_offsets = (const w_u32 *)(tok + 16);
    if (w->tok_offsets[0] != 0) return WHISPER_ERR_TOK;
    for (int i = 0; i < W_VOCAB; i++) {
        w_u32 a = w->tok_offsets[i], b = w->tok_offsets[i + 1];
        if (b < a || b - a > 128) return WHISPER_ERR_TOK;
        if (i < W_EOT && b == a) return WHISPER_ERR_TOK;
    }
    w_u64 blob_len = w->tok_offsets[W_VOCAB];
    w_u64 tok_expect = 16 + (w_u64)(W_VOCAB + 1) * 4 + blob_len +
                       (w_u64)n_suppress * 4;
    if (tok_expect != tok_len) return WHISPER_ERR_TOK;
    w->tok_blob = tok + 16 + (W_VOCAB + 1) * 4;
    w->suppress = (const w_u32 *)(w->tok_blob + blob_len);
    w->n_suppress = (int)n_suppress;
    for (w_u32 i = 0; i < n_suppress; i++)
        if (w->suppress[i] >= W_VOCAB) return WHISPER_ERR_TOK;
    /* resolve every tensor the forward pass reads, exact shape/dtype */
    W_REQ(w->mel_fb, w_expect(w, "mel_fb", W_MEL, 201, 1));
    W_REQ(w->hann, w_expect(w, "hann", 400, 0, 1));
    W_REQ(w->dft_cos, w_expect(w, "dft_cos", 201, 400, 1));
    W_REQ(w->dft_sin, w_expect(w, "dft_sin", 201, 400, 1));
    W_REQ(w->conv1_w, w_expect(w, "enc.conv1.w", W_D, W_MEL * 3, 1));
    W_REQ(w->conv1_b, w_expect(w, "enc.conv1.b", W_D, 0, 1));
    W_REQ(w->conv2_w, w_expect(w, "enc.conv2.w", W_D, W_D * 3, 0));
    W_REQ(w->conv2_b, w_expect(w, "enc.conv2.b", W_D, 0, 1));
    W_REQ(w->enc_pos, w_expect(w, "enc.pos", W_SRC_POS, W_D, 0));
    W_REQ(w->enc_ln_w, w_expect(w, "enc.ln.w", W_D, 0, 1));
    W_REQ(w->enc_ln_b, w_expect(w, "enc.ln.b", W_D, 0, 1));
    W_REQ(w->tok_emb, w_expect(w, "tok_emb", W_VOCAB, W_D, 2));
    W_REQ(w->dec_pos, w_expect(w, "dec.pos", W_TGT_POS, W_D, 0));
    W_REQ(w->dec_ln_w, w_expect(w, "dec.ln.w", W_D, 0, 1));
    W_REQ(w->dec_ln_b, w_expect(w, "dec.ln.b", W_D, 0, 1));
    for (int i = 0; i < 4; i++) {
        int rc = w_resolve_layer(w, &w->enc[i], "enc.", i, 0);
        if (rc) return rc;
        rc = w_resolve_layer(w, &w->dec[i], "dec.", i, 1);
        if (rc) return rc;
    }
    *out = w;
    return WHISPER_OK;
}

/* ---- compute kernels ---- */
#if (defined(__SSE2__) || defined(__i386__) || defined(__x86_64__)) && \
    !defined(WHISPER_NO_SSE)
#define W_SSE 1
typedef float w_v4sf __attribute__((vector_size(16), aligned(16)));
typedef int w_v4si __attribute__((vector_size(16), aligned(16)));
#endif
static __attribute__((always_inline)) inline float w_dot(
        const float *a, const float *b, int n) {
#ifdef W_SSE
    w_v4sf acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0};
    w_v4sf acc2 = {0, 0, 0, 0}, acc3 = {0, 0, 0, 0};
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        w_v4sf a0, a1, a2, a3, b0, b1, b2, b3;
        w_memcpy(&a0, a + i, 16);      w_memcpy(&b0, b + i, 16);
        w_memcpy(&a1, a + i + 4, 16);  w_memcpy(&b1, b + i + 4, 16);
        w_memcpy(&a2, a + i + 8, 16);  w_memcpy(&b2, b + i + 8, 16);
        w_memcpy(&a3, a + i + 12, 16); w_memcpy(&b3, b + i + 12, 16);
        acc0 += a0 * b0; acc1 += a1 * b1;
        acc2 += a2 * b2; acc3 += a3 * b3;
    }
    for (; i + 4 <= n; i += 4) {
        w_v4sf av, bv;
        w_memcpy(&av, a + i, 16); w_memcpy(&bv, b + i, 16);
        acc0 += av * bv;
    }
    w_v4sf acc = (acc0 + acc1) + (acc2 + acc3);
    float s[4]; w_memcpy(s, &acc, 16);
    float total = (s[0] + s[1]) + (s[2] + s[3]);
    for (; i < n; i++) total += a[i] * b[i];
    return total;
#else
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) total += a[i] * b[i];
    return total;
#endif
}
/* dequantize one weight row (cols elements) into out */
static void w_dequant_row(const w_tensor *t, int row, int cols, float *out) {
    if (t->dtype == 1) {
        w_memcpy(out, t->data + (w_u64)row * cols * 4, cols * 4);
        return;
    }
    if (t->dtype == 0) {  /* Q8_0 */
        const w_u8 *bp = t->data + (w_u64)row * (cols / 32) * 34;
        for (int b = 0; b < cols / 32; b++, bp += 34) {
            unsigned hb; w_memcpy(&hb, bp, 2);
            float scale = w_f16_to_f32(hb & 0xFFFF);
            const w_i8 *q = (const w_i8 *)(bp + 2);
#ifdef W_SSE
            w_v4sf sv = {scale, scale, scale, scale};
            for (int off = 0; off < 32; off += 4) {
                w_v4si qi = {q[off], q[off + 1], q[off + 2], q[off + 3]};
                w_v4sf fv = __builtin_convertvector(qi, w_v4sf) * sv;
                w_memcpy(out + b * 32 + off, &fv, 16);
            }
#else
            for (int i = 0; i < 32; i++) out[b * 32 + i] = q[i] * scale;
#endif
        }
        return;
    }
    /* Q4_0: nibble i (low) = element i, high = element i+16 */
    const w_u8 *bp = t->data + (w_u64)row * (cols / 32) * 18;
    for (int b = 0; b < cols / 32; b++, bp += 18) {
        unsigned hb; w_memcpy(&hb, bp, 2);
        float scale = w_f16_to_f32(hb & 0xFFFF);
        const w_u8 *qs = bp + 2;
#ifdef W_SSE
        w_v4sf sv = {scale, scale, scale, scale};
        for (int off = 0; off < 16; off += 4) {
            w_v4si lo = {(qs[off] & 0xF) - 8, (qs[off + 1] & 0xF) - 8,
                         (qs[off + 2] & 0xF) - 8, (qs[off + 3] & 0xF) - 8};
            w_v4si hi = {(qs[off] >> 4) - 8, (qs[off + 1] >> 4) - 8,
                         (qs[off + 2] >> 4) - 8, (qs[off + 3] >> 4) - 8};
            w_v4sf flo = __builtin_convertvector(lo, w_v4sf) * sv;
            w_v4sf fhi = __builtin_convertvector(hi, w_v4sf) * sv;
            w_memcpy(out + b * 32 + off, &flo, 16);
            w_memcpy(out + b * 32 + off + 16, &fhi, 16);
        }
#else
        for (int i = 0; i < 16; i++) {
            out[b * 32 + i] = ((qs[i] & 0xF) - 8) * scale;
            out[b * 32 + i + 16] = ((qs[i] >> 4) - 8) * scale;
        }
#endif
    }
}
/* Fused matvec for T==1 (decoder steps, esp. 51864-row logits):
 * dequantize-and-dot per row, never materializing the matrix. */
static void w_matvec(float *Y, const w_tensor *W, const w_tensor *bias,
                     const float *x, int Cin, int Cout) {
    const float *bv = bias ? (const float *)bias->data : 0;
    for (int r = 0; r < Cout; r++) {
        float total;
        if (W->dtype == 1) {
            total = w_dot(x, (const float *)(W->data + (w_u64)r * Cin * 4),
                          Cin);
        } else if (W->dtype == 0) {  /* Q8_0 */
            const w_u8 *bp = W->data + (w_u64)r * (Cin / 32) * 34;
            total = 0;
            for (int b = 0; b < Cin / 32; b++, bp += 34) {
                unsigned hb; w_memcpy(&hb, bp, 2);
                float scale = w_f16_to_f32(hb & 0xFFFF);
                const w_i8 *q = (const w_i8 *)(bp + 2);
                float bs = 0;
#ifdef W_SSE
                w_v4sf acc = {0, 0, 0, 0};
                for (int off = 0; off < 32; off += 4) {
                    w_v4si qi = {q[off], q[off + 1], q[off + 2], q[off + 3]};
                    w_v4sf xv; w_memcpy(&xv, x + b * 32 + off, 16);
                    acc += __builtin_convertvector(qi, w_v4sf) * xv;
                }
                float s4[4]; w_memcpy(s4, &acc, 16);
                bs = (s4[0] + s4[1]) + (s4[2] + s4[3]);
#else
                for (int i = 0; i < 32; i++) bs += q[i] * x[b * 32 + i];
#endif
                total += scale * bs;
            }
        } else {  /* Q4_0 */
            const w_u8 *bp = W->data + (w_u64)r * (Cin / 32) * 18;
            total = 0;
            for (int b = 0; b < Cin / 32; b++, bp += 18) {
                unsigned hb; w_memcpy(&hb, bp, 2);
                float scale = w_f16_to_f32(hb & 0xFFFF);
                const w_u8 *qs = bp + 2;
                float bs = 0;
#ifdef W_SSE
                w_v4sf acc = {0, 0, 0, 0};
                for (int off = 0; off < 16; off += 4) {
                    w_v4si lo = {(qs[off] & 0xF) - 8, (qs[off + 1] & 0xF) - 8,
                                 (qs[off + 2] & 0xF) - 8,
                                 (qs[off + 3] & 0xF) - 8};
                    w_v4si hi = {(qs[off] >> 4) - 8, (qs[off + 1] >> 4) - 8,
                                 (qs[off + 2] >> 4) - 8,
                                 (qs[off + 3] >> 4) - 8};
                    w_v4sf xlo, xhi;
                    w_memcpy(&xlo, x + b * 32 + off, 16);
                    w_memcpy(&xhi, x + b * 32 + off + 16, 16);
                    acc += __builtin_convertvector(lo, w_v4sf) * xlo +
                           __builtin_convertvector(hi, w_v4sf) * xhi;
                }
                float s4[4]; w_memcpy(s4, &acc, 16);
                bs = (s4[0] + s4[1]) + (s4[2] + s4[3]);
#else
                for (int i = 0; i < 16; i++)
                    bs += ((qs[i] & 0xF) - 8) * x[b * 32 + i] +
                          ((qs[i] >> 4) - 8) * x[b * 32 + i + 16];
#endif
                total += scale * bs;
            }
        }
        Y[r] = total + (bv ? bv[r] : 0.0f);
    }
}
/* Y[T][Cout] = X[T][Cin] * W[Cout][Cin]^T (+ bias[Cout]).
 * Tiled: 32-row X tiles stay cache-resident while weight row blocks
 * of 16 are dequantized into wblock (stride 1536) per tile. */
static void w_matmul(Whisper *w, float *Y, const w_tensor *W,
                     const w_tensor *bias, const float *X,
                     int T, int Cin, int Cout) {
    if (T == 1) { w_matvec(Y, W, bias, X, Cin, Cout); return; }
    const float *bv = bias ? (const float *)bias->data : 0;
    for (int tbase = 0; tbase < T; tbase += 32) {
        int tile = T - tbase < 32 ? T - tbase : 32;
        for (int base = 0; base < Cout; base += 16) {
            int rows = Cout - base < 16 ? Cout - base : 16;
            for (int r = 0; r < rows; r++)
                w_dequant_row(W, base + r, Cin, w->wblock + r * W_FFN);
            for (int t = 0; t < tile; t++) {
                const float *xrow = X + (w_u64)(tbase + t) * Cin;
                float *yrow = Y + (w_u64)(tbase + t) * Cout + base;
                for (int r = 0; r < rows; r++)
                    yrow[r] = w_dot(xrow, w->wblock + r * W_FFN, Cin) +
                              (bv ? bv[base + r] : 0.0f);
            }
        }
    }
}
static void w_layernorm(float *out, const float *in, int T,
                        const w_tensor *gw, const w_tensor *gb) {
    const float *g = (const float *)gw->data;
    const float *b = (const float *)gb->data;
    for (int t = 0; t < T; t++) {
        const float *x = in + (w_u64)t * W_D;
        float *y = out + (w_u64)t * W_D;
        float mean = 0;
        for (int i = 0; i < W_D; i++) mean += x[i];
        mean /= W_D;
        float var = 0;
        for (int i = 0; i < W_D; i++) {
            float d = x[i] - mean;
            var += d * d;
        }
        var /= W_D;
        float inv = 1.0f / w_sqrtf(var + 1e-5f);
        for (int i = 0; i < W_D; i++)
            y[i] = (x[i] - mean) * inv * g[i] + b[i];
    }
}
static void w_add(float *dst, const float *src, int n) {
    for (int i = 0; i < n; i++) dst[i] += src[i];
}
static void w_gelu_buf(float *buf, int n) {
    for (int i = 0; i < n; i++) buf[i] = w_gelu(buf[i]);
}
/* multi-head attention: Q[Tq][384], K/V[Tk][384] -> out[Tq][384],
 * full (non-causal) over Tk; decoder self-attention passes only the
 * cached prefix as Tk, which enforces causality. Query-blocked
 * (16 rows) so each K/V row is read once per block, not per query;
 * score block [Tk][16] lives in the mlp scratch buffer (free during
 * attention in both encoder and decoder paths). */
static void w_attend(Whisper *w, float *out, const float *Q,
                     const float *K, const float *V, int Tq, int Tk) {
    float *S = w->mlp;  /* [Tk][16] */
    for (int h = 0; h < W_HEADS; h++) {
        int ho = h * W_HDIM;
        for (int ibase = 0; ibase < Tq; ibase += 16) {
            int qb = Tq - ibase < 16 ? Tq - ibase : 16;
            float mx[16], sum[16];
            for (int i = 0; i < qb; i++) { mx[i] = -1e30f; sum[i] = 0; }
            for (int j = 0; j < Tk; j++) {
                const float *krow = K + (w_u64)j * W_D + ho;
                float *srow = S + (w_u64)j * 16;
                for (int i = 0; i < qb; i++) {
                    float sc = w_dot(Q + (w_u64)(ibase + i) * W_D + ho,
                                     krow, W_HDIM) * 0.125f;
                    srow[i] = sc;
                    if (sc > mx[i]) mx[i] = sc;
                }
            }
            for (int j = 0; j < Tk; j++) {
                float *srow = S + (w_u64)j * 16;
                for (int i = 0; i < qb; i++) {
                    float e = w_expf(srow[i] - mx[i]);
                    srow[i] = e;
                    sum[i] += e;
                }
            }
            for (int i = 0; i < qb; i++) {
                float *orow = out + (w_u64)(ibase + i) * W_D + ho;
                for (int d = 0; d < W_HDIM; d++) orow[d] = 0;
            }
            for (int j = 0; j < Tk; j++) {
                const float *vrow = V + (w_u64)j * W_D + ho;
                float *srow = S + (w_u64)j * 16;
                for (int i = 0; i < qb; i++) {
                    float p = srow[i] / sum[i];
                    float *orow = out + (w_u64)(ibase + i) * W_D + ho;
                    for (int d = 0; d < W_HDIM; d++)
                        orow[d] += p * vrow[d];
                }
            }
        }
    }
}
static void w_mlp(Whisper *w, const w_layer *L, float *x, float *xn,
                  float *mlp, int T) {
    w_layernorm(xn, x, T, L->ln3_w, L->ln3_b);
    w_matmul(w, mlp, L->fc1_w, L->fc1_b, xn, T, W_D, W_FFN);
    w_gelu_buf(mlp, T * W_FFN);
    w_matmul(w, xn, L->fc2_w, L->fc2_b, mlp, T, W_FFN, W_D);
    w_add(x, xn, T * W_D);
}

/* reflect-pad index (torch center=True STFT padding) */
static int w_reflect(int idx, int n) {
    if (n <= 1) return 0;
    int period = 2 * n - 2;
    idx %= period;
    if (idx < 0) idx += period;
    if (idx >= n) idx = period - idx;
    return idx;
}
/* log-mel front-end + encoder; fills w->x [t_enc][384] and cross KV */
static int w_encode(Whisper *w, const float *samples, unsigned n,
                    unsigned flags) {
    int frames = (int)(n / 160);  /* hop 160, last STFT frame dropped */
    if (frames < 2) return WHISPER_ERR_AUDIO;
    if (frames > W_FRAMES) return WHISPER_ERR_TOO_LONG;
    const float *hann = (const float *)w->hann->data;
    for (int t = 0; t < frames; t++) {
        float *row = w->win + (w_u64)t * 400;
        int start = t * 160 - 200;
        for (int i = 0; i < 400; i++) {
            float s = samples[w_reflect(start + i, (int)n)];
            if (s != s) s = 0;                    /* NaN -> silence */
            if (s > 2.0f) s = 2.0f;
            if (s < -2.0f) s = -2.0f;
            row[i] = s * hann[i];
        }
    }
    /* naive DFT via matmul against cos/sin tables [201][400]:
     * 88M MAC for 11 s, exact bins for the 400-point FFT */
    w_matmul(w, w->re, w->dft_cos, 0, w->win, frames, 400, 201);
    w_matmul(w, w->im, w->dft_sin, 0, w->win, frames, 400, 201);
    for (int i = 0; i < frames * 201; i++)
        w->re[i] = w->re[i] * w->re[i] + w->im[i] * w->im[i];
    w_matmul(w, w->mel, w->mel_fb, 0, w->re, frames, 201, W_MEL);
    float mx = -1e30f;
    for (int i = 0; i < frames * W_MEL; i++) {
        float v = w->mel[i];
        if (!(v > 1e-10f)) v = 1e-10f;
        v = w_logf(v) * 0.4342944819032518f;      /* log10 */
        w->mel[i] = v;
        if (v > mx) mx = v;
    }
    float floor_v = mx - 8.0f;
    for (int i = 0; i < frames * W_MEL; i++) {
        float v = w->mel[i] < floor_v ? floor_v : w->mel[i];
        w->mel[i] = (v + 4.0f) * 0.25f;
    }
    /* Trailing silence context: upstream pads every clip to 30 s;
     * measured on the host clips, +200 frames (2 s) of silence-level
     * mel is enough for clean end-of-transcript behaviour at a
     * fraction of the encoder cost. WHISPER_F_PAD30 pads to the
     * full 3000 frames for exact upstream behaviour. */
    {
        int target = (flags & WHISPER_F_PAD30) ? W_FRAMES
                     : frames + 200 < W_FRAMES ? frames + 200 : W_FRAMES;
        if (target > frames) {
            float pad_log = floor_v > -10.0f ? floor_v : -10.0f;
            float pad = (pad_log + 4.0f) * 0.25f;
            for (int i = frames * W_MEL; i < target * W_MEL; i++)
                w->mel[i] = pad;
            frames = target;
        }
    }
    /* conv1: kernel 3 pad 1 stride 1, im2col [frames][240] -> win */
    for (int t = 0; t < frames; t++) {
        float *col = w->col + (w_u64)t * (W_MEL * 3);
        for (int c = 0; c < W_MEL; c++)
            for (int kk = 0; kk < 3; kk++) {
                int src = t + kk - 1;
                col[c * 3 + kk] = (src >= 0 && src < frames)
                    ? w->mel[(w_u64)src * W_MEL + c] : 0.0f;
            }
    }
    w_matmul(w, w->win, w->conv1_w, w->conv1_b, w->col,
             frames, W_MEL * 3, W_D);
    w_gelu_buf(w->win, frames * W_D);
    /* conv2: kernel 3 pad 1 stride 2 -> [t_enc][384] in w->x */
    int t_enc = (frames - 1) / 2 + 1;
    for (int t = 0; t < t_enc; t++) {
        float *col = w->col + (w_u64)t * (W_D * 3);
        for (int c = 0; c < W_D; c++)
            for (int kk = 0; kk < 3; kk++) {
                int src = 2 * t + kk - 1;
                col[c * 3 + kk] = (src >= 0 && src < frames)
                    ? w->win[(w_u64)src * W_D + c] : 0.0f;
            }
    }
    w_matmul(w, w->x, w->conv2_w, w->conv2_b, w->col,
             t_enc, W_D * 3, W_D);
    w_gelu_buf(w->x, t_enc * W_D);
    for (int t = 0; t < t_enc; t++) {  /* + positional embedding */
        w_dequant_row(w->enc_pos, t, W_D, w->dec_xn);
        w_add(w->x + (w_u64)t * W_D, w->dec_xn, W_D);
    }
    for (int l = 0; l < 4; l++) {
        const w_layer *L = &w->enc[l];
        w_layernorm(w->xn, w->x, t_enc, L->ln1_w, L->ln1_b);
        w_matmul(w, w->q, L->q_w, L->q_b, w->xn, t_enc, W_D, W_D);
        w_matmul(w, w->k, L->k_w, 0, w->xn, t_enc, W_D, W_D);
        w_matmul(w, w->v, L->v_w, L->v_b, w->xn, t_enc, W_D, W_D);
        w_attend(w, w->att, w->q, w->k, w->v, t_enc, t_enc);
        w_matmul(w, w->xn, L->o_w, L->o_b, w->att, t_enc, W_D, W_D);
        w_add(w->x, w->xn, t_enc * W_D);
        w_mlp(w, L, w->x, w->xn, w->mlp, t_enc);
    }
    w_layernorm(w->x, w->x, t_enc, w->enc_ln_w, w->enc_ln_b);
    w->t_enc = t_enc;
    /* cross-attention KV per decoder layer */
    for (int l = 0; l < 4; l++) {
        const w_layer *L = &w->dec[l];
        w_matmul(w, w->cross_k + (w_u64)l * W_SRC_POS * W_D,
                 L->x_k_w, 0, w->x, t_enc, W_D, W_D);
        w_matmul(w, w->cross_v + (w_u64)l * W_SRC_POS * W_D,
                 L->x_v_w, L->x_v_b, w->x, t_enc, W_D, W_D);
    }
    return WHISPER_OK;
}
/* one decoder step: token at position pos -> w->logits */
static void w_decode_step(Whisper *w, int token, int pos) {
    w_dequant_row(w->tok_emb, token, W_D, w->dec_x);
    w_dequant_row(w->dec_pos, pos, W_D, w->dec_xn);
    w_add(w->dec_x, w->dec_xn, W_D);
    for (int l = 0; l < 4; l++) {
        const w_layer *L = &w->dec[l];
        float *sk = w->self_k + (w_u64)l * W_TGT_POS * W_D;
        float *sv = w->self_v + (w_u64)l * W_TGT_POS * W_D;
        w_layernorm(w->dec_xn, w->dec_x, 1, L->ln1_w, L->ln1_b);
        w_matmul(w, w->dec_q, L->q_w, L->q_b, w->dec_xn, 1, W_D, W_D);
        w_matmul(w, sk + (w_u64)pos * W_D, L->k_w, 0,
                 w->dec_xn, 1, W_D, W_D);
        w_matmul(w, sv + (w_u64)pos * W_D, L->v_w, L->v_b,
                 w->dec_xn, 1, W_D, W_D);
        w_attend(w, w->dec_att, w->dec_q, sk, sv, 1, pos + 1);
        w_matmul(w, w->dec_xn, L->o_w, L->o_b, w->dec_att, 1, W_D, W_D);
        w_add(w->dec_x, w->dec_xn, W_D);
        w_layernorm(w->dec_xn, w->dec_x, 1, L->ln2_w, L->ln2_b);
        w_matmul(w, w->dec_q, L->x_q_w, L->x_q_b, w->dec_xn, 1, W_D, W_D);
        w_attend(w, w->dec_att, w->dec_q,
                 w->cross_k + (w_u64)l * W_SRC_POS * W_D,
                 w->cross_v + (w_u64)l * W_SRC_POS * W_D, 1, w->t_enc);
        w_matmul(w, w->dec_xn, L->x_o_w, L->x_o_b, w->dec_att, 1, W_D, W_D);
        w_add(w->dec_x, w->dec_xn, W_D);
        w_mlp(w, L, w->dec_x, w->dec_xn, w->dec_mlp, 1);
    }
    w_layernorm(w->dec_xn, w->dec_x, 1, w->dec_ln_w, w->dec_ln_b);
    w_matmul(w, w->logits, w->tok_emb, 0, w->dec_xn, 1, W_D, W_VOCAB);
}
static int w_masked(const Whisper *w, int id, int first) {
    if (id >= W_SOT) return 1;              /* specials + timestamps */
    if (first && (id == W_EOT || id == 220)) return 1;  /* begin suppress */
    for (int i = 0; i < w->n_suppress; i++)
        if ((int)w->suppress[i] == id) return 1;
    return 0;
}
static __attribute__((unused)) int whisper_transcribe_ex(Whisper *w, const float *samples,
                                 unsigned n_samples, char *out_text,
                                 unsigned out_cap, unsigned flags) {
    if (!w || !samples || !out_text || out_cap < 2) return WHISPER_ERR_ARG;
    out_text[0] = 0;
    w->last_n_ids = 0;
    if (n_samples > 480000u) return WHISPER_ERR_TOO_LONG;
    if (n_samples < 320u) return WHISPER_ERR_AUDIO;
    int rc = w_encode(w, samples, n_samples, flags);
    if (rc) return rc;
    /* english-only prompt: <|startoftranscript|> <|notimestamps|> */
    w_decode_step(w, W_SOT, 0);
    w_decode_step(w, W_NOTS, 1);
    int pos = 2, generated = 0, truncated = 0;
    unsigned out_len = 0;
    unsigned tok_out_len[224];  /* out_len checkpoint per token */
    for (;;) {
        int best = -1;
        for (;;) {  /* argmax with suppress masking */
            best = 0;
            for (int i = 1; i < W_VOCAB; i++)
                if (w->logits[i] > w->logits[best]) best = i;
            if (!w_masked(w, best, generated == 0)) break;
            w->logits[best] = -1e30f;
        }
        if (best == W_EOT) break;
        if (w->last_n_ids < W_TGT_POS) w->last_ids[w->last_n_ids++] = best;
        generated++;
        /* detokenize: raw GPT-2 byte-BPE bytes (UTF-8) */
        w_u32 a = w->tok_offsets[best], b = w->tok_offsets[best + 1];
        for (w_u32 i = a; i < b; i++) {
            char ch = (char)w->tok_blob[i];
            if (out_len == 0 && ch == ' ') continue;  /* leading space */
            if (out_len + 1 < out_cap) out_text[out_len++] = ch;
            else truncated = 1;
        }
        out_text[out_len] = 0;
        if (generated <= 224) tok_out_len[generated - 1] = out_len;
        /* repetition guard: an exact 2..8-token sequence repeated
         * 3x consecutively is a decode loop (measured on a TTS clip
         * without trailing-silence padding); stop and rewind the
         * repeated tail instead of burning 220 tokens */
        int looped = 0;
        for (int p = 2; p <= 8 && !looped; p++) {
            int n = w->last_n_ids;
            if (n < 3 * p) continue;
            int same = 1;
            for (int i = 0; i < p && same; i++)
                if (w->last_ids[n - p + i] != w->last_ids[n - 2 * p + i] ||
                    w->last_ids[n - p + i] != w->last_ids[n - 3 * p + i])
                    same = 0;
            if (same) {
                int keep = n - 2 * p;  /* keep first occurrence */
                out_len = keep > 0 ? tok_out_len[keep - 1] : 0;
                out_text[out_len] = 0;
                w->last_n_ids = keep;
                looped = 1;
            }
        }
        if (looped) break;
        if (pos >= W_TGT_POS - 1 || generated >= 220) break;
        w_decode_step(w, best, pos++);
    }
    while (out_len > 0 && out_text[out_len - 1] == ' ')
        out_text[--out_len] = 0;
    return truncated ? WHISPER_ERR_OUTPUT : WHISPER_OK;
}
static __attribute__((unused)) int whisper_transcribe(Whisper *w, const float *samples,
                              unsigned n_samples, char *out_text,
                              unsigned out_cap) {
    return whisper_transcribe_ex(w, samples, n_samples, out_text,
                                 out_cap, 0);
}
static __attribute__((unused)) const int *whisper_last_token_ids(Whisper *w, int *n_out) {
    if (n_out) *n_out = w ? w->last_n_ids : 0;
    return w ? w->last_ids : 0;
}
#endif /* NOEMA_WHISPER_H */
