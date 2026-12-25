/* Noema v1.4 "Open Mind" — host embedding runtime prototype (single file).
 *
 * Loads a BERT .noempack (all-MiniLM-L6-v2), memory-maps it read-only,
 * verifies every tensor CRC32, runs WordPiece tokenization + BERT
 * encoder (embeddings + position + token_type, GELU, LayerNorm),
 * mean-pools and L2-normalizes exactly like the sentence-transformers
 * pipeline (tools/embed_ref.py is the numpy oracle for this file).
 * Q8_0/Q4_0 weights dequantized on the fly in matvec (SSE2 path when
 * __SSE2__, scalar fallback otherwise, identical summation order).
 *
 * Porting deltas to ring-3 embedding cell: same as llm_host.c — replace
 * mmap with model-store window, malloc with arena carve-outs (all sizes
 * from pack header + sequence length), printf with IPC. Math used:
 * expf, sqrtf, erff (GELU exact form, matching the reference).
 *
 * Usage: embed_host <pack> "sentence" ["sentence" ...]
 * Prints token ids/tokens and emb[:4] per sentence, then cosine matrix.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float rdf32(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1F;
    if (exp != 0 && exp != 31) {
        uint32_t bits = sign | ((uint32_t)(exp + 112) << 23) |
                        ((uint32_t)(h & 0x3FF) << 13);
        float f; memcpy(&f, &bits, 4); return f;
    }
    uint32_t frac = h & 0x3FF, bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = 1;
            while (!(frac & 0x400)) { frac <<= 1; exp--; }
            frac &= 0x3FF;
            bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
        }
    } else {
        bits = sign | 0x7F800000u | (frac << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

static uint32_t crc_table[256];
static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
}
static uint32_t crc32_of(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = crc_table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/* ---------- pack ---------- */
typedef struct {
    char name[32];
    uint32_t dims[4];
    int ndims, dtype; /* 0=Q8_0 1=F32 2=Q4_0 */
    const uint8_t *data;
    uint64_t len;
} Tensor;

typedef struct {
    const uint8_t *base;
    size_t size;
    int arch, n_layers, hidden, ffn, n_heads, kv_heads, head_dim, vocab, max_ctx;
    int version, flags; /* v2 flag 4 = CLS pooling (else mean) */
    float norm_eps;
    Tensor *tensors;
    int n_tensors;
    const uint32_t *tok_offsets;
    const uint8_t *tok_blob;
} Pack;


/* ---------- pack validation (fuzz-hardened, see fuzz/README.md) ----------
 * Packs may come from `ai pull` (untrusted bytes, self-consistent CRCs
 * prove nothing about sanity), so every header/dir/tokenizer field is
 * range-checked with overflow-safe arithmetic before any pointer is
 * formed from it, and tensor dims/lengths must match the config exactly
 * before matvec/dequant ever reads them. Limits are generous vs the
 * catalogue (max: 32 layers, hidden 1024, ffn 4864, vocab 151936,
 * ctx 32768, 311 tensors, 151387 merges) but bounded. */
#define PACK_MAX_LAYERS   64
#define PACK_MAX_HIDDEN   16384
#define PACK_MAX_FFN      65536
#define PACK_MAX_HEADS    256
#define PACK_MAX_HEAD_DIM 512
#define PACK_MAX_VOCAB    1048576
#define PACK_MAX_CTX      8192
#define PACK_MAX_TENSORS  2048
#define PACK_MAX_MERGES   1048576
#define PACK_MAX_TOKEN_LEN 1024

static int range_ok(uint64_t off, uint64_t len, uint64_t size) {
    return off <= size && len <= size - off; /* no off+len wraparound */
}
static int ranges_overlap(uint64_t a_off, uint64_t a_len,
                          uint64_t b_off, uint64_t b_len) {
    if (!a_len || !b_len) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}
static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "error: out of memory (%zu B)\n", n); exit(1); }
    return p;
}
static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "error: out of memory\n"); exit(1); }
    return p;
}
/* Exact byte length a tensor must have for its dims/dtype, or -1. */
static int tensor_len_ok(const Tensor *t) {
    if (t->ndims < 1 || t->ndims > 2) return 0;
    for (int d = 0; d < t->ndims; d++)
        if (t->dims[d] < 1 || t->dims[d] > PACK_MAX_VOCAB) return 0;
    uint64_t expect;
    if (t->dtype == 1) { /* F32 */
        uint64_t elems = t->dims[0];
        if (t->ndims == 2) elems *= t->dims[1];
        expect = elems * 4;
    } else if (t->dtype == 0 || t->dtype == 2) { /* Q8_0 / Q4_0 */
        if (t->ndims != 2 || t->dims[1] % 32 != 0) return 0;
        expect = (uint64_t)t->dims[0] * (t->dims[1] / 32) *
                 (t->dtype == 0 ? 34 : 18);
    } else return 0;
    return t->len == expect;
}
static int expect2(const Tensor *t, int rows, int cols, int quant,
                   const char *name) {
    int dtype_ok = quant ? (t->dtype == 0 || t->dtype == 2) : t->dtype == 1;
    if (!dtype_ok || t->ndims != 2 || (int)t->dims[0] != rows ||
        (int)t->dims[1] != cols) {
        fprintf(stderr, "error: tensor %s shape/dtype mismatch "
                "(want %dx%d %s)\n", name, rows, cols,
                quant ? "quantized" : "f32");
        return -1;
    }
    return 0;
}
static int expect1(const Tensor *t, int n, const char *name) {
    if (t->dtype != 1 || t->ndims != 1 || (int)t->dims[0] != n) {
        fprintf(stderr, "error: tensor %s shape/dtype mismatch "
                "(want [%d] f32)\n", name, n);
        return -1;
    }
    return 0;
}

static const Tensor *find_tensor(const Pack *p, const char *name) {
    for (int i = 0; i < p->n_tensors; i++)
        if (strcmp(p->tensors[i].name, name) == 0) return &p->tensors[i];
    return NULL;
}

/* Validate + index a pack already in memory (model-store window in
 * the ring-3 cell; mmap in the host wrapper below; heap buffer in the
 * fuzzer, where ASan redzones catch overreads the mmap would miss).
 * Does not take ownership of base. */
static int pack_load_mem(Pack *p, const uint8_t *base, size_t size) {
    if (size < 128) {
        fprintf(stderr, "error: pack too small\n"); return -1;
    }
    p->base = base;
    p->size = size;
    const uint8_t *b = p->base;
    if (memcmp(b, "NOEMPACK", 8) != 0) {
        fprintf(stderr, "error: bad magic (not a .noempack)\n"); return -1;
    }
    p->version = rd32(b + 8);
    if ((p->version != 1 && p->version != 2) || rd32(b + 12) != 128) {
        fprintf(stderr, "error: unsupported pack version/header\n"); return -1;
    }
    uint32_t arch = rd32(b + 16), layers = rd32(b + 20),
             hidden = rd32(b + 24), ffn = rd32(b + 28),
             heads = rd32(b + 32), kv_heads = rd32(b + 36),
             head_dim = rd32(b + 40), vocab = rd32(b + 44),
             max_ctx = rd32(b + 48);
    p->norm_eps = rdf32(b + 56);
    uint32_t bos = rd32(b + 64), eos = rd32(b + 68);
    uint64_t dir_off = rd64(b + 80);
    uint32_t n_tensors = rd32(b + 88);
    uint32_t flags = rd32(b + 92);
    uint64_t tok_off = rd64(b + 96), tok_len = rd64(b + 104);
    uint64_t man_off = rd64(b + 112), man_len = rd64(b + 120);
    if (arch != 2) {
        fprintf(stderr, "error: arch %u not a bert encoder pack\n", arch);
        return -1;
    }
    if (layers < 1 || layers > PACK_MAX_LAYERS ||
        hidden < 32 || hidden > PACK_MAX_HIDDEN || hidden % 32 != 0 ||
        ffn < 32 || ffn > PACK_MAX_FFN || ffn % 32 != 0 ||
        heads < 1 || heads > PACK_MAX_HEADS || kv_heads != heads ||
        head_dim < 2 || head_dim > PACK_MAX_HEAD_DIM ||
        (uint64_t)heads * head_dim != hidden ||
        vocab < 1 || vocab > PACK_MAX_VOCAB ||
        max_ctx < 1 || max_ctx > PACK_MAX_CTX ||
        n_tensors < 1 || n_tensors > PACK_MAX_TENSORS ||
        bos >= vocab || eos >= vocab ||
        !isfinite(p->norm_eps) || p->norm_eps <= 0 || p->norm_eps >= 1) {
        fprintf(stderr, "error: pack config out of range "
                "(layers=%u hidden=%u ffn=%u heads=%u/%u head_dim=%u "
                "vocab=%u ctx=%u tensors=%u)\n",
                layers, hidden, ffn, heads, kv_heads, head_dim, vocab,
                max_ctx, n_tensors);
        return -1;
    }
    if ((p->version == 1 && flags != 0) || (flags & ~4u)) {
        fprintf(stderr, "error: pack flags %u invalid for bert v%d\n",
                flags, p->version);
        return -1;
    }
    p->arch = arch; p->n_layers = layers; p->hidden = hidden;
    p->ffn = ffn; p->n_heads = heads; p->kv_heads = kv_heads;
    p->head_dim = head_dim; p->vocab = vocab; p->max_ctx = max_ctx;
    p->n_tensors = n_tensors; p->flags = p->version >= 2 ? (int)flags : 0;
    uint64_t dir_len = (uint64_t)n_tensors * 80;
    if (dir_off < 128 || tok_off < 128 || tok_off % 4 != 0 ||
        !range_ok(dir_off, dir_len, p->size) ||
        !range_ok(tok_off, tok_len, p->size) ||
        !range_ok(man_off, man_len, p->size) ||
        (man_len && man_off < 128) ||
        ranges_overlap(dir_off, dir_len, tok_off, tok_len) ||
        ranges_overlap(dir_off, dir_len, man_off, man_len) ||
        ranges_overlap(tok_off, tok_len, man_off, man_len)) {
        fprintf(stderr, "error: section offsets out of bounds/overlap\n");
        return -1;
    }
    p->tensors = xcalloc(n_tensors, sizeof(Tensor));
    crc_init();
    for (uint32_t i = 0; i < n_tensors; i++) {
        const uint8_t *e = b + dir_off + (size_t)i * 80;
        Tensor *t = &p->tensors[i];
        memcpy(t->name, e, 32); t->name[31] = 0;
        size_t name_len = strlen(t->name);
        int name_ok = name_len > 0 && name_len < 32;
        for (size_t k = 0; k < name_len && name_ok; k++)
            if (t->name[k] < 0x21 || t->name[k] > 0x7E) name_ok = 0;
        for (int d = 0; d < 4; d++) t->dims[d] = rd32(e + 32 + 4 * d);
        t->ndims = e[48]; t->dtype = e[49];
        uint64_t off = rd64(e + 52), len = rd64(e + 60);
        uint32_t crc = rd32(e + 68);
        if (!name_ok || !range_ok(off, len, p->size) || off < 128 ||
            (t->dtype == 1 && off % 4 != 0) ||
            ranges_overlap(off, len, dir_off, dir_len) ||
            ranges_overlap(off, len, tok_off, tok_len) ||
            ranges_overlap(off, len, man_off, man_len)) {
            fprintf(stderr, "error: tensor %u bad name/bounds/overlap\n", i);
            return -1;
        }
        t->data = b + off; t->len = len;
        if (!tensor_len_ok(t)) {
            fprintf(stderr, "error: tensor %s dims/dtype/length "
                    "inconsistent\n", t->name);
            return -1;
        }
        for (uint32_t j = 0; j < i; j++)
            if (strcmp(p->tensors[j].name, t->name) == 0) {
                fprintf(stderr, "error: duplicate tensor %s\n", t->name);
                return -1;
            }
        uint32_t got = crc32_of(t->data, (size_t)len);
        if (got != crc) {
            fprintf(stderr, "error: CRC32 mismatch on tensor %s "
                    "(stored %08x, computed %08x) — pack corrupt, refusing\n",
                    t->name, crc, got);
            return -1;
        }
    }
    const uint8_t *tok = b + tok_off;
    uint64_t tok_min = 16 + 256 * 4 + (uint64_t)(vocab + 1) * 4 +
                       (vocab + 7) / 8;
    if (tok_len < tok_min || rd32(tok) != vocab) {
        fprintf(stderr, "error: tokenizer section invalid\n"); return -1;
    }
    p->tok_offsets = (const uint32_t *)(tok + 16 + 256 * 4);
    const uint8_t *bitmap = tok + 16 + 256 * 4 + (size_t)(vocab + 1) * 4;
    p->tok_blob = bitmap + (vocab + 7) / 8;
    if (p->tok_offsets[0] != 0) {
        fprintf(stderr, "error: token offsets do not start at 0\n");
        return -1;
    }
    int have_cls = 0, have_sep = 0, have_unk = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        uint32_t a = p->tok_offsets[i], c = p->tok_offsets[i + 1];
        if (c < a || c - a > PACK_MAX_TOKEN_LEN) {
            fprintf(stderr, "error: token %u offsets non-monotonic/"
                    "too long\n", i);
            return -1;
        }
        if (c - a == 5 && (uint64_t)(p->tok_blob - tok) + c <= tok_len) {
            const uint8_t *s = p->tok_blob + a;
            if (memcmp(s, "[CLS]", 5) == 0) have_cls = 1;
            else if (memcmp(s, "[SEP]", 5) == 0) have_sep = 1;
            else if (memcmp(s, "[UNK]", 5) == 0) have_unk = 1;
        }
    }
    if (!range_ok((uint64_t)(p->tok_blob - tok), p->tok_offsets[vocab],
                  tok_len)) {
        fprintf(stderr, "error: token blob out of bounds\n"); return -1;
    }
    if (!have_cls || !have_sep || !have_unk) {
        fprintf(stderr, "error: tokenizer lacks [CLS]/[SEP]/[UNK]\n");
        return -1;
    }
    return 0;
}

static int pack_load(Pack *p, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(fd, &st) < 0 || st.st_size < 128) {
        fprintf(stderr, "error: pack too small\n"); close(fd); return -1;
    }
    p->size = (size_t)st.st_size;
    void *m = mmap(NULL, p->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { perror("mmap"); return -1; }
    return pack_load_mem(p, (const uint8_t *)m, p->size);
}

/* ---------- matvec (same code/order as llm_host.c) ---------- */
#if defined(__SSE2__)
static __m128 cvt_i8x4(__m128i v) {
    __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(), v);
    __m128i words = _mm_unpacklo_epi8(v, sign);
    __m128i wsign = _mm_cmpgt_epi16(_mm_setzero_si128(), words);
    return _mm_cvtepi32_ps(_mm_unpacklo_epi16(words, wsign));
}
#define Q_CHUNK(acc, bytes16, xb, off) do { \
    __m128 qv = cvt_i8x4(_mm_srli_si128((bytes16), (off))); \
    (acc) = _mm_add_ps((acc), _mm_mul_ps(qv, _mm_loadu_ps((xb) + (off)))); \
} while (0)
#endif

static void matvec_q8(float *restrict out, const Tensor *w,
                      const float *restrict x, int rows, int cols) {
    int blocks = cols / 32;
    const uint8_t *rowp = w->data;
    for (int r = 0; r < rows; r++) {
        float sum = 0;
        const uint8_t *bp = rowp;
        for (int b = 0; b < blocks; b++, bp += 34) {
            uint16_t hb; memcpy(&hb, bp, 2);
            float scale = f16_to_f32(hb);
            const float *xb = x + b * 32;
#if defined(__SSE2__)
            __m128 acc = _mm_setzero_ps();
            __m128i lo = _mm_loadu_si128((const __m128i *)(bp + 2));
            __m128i hi = _mm_loadu_si128((const __m128i *)(bp + 18));
            Q_CHUNK(acc, lo, xb, 0);  Q_CHUNK(acc, lo, xb, 4);
            Q_CHUNK(acc, lo, xb, 8);  Q_CHUNK(acc, lo, xb, 12);
            Q_CHUNK(acc, hi, xb + 16, 0);  Q_CHUNK(acc, hi, xb + 16, 4);
            Q_CHUNK(acc, hi, xb + 16, 8);  Q_CHUNK(acc, hi, xb + 16, 12);
            float s4[4]; _mm_storeu_ps(s4, acc);
            sum += scale * ((s4[0] + s4[1]) + (s4[2] + s4[3]));
#else
            const int8_t *q = (const int8_t *)(bp + 2);
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < 32; i += 4) {
                s0 += q[i] * xb[i];         s1 += q[i + 1] * xb[i + 1];
                s2 += q[i + 2] * xb[i + 2]; s3 += q[i + 3] * xb[i + 3];
            }
            sum += scale * ((s0 + s1) + (s2 + s3));
#endif
        }
        out[r] = sum;
        rowp += (size_t)blocks * 34;
    }
}

static void matvec_q4(float *restrict out, const Tensor *w,
                      const float *restrict x, int rows, int cols) {
    int blocks = cols / 32;
    const uint8_t *rowp = w->data;
    for (int r = 0; r < rows; r++) {
        float sum = 0;
        const uint8_t *bp = rowp;
        for (int b = 0; b < blocks; b++, bp += 18) {
            uint16_t hb; memcpy(&hb, bp, 2);
            float scale = f16_to_f32(hb);
            const float *xb = x + b * 32;
#if defined(__SSE2__)
            __m128i qs = _mm_loadu_si128((const __m128i *)(bp + 2));
            __m128i mask = _mm_set1_epi8(0x0F);
            __m128i eight = _mm_set1_epi8(8);
            __m128i lo = _mm_sub_epi8(_mm_and_si128(qs, mask), eight);
            __m128i hi = _mm_sub_epi8(
                _mm_and_si128(_mm_srli_epi16(qs, 4), mask), eight);
            __m128 acc = _mm_setzero_ps();
            Q_CHUNK(acc, lo, xb, 0);  Q_CHUNK(acc, lo, xb, 4);
            Q_CHUNK(acc, lo, xb, 8);  Q_CHUNK(acc, lo, xb, 12);
            Q_CHUNK(acc, hi, xb + 16, 0);  Q_CHUNK(acc, hi, xb + 16, 4);
            Q_CHUNK(acc, hi, xb + 16, 8);  Q_CHUNK(acc, hi, xb + 16, 12);
            float s4[4]; _mm_storeu_ps(s4, acc);
            sum += scale * ((s4[0] + s4[1]) + (s4[2] + s4[3]));
#else
            const uint8_t *qs = bp + 2;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < 32; i += 4) {
                int q0 = ((i < 16 ? (qs[i] & 0x0F) : (qs[i - 16] >> 4)) - 8);
                int q1 = ((i + 1 < 16 ? (qs[i + 1] & 0x0F)
                                      : (qs[i + 1 - 16] >> 4)) - 8);
                int q2 = ((i + 2 < 16 ? (qs[i + 2] & 0x0F)
                                      : (qs[i + 2 - 16] >> 4)) - 8);
                int q3 = ((i + 3 < 16 ? (qs[i + 3] & 0x0F)
                                      : (qs[i + 3 - 16] >> 4)) - 8);
                s0 += q0 * xb[i];     s1 += q1 * xb[i + 1];
                s2 += q2 * xb[i + 2]; s3 += q3 * xb[i + 3];
            }
            sum += scale * ((s0 + s1) + (s2 + s3));
#endif
        }
        out[r] = sum;
        rowp += (size_t)blocks * 18;
    }
}

static void matvec(float *out, const Tensor *w, const float *x,
                   int rows, int cols) {
    if (w->dtype == 2) matvec_q4(out, w, x, rows, cols);
    else matvec_q8(out, w, x, rows, cols);
}

/* out[cols] += dequantized row `row` of embedding matrix w */
static void embed_add(float *out, const Tensor *w, int row, int cols) {
    if (w->dtype == 2) {
        const uint8_t *bp = w->data + (size_t)row * (cols / 32) * 18;
        for (int b = 0; b < cols / 32; b++, bp += 18) {
            uint16_t hb; memcpy(&hb, bp, 2);
            float scale = f16_to_f32(hb);
            const uint8_t *qs = bp + 2;
            for (int i = 0; i < 16; i++) {
                out[b * 32 + i] += ((qs[i] & 0x0F) - 8) * scale;
                out[b * 32 + i + 16] += ((qs[i] >> 4) - 8) * scale;
            }
        }
        return;
    }
    const uint8_t *bp = w->data + (size_t)row * (cols / 32) * 34;
    for (int b = 0; b < cols / 32; b++, bp += 34) {
        uint16_t hb; memcpy(&hb, bp, 2);
        float scale = f16_to_f32(hb);
        const int8_t *q = (const int8_t *)(bp + 2);
        for (int i = 0; i < 32; i++) out[b * 32 + i] += q[i] * scale;
    }
}

/* ---------- WordPiece tokenizer ---------- */
/* vocab hash: token bytes -> id, open addressing */
typedef struct { uint32_t hash; int id; int used; } VocabEnt;
static VocabEnt *vocab_hash;
static uint32_t vocab_hash_size;
static const Pack *g_pack;

static uint32_t fnv1a(const uint8_t *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 16777619u; }
    return h;
}
static void vocab_hash_build(const Pack *p) {
    g_pack = p;
    vocab_hash_size = 1;
    while ((uint64_t)vocab_hash_size < (uint64_t)p->vocab * 3)
        vocab_hash_size <<= 1;
    vocab_hash = xcalloc(vocab_hash_size, sizeof(VocabEnt));
    for (int id = 0; id < p->vocab; id++) {
        const uint8_t *tok = p->tok_blob + p->tok_offsets[id];
        size_t len = p->tok_offsets[id + 1] - p->tok_offsets[id];
        uint32_t h = fnv1a(tok, len);
        uint32_t slot = h & (vocab_hash_size - 1);
        while (vocab_hash[slot].used) slot = (slot + 1) & (vocab_hash_size - 1);
        vocab_hash[slot].hash = h;
        vocab_hash[slot].id = id;
        vocab_hash[slot].used = 1;
    }
}
static int vocab_lookup(const uint8_t *s, size_t n) {
    uint32_t h = fnv1a(s, n);
    uint32_t slot = h & (vocab_hash_size - 1);
    while (vocab_hash[slot].used) {
        int id = vocab_hash[slot].id;
        size_t len = g_pack->tok_offsets[id + 1] - g_pack->tok_offsets[id];
        if (vocab_hash[slot].hash == h && len == n &&
            memcmp(g_pack->tok_blob + g_pack->tok_offsets[id], s, n) == 0)
            return id;
        slot = (slot + 1) & (vocab_hash_size - 1);
    }
    return -1;
}

static int utf8_decode(const uint8_t *s, size_t n, uint32_t *cp) {
    if (n == 0) { *cp = 0; return 0; }
    uint8_t c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    int len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
    if (len == 1 || (size_t)len > n) { *cp = 0xFFFD; return 1; }
    uint32_t v = c & (0x7F >> len);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = 0xFFFD; return 1; }
        v = (v << 6) | (s[i] & 0x3F);
    }
    *cp = v;
    return len;
}
static int utf8_encode(uint32_t cp, uint8_t *out) {
    if (cp < 0x80) { out[0] = cp; return 1; }
    if (cp < 0x800) {
        out[0] = 0xC0 | (cp >> 6); out[1] = 0x80 | (cp & 0x3F); return 2;
    }
    if (cp < 0x10000) {
        out[0] = 0xE0 | (cp >> 12); out[1] = 0x80 | ((cp >> 6) & 0x3F);
        out[2] = 0x80 | (cp & 0x3F); return 3;
    }
    out[0] = 0xF0 | (cp >> 18); out[1] = 0x80 | ((cp >> 12) & 0x3F);
    out[2] = 0x80 | ((cp >> 6) & 0x3F); out[3] = 0x80 | (cp & 0x3F);
    return 4;
}
/* BERT uncased: lowercase + strip accents (approximation of NFD+Mn-drop
 * for Latin/Greek/Cyrillic; combining marks dropped). Returns 0 to drop. */
static uint32_t normalize_cp(uint32_t cp) {
    if (cp >= 0x300 && cp <= 0x36F) return 0;          /* combining marks */
    if (cp >= 'A' && cp <= 'Z') cp += 32;
    else if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) cp += 32;  /* À-Þ */
    else if (cp >= 0x391 && cp <= 0x3A1) cp += 32;     /* Greek caps */
    else if (cp >= 0x3A3 && cp <= 0x3AB) cp += 32;
    else if (cp >= 0x410 && cp <= 0x42F) cp += 32;     /* Cyrillic caps */
    /* strip accents from precomposed Latin letters */
    if (cp >= 0xE0 && cp <= 0xE5) return 'a';
    if (cp == 0xE6) return cp;                          /* æ kept */
    if (cp == 0xE7) return 'c';
    if (cp >= 0xE8 && cp <= 0xEB) return 'e';
    if (cp >= 0xEC && cp <= 0xEF) return 'i';
    if (cp == 0xF0) return cp;                          /* ð kept */
    if (cp == 0xF1) return 'n';
    if (cp >= 0xF2 && cp <= 0xF6) return 'o';
    if (cp == 0xF8) return 'o';
    if (cp >= 0xF9 && cp <= 0xFC) return 'u';
    if (cp == 0xFD || cp == 0xFF) return 'y';
    if (cp == 0xFE) return cp;                          /* þ kept */
    if (cp >= 0x100 && cp <= 0x17F) {                   /* Latin Extended-A */
        static const char base[] =
            "aaaaaa" "cc" "cccc" "dddd" "eeeee" "eeee" "gggg" "gggg"
            "hhhh" "iiiiii" "ii" "jj" "kk" "llllll" "ll" "nnnnnn" "nn"
            "oooooo" "oo" "rrrrrr" "ssss" "ssss" "tttt" "tt"
            "uuuuuu" "uuuu" "yy" "zzzzzz" "s";
        uint32_t idx = cp - 0x100;
        if (idx < sizeof(base) - 1 && base[idx]) return (uint8_t)base[idx];
    }
    return cp;
}
static int cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == 0x0B || cp == 0x0C || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
static int cp_is_punct(uint32_t cp) {
    if (cp < 0x80)
        return strchr("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", (int)cp) != NULL;
    if (cp >= 0x2000 && cp <= 0x206F) return 1;   /* general punctuation */
    if (cp >= 0x3000 && cp <= 0x303F) return 1;   /* CJK punctuation */
    if (cp >= 0xFF01 && cp <= 0xFF0F) return 1;
    if (cp >= 0xFF1A && cp <= 0xFF20) return 1;
    if (cp >= 0xFF3B && cp <= 0xFF40) return 1;
    if (cp >= 0xFF5B && cp <= 0xFF65) return 1;
    if (cp == 0xA1 || cp == 0xAB || cp == 0xBB || cp == 0xBF) return 1;
    return 0;
}

typedef struct { uint32_t *ids; int n, cap; } IdVec;
static void idvec_push(IdVec *v, uint32_t id) {
    if (v->n == v->cap) {
        v->cap = v->cap ? v->cap * 2 : 64;
        v->ids = realloc(v->ids, v->cap * sizeof(uint32_t));
        if (!v->ids) { fprintf(stderr, "error: out of memory\n"); exit(1); }
    }
    v->ids[v->n++] = id;
}

/* WordPiece-encode one basic-token word (normalized UTF-8 bytes). */
static void wordpiece_word(const uint8_t *word, size_t n, int unk_id,
                           IdVec *out) {
    /* BERT: words longer than 100 chars -> [UNK]; bytes approximate chars */
    if (n > 100) { idvec_push(out, unk_id); return; }
    uint32_t sub[128];
    int nsub = 0;
    size_t start = 0;
    while (start < n) {
        size_t end = n;
        int found = -1;
        while (end > start) {
            uint8_t cand[104];
            size_t clen = 0;
            if (start > 0) { cand[0] = '#'; cand[1] = '#'; clen = 2; }
            memcpy(cand + clen, word + start, end - start);
            clen += end - start;
            found = vocab_lookup(cand, clen);
            if (found >= 0) break;
            end--;
        }
        if (found < 0) { idvec_push(out, unk_id); return; }
        sub[nsub++] = found;
        start = end;
    }
    for (int i = 0; i < nsub; i++) idvec_push(out, sub[i]);
}

static void encode_text(const Pack *p, const char *text, IdVec *out) {
    int cls = vocab_lookup((const uint8_t *)"[CLS]", 5);
    int sep = vocab_lookup((const uint8_t *)"[SEP]", 5);
    int unk = vocab_lookup((const uint8_t *)"[UNK]", 5);
    idvec_push(out, cls);
    const uint8_t *s = (const uint8_t *)text;
    size_t n = strlen(text);
    /* basic tokenize into normalized words; punctuation is its own word */
    uint8_t *word = malloc(n * 2 + 8);
    size_t wlen = 0;
    for (size_t i = 0; i < n; ) {
        uint32_t cp; int len = utf8_decode(s + i, n - i, &cp);
        i += len;
        cp = normalize_cp(cp);
        if (cp == 0) continue;
        if (cp_is_space(cp)) {
            if (wlen) { wordpiece_word(word, wlen, unk, out); wlen = 0; }
        } else if (cp_is_punct(cp)) {
            if (wlen) { wordpiece_word(word, wlen, unk, out); wlen = 0; }
            uint8_t buf[4];
            int bl = utf8_encode(cp, buf);
            wordpiece_word(buf, bl, unk, out);
        } else {
            wlen += utf8_encode(cp, word + wlen);
        }
    }
    if (wlen) wordpiece_word(word, wlen, unk, out);
    free(word);
    idvec_push(out, sep);
    (void)p;
}

/* ---------- BERT forward ---------- */
static void layernorm(float *x, const Tensor *w, const Tensor *b,
                      int n, float eps) {
    const float *wv = (const float *)w->data;
    const float *bv = (const float *)b->data;
    double mu = 0;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;
    double var = 0;
    for (int i = 0; i < n; i++) { double d = x[i] - mu; var += d * d; }
    var /= n;
    float scale = 1.0f / sqrtf((float)(var + eps));
    for (int i = 0; i < n; i++) x[i] = (x[i] - (float)mu) * scale * wv[i] + bv[i];
}

/* y[n x rows] = x[n x cols] * W^T + bias, per token row */
static void linear(float *y, const float *x, const Tensor *w,
                   const Tensor *bias, int n, int rows, int cols) {
    const float *bv = bias ? (const float *)bias->data : NULL;
    for (int t = 0; t < n; t++) {
        matvec(y + (size_t)t * rows, w, x + (size_t)t * cols, rows, cols);
        if (bv)
            for (int i = 0; i < rows; i++) y[(size_t)t * rows + i] += bv[i];
    }
}

typedef struct {
    const Pack *p;
    const Tensor *emb_word, *emb_pos, *emb_type, *emb_norm_w, *emb_norm_b;
    const Tensor *q[64], *q_b[64], *k[64], *k_b[64], *v[64], *v_b[64];
    const Tensor *attn_out[64], *attn_out_b[64];
    const Tensor *attn_norm_w[64], *attn_norm_b[64];
    const Tensor *ffn_in[64], *ffn_in_b[64], *ffn_out[64], *ffn_out_b[64];
    const Tensor *ffn_norm_w[64], *ffn_norm_b[64];
} Bert;

static int bert_init(Bert *m, const Pack *p) {
    memset(m, 0, sizeof(*m));
    m->p = p;
    if (p->n_layers > 64) return -1;
    m->emb_word = find_tensor(p, "embed.word");
    m->emb_pos = find_tensor(p, "embed.pos");
    m->emb_type = find_tensor(p, "embed.type");
    m->emb_norm_w = find_tensor(p, "embed.norm_w");
    m->emb_norm_b = find_tensor(p, "embed.norm_b");
    if (!m->emb_word || !m->emb_pos || !m->emb_type ||
        !m->emb_norm_w || !m->emb_norm_b) return -1;
    if (expect2(m->emb_word, p->vocab, p->hidden, 1, "embed.word") ||
        m->emb_pos->ndims != 2 ||
        (int)m->emb_pos->dims[0] < p->max_ctx ||
        (int)m->emb_pos->dims[1] != p->hidden ||
        (m->emb_pos->dtype != 0 && m->emb_pos->dtype != 2) ||
        m->emb_type->ndims != 2 || (int)m->emb_type->dims[0] < 2 ||
        (int)m->emb_type->dims[1] != p->hidden ||
        (m->emb_type->dtype != 0 && m->emb_type->dtype != 2) ||
        expect1(m->emb_norm_w, p->hidden, "embed.norm_w") ||
        expect1(m->emb_norm_b, p->hidden, "embed.norm_b")) {
        fprintf(stderr, "error: embedding tensor shape/dtype mismatch\n");
        return -1;
    }
    char name[32];
    for (int i = 0; i < p->n_layers; i++) {
#define GET(dst, suffix) do { \
        snprintf(name, sizeof(name), "L%02d.%s", i, suffix); \
        m->dst[i] = find_tensor(p, name); \
        if (!m->dst[i]) { fprintf(stderr, "error: missing %s\n", name); return -1; } \
    } while (0)
        GET(q, "q"); GET(q_b, "q_b"); GET(k, "k"); GET(k_b, "k_b");
        GET(v, "v"); GET(v_b, "v_b");
        GET(attn_out, "attn_out"); GET(attn_out_b, "attn_out_b");
        GET(attn_norm_w, "attn_norm_w"); GET(attn_norm_b, "attn_norm_b");
        GET(ffn_in, "ffn_in"); GET(ffn_in_b, "ffn_in_b");
        GET(ffn_out, "ffn_out"); GET(ffn_out_b, "ffn_out_b");
        GET(ffn_norm_w, "ffn_norm_w"); GET(ffn_norm_b, "ffn_norm_b");
#undef GET
        {
            char nm[32];
#define EXP2(field, rows, cols, suffix) do {             snprintf(nm, sizeof(nm), "L%02d.%s", i, suffix);             if (expect2(m->field[i], rows, cols, 1, nm)) return -1;         } while (0)
#define EXP1(field, n_, suffix) do {             snprintf(nm, sizeof(nm), "L%02d.%s", i, suffix);             if (expect1(m->field[i], n_, nm)) return -1;         } while (0)
            EXP2(q, p->hidden, p->hidden, "q");
            EXP2(k, p->hidden, p->hidden, "k");
            EXP2(v, p->hidden, p->hidden, "v");
            EXP2(attn_out, p->hidden, p->hidden, "attn_out");
            EXP2(ffn_in, p->ffn, p->hidden, "ffn_in");
            EXP2(ffn_out, p->hidden, p->ffn, "ffn_out");
            EXP1(q_b, p->hidden, "q_b"); EXP1(k_b, p->hidden, "k_b");
            EXP1(v_b, p->hidden, "v_b");
            EXP1(attn_out_b, p->hidden, "attn_out_b");
            EXP1(attn_norm_w, p->hidden, "attn_norm_w");
            EXP1(attn_norm_b, p->hidden, "attn_norm_b");
            EXP1(ffn_in_b, p->ffn, "ffn_in_b");
            EXP1(ffn_out_b, p->hidden, "ffn_out_b");
            EXP1(ffn_norm_w, p->hidden, "ffn_norm_w");
            EXP1(ffn_norm_b, p->hidden, "ffn_norm_b");
#undef EXP2
#undef EXP1
        }
    }
    return 0;
}

/* Embed ids -> out[hidden], pooled (mean, or CLS if pack flag 4)
 * + L2-normalized, per the model's sentence-transformers pipeline. */
static void bert_embed(Bert *m, const uint32_t *ids, int n, float *out) {
    const Pack *p = m->p;
    int H = p->hidden, hd = p->head_dim, nh = p->n_heads;
    if (n < 1) n = 1;
    if (n > p->max_ctx) n = p->max_ctx;
    float *x = xcalloc((size_t)n * H, sizeof(float));
    float *q = xmalloc((size_t)n * H * sizeof(float));
    float *k = xmalloc((size_t)n * H * sizeof(float));
    float *v = xmalloc((size_t)n * H * sizeof(float));
    float *ctx = xmalloc((size_t)n * H * sizeof(float));
    float *tmp = xmalloc((size_t)n * H * sizeof(float));
    float *hb = xmalloc((size_t)n * p->ffn * sizeof(float));
    float *scores = xmalloc(n * sizeof(float));
    for (int t = 0; t < n; t++) {
        float *row = x + (size_t)t * H;
        embed_add(row, m->emb_word,
                  ids[t] < (uint32_t)p->vocab ? (int)ids[t] : 0, H);
        embed_add(row, m->emb_pos, t, H);
        embed_add(row, m->emb_type, 0, H);
        layernorm(row, m->emb_norm_w, m->emb_norm_b, H, p->norm_eps);
    }
    float scale = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < p->n_layers; l++) {
        linear(q, x, m->q[l], m->q_b[l], n, H, H);
        linear(k, x, m->k[l], m->k_b[l], n, H, H);
        linear(v, x, m->v[l], m->v_b[l], n, H, H);
        for (int h = 0; h < nh; h++) {
            for (int i = 0; i < n; i++) {
                const float *qh = q + (size_t)i * H + h * hd;
                float maxv = -1e30f;
                for (int j = 0; j < n; j++) {
                    const float *kh = k + (size_t)j * H + h * hd;
                    float dot = 0;
                    for (int d = 0; d < hd; d++) dot += qh[d] * kh[d];
                    scores[j] = dot * scale;
                    if (scores[j] > maxv) maxv = scores[j];
                }
                float denom = 0;
                for (int j = 0; j < n; j++) {
                    scores[j] = expf(scores[j] - maxv);
                    denom += scores[j];
                }
                float *outh = ctx + (size_t)i * H + h * hd;
                for (int d = 0; d < hd; d++) outh[d] = 0;
                for (int j = 0; j < n; j++) {
                    float w = scores[j] / denom;
                    const float *vh = v + (size_t)j * H + h * hd;
                    for (int d = 0; d < hd; d++) outh[d] += w * vh[d];
                }
            }
        }
        linear(tmp, ctx, m->attn_out[l], m->attn_out_b[l], n, H, H);
        for (int t = 0; t < n; t++) {
            float *row = x + (size_t)t * H;
            for (int i = 0; i < H; i++) row[i] += tmp[(size_t)t * H + i];
            layernorm(row, m->attn_norm_w[l], m->attn_norm_b[l], H, p->norm_eps);
        }
        linear(hb, x, m->ffn_in[l], m->ffn_in_b[l], n, p->ffn, H);
        for (size_t i = 0; i < (size_t)n * p->ffn; i++) {
            float g = hb[i];
            hb[i] = 0.5f * g * (1.0f + erff(g / sqrtf(2.0f))); /* exact GELU */
        }
        linear(tmp, hb, m->ffn_out[l], m->ffn_out_b[l], n, H, p->ffn);
        for (int t = 0; t < n; t++) {
            float *row = x + (size_t)t * H;
            for (int i = 0; i < H; i++) row[i] += tmp[(size_t)t * H + i];
            layernorm(row, m->ffn_norm_w[l], m->ffn_norm_b[l], H, p->norm_eps);
        }
    }
    if (p->flags & 4) { /* CLS pooling (bge): first token row */
        for (int i = 0; i < H; i++) out[i] = x[i];
    } else {            /* mean pooling (MiniLM) */
        for (int i = 0; i < H; i++) out[i] = 0;
        for (int t = 0; t < n; t++)
            for (int i = 0; i < H; i++) out[i] += x[(size_t)t * H + i];
        for (int i = 0; i < H; i++) out[i] /= n;
    }
    double norm = 0;
    for (int i = 0; i < H; i++) norm += (double)out[i] * out[i];
    norm = sqrt(norm);
    for (int i = 0; i < H; i++) out[i] = (float)(out[i] / norm);
    free(x); free(q); free(k); free(v); free(ctx); free(tmp); free(hb);
    free(scores);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <pack> \"sentence\" [\"sentence\" ...]\n",
                argv[0]);
        return 2;
    }
    Pack pack;
    double t0 = now_s();
    if (pack_load(&pack, argv[1]) < 0) return 1;
    vocab_hash_build(&pack);
    Bert bert;
    if (bert_init(&bert, &pack) < 0) return 1;
    fprintf(stderr, "bert pack: v%d flags=%d pooling=%s %d layers "
            "hidden=%d heads=%d vocab=%d tensors=%d (all CRC ok) "
            "load=%.3fs\n", pack.version, pack.flags,
            (pack.flags & 4) ? "cls" : "mean",
            pack.n_layers, pack.hidden, pack.n_heads, pack.vocab,
            pack.n_tensors, now_s() - t0);
    int nsent = argc - 2;
    float *embs = xmalloc((size_t)nsent * pack.hidden * sizeof(float));
    for (int s = 0; s < nsent; s++) {
        IdVec ids = {0};
        encode_text(&pack, argv[2 + s], &ids);
        if (ids.n > pack.max_ctx) ids.n = pack.max_ctx;
        double t_e = now_s();
        bert_embed(&bert, ids.ids, ids.n, embs + (size_t)s * pack.hidden);
        double dt = now_s() - t_e;
        printf("'%s'\n  ids=[", argv[2 + s]);
        for (int i = 0; i < ids.n; i++) printf("%s%u", i ? ", " : "", ids.ids[i]);
        printf("]\n  toks=[");
        for (int i = 0; i < ids.n; i++) {
            uint32_t a = pack.tok_offsets[ids.ids[i]];
            uint32_t len = pack.tok_offsets[ids.ids[i] + 1] - a;
            printf("%s'%.*s'", i ? ", " : "", (int)len, pack.tok_blob + a);
        }
        float *e = embs + (size_t)s * pack.hidden;
        double norm = 0;
        for (int i = 0; i < pack.hidden; i++) norm += (double)e[i] * e[i];
        printf("]\n  emb[:4]=[%.4f %.4f %.4f %.4f] norm=%.4f (%.3fs)\n",
               e[0], e[1], e[2], e[3], sqrt(norm), dt);
        free(ids.ids);
    }
    if (nsent > 1) {
        printf("cosine similarity:\n");
        for (int i = 0; i < nsent; i++) {
            printf("  ");
            for (int j = 0; j < nsent; j++) {
                double dot = 0;
                for (int d = 0; d < pack.hidden; d++)
                    dot += (double)embs[(size_t)i * pack.hidden + d] *
                           embs[(size_t)j * pack.hidden + d];
                printf("%.6f%s", dot, j + 1 < nsent ? " " : "");
            }
            printf("\n");
        }
    }
    return 0;
}
