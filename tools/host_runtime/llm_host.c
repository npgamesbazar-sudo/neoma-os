/* Noema v1.4 "Open Mind" — host LLM runtime prototype (single file).
 *
 * Loads a .noempack (see tools/convert_pack.py for the format spec),
 * memory-maps it read-only, verifies every tensor CRC32, and runs a
 * Llama-style decoder: RMSNorm, RoPE (rotate-half, HF layout), GQA
 * attention with KV cache, SwiGLU MLP, tied embedding head, Q8_0/Q4_0
 * weights dequantized on the fly in matvec (SSE2 path when __SSE2__,
 * scalar fallback otherwise; both use identical float summation order).
 * Byte-BPE tokenizer
 * (GPT-2-style pre-tokenization + Digits split) is read from the pack.
 *
 * Porting deltas to ring-3 user/llm_service.c:
 *  - replace mmap/open with the model-store window mapping (weights stay
 *    read-only shared pages; this file never writes through pack pointers)
 *  - replace malloc buffers with fixed arena carve-outs (sizes are all
 *    derived from the pack header; KV cache is the only ctx-sized alloc)
 *  - replace printf/clock_gettime with IPC streaming + kernel ticks
 *  - merge hash table (~2 MiB) can shrink to binary search over a
 *    pair-sorted merge array if arena is tight
 *  - math used: expf, sqrtf, cosf/sinf (RoPE table can be precomputed
 *    per position or iteratively), no other libm/libc exotica
 *
 * Usage:
 *   llm_host <pack> "<prompt>" <max_tokens> [--temp T] [--seed N] [--raw] [--no-think]
 *   llm_host --encode <pack> "<text>"     print token ids
 *   llm_host --roundtrip <pack> "<text>"  encode, decode, compare
 *   llm_host --score <pack> "<text>"      teacher-forced avg NLL/perplexity
 * Default prompt wrap is the model's ChatML template (system SmolLM).
 * Generated text goes to stdout; stats to stderr.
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

/* ---------- little-endian readers (alignment-safe) ---------- */
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float rdf32(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int exp = (h >> 10) & 0x1F;
    if (exp != 0 && exp != 31) { /* normal: fast path, identical result */
        uint32_t bits = sign | ((uint32_t)(exp + 112) << 23) |
                        ((uint32_t)(h & 0x3FF) << 13);
        float f; memcpy(&f, &bits, 4); return f;
    }
    uint32_t frac = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else { /* subnormal: normalize */
            exp = 1;
            while (!(frac & 0x400)) { frac <<= 1; exp--; }
            frac &= 0x3FF;
            bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

/* ---------- CRC32 (IEEE) ---------- */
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
    int version, flags; /* v2 flags: 1=attn q/k/v bias, 2=qk-norm */
    float rope_theta, norm_eps;
    int tied, bos_id, eos_id, im_start_id, im_end_id;
    Tensor *tensors;
    int n_tensors;
    /* tokenizer */
    const uint8_t *tok;         /* section start */
    uint32_t n_merges;
    const uint32_t *byte_token_id;   /* [256], 0xFFFFFFFF = missing */
    const uint32_t *tok_offsets;     /* [vocab+1] */
    const uint8_t *special_bitmap;
    const uint8_t *tok_blob;
    const uint8_t *merges;           /* n_merges * {u32 left,right,merged} */
} Pack;


/* ---------- pack validation (fuzz-hardened, see fuzz/README.md) ----------
 * Packs may come from `ai pull` (untrusted bytes, self-consistent CRCs
 * prove nothing about sanity), so every header/dir/tokenizer field is
 * range-checked with overflow-safe arithmetic before any pointer is
 * formed from it, and tensor dims/lengths must match the config exactly
 * before matvec/dequant ever reads them. Limits are generous vs the
 * catalogue (max: 32 layers, hidden 1024, ffn 4864, vocab 151936,
 * ctx 32768, 311 tensors, 151387 merges) but bounded. */
#define PACK_MAX_LAYERS   128
#define PACK_MAX_HIDDEN   16384
#define PACK_MAX_FFN      65536
#define PACK_MAX_HEADS    256
#define PACK_MAX_HEAD_DIM 512
#define PACK_MAX_VOCAB    1048576
#define PACK_MAX_CTX      131072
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

/* exact token-bytes lookup (special tokens like <think>); -1 if absent */
static int find_token(const Pack *p, const char *text) {
    size_t n = strlen(text);
    for (int i = 0; i < p->vocab; i++) {
        uint32_t a = p->tok_offsets[i], b = p->tok_offsets[i + 1];
        if (b - a == n && memcmp(p->tok_blob + a, text, n) == 0) return i;
    }
    return -1;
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
    /* Read config as u32 and range-check before narrowing to int, so
     * 0x80000000-style values cannot become negative dimensions. */
    uint32_t arch = rd32(b + 16), layers = rd32(b + 20),
             hidden = rd32(b + 24), ffn = rd32(b + 28),
             heads = rd32(b + 32), kv_heads = rd32(b + 36),
             head_dim = rd32(b + 40), vocab = rd32(b + 44),
             max_ctx = rd32(b + 48);
    p->rope_theta = rdf32(b + 52); p->norm_eps = rdf32(b + 56);
    uint32_t tied = rd32(b + 60), bos = rd32(b + 64), eos = rd32(b + 68),
             im_start = rd32(b + 72), im_end = rd32(b + 76);
    uint64_t dir_off = rd64(b + 80);
    uint32_t n_tensors = rd32(b + 88);
    uint32_t flags = rd32(b + 92);
    uint64_t tok_off = rd64(b + 96), tok_len = rd64(b + 104);
    uint64_t man_off = rd64(b + 112), man_len = rd64(b + 120);
    if (arch != 1 && arch != 3 && arch != 4) {
        fprintf(stderr, "error: arch %u not a decoder pack "
                "(1=llama 3=qwen2 4=qwen3)\n", arch);
        return -1;
    }
    if (layers < 1 || layers > PACK_MAX_LAYERS ||
        hidden < 32 || hidden > PACK_MAX_HIDDEN || hidden % 32 != 0 ||
        ffn < 32 || ffn > PACK_MAX_FFN || ffn % 32 != 0 ||
        heads < 1 || heads > PACK_MAX_HEADS ||
        kv_heads < 1 || kv_heads > heads || heads % kv_heads != 0 ||
        head_dim < 2 || head_dim > PACK_MAX_HEAD_DIM || head_dim % 2 != 0 ||
        (uint64_t)heads * head_dim > 32768 ||
        ((uint64_t)heads * head_dim) % 32 != 0 ||
        (uint64_t)kv_heads * head_dim > 32768 ||
        vocab < 1 || vocab > PACK_MAX_VOCAB ||
        max_ctx < 1 || max_ctx > PACK_MAX_CTX ||
        n_tensors < 1 || n_tensors > PACK_MAX_TENSORS || tied > 1 ||
        bos >= vocab || eos >= vocab || im_start >= vocab ||
        im_end >= vocab ||
        !isfinite(p->rope_theta) || p->rope_theta <= 0 ||
        p->rope_theta > 1e9f ||
        !isfinite(p->norm_eps) || p->norm_eps <= 0 || p->norm_eps >= 1) {
        fprintf(stderr, "error: pack config out of range "
                "(layers=%u hidden=%u ffn=%u heads=%u/%u head_dim=%u "
                "vocab=%u ctx=%u tensors=%u)\n",
                layers, hidden, ffn, heads, kv_heads, head_dim, vocab,
                max_ctx, n_tensors);
        return -1;
    }
    uint32_t flags_allowed = arch == 3 ? 1u : arch == 4 ? 2u : 0u;
    if ((p->version == 1 && flags != 0) || (flags & ~flags_allowed)) {
        fprintf(stderr, "error: pack flags %u invalid for arch %u v%d\n",
                flags, arch, p->version);
        return -1;
    }
    p->arch = arch; p->n_layers = layers; p->hidden = hidden;
    p->ffn = ffn; p->n_heads = heads; p->kv_heads = kv_heads;
    p->head_dim = head_dim; p->vocab = vocab; p->max_ctx = max_ctx;
    p->tied = tied; p->bos_id = bos; p->eos_id = eos;
    p->im_start_id = im_start; p->im_end_id = im_end;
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
    /* tokenizer section */
    p->tok = b + tok_off;
    uint64_t tok_min = 16 + 256 * 4 + (uint64_t)(vocab + 1) * 4 +
                       (vocab + 7) / 8;
    if (tok_len < tok_min || rd32(p->tok) != vocab) {
        fprintf(stderr, "error: tokenizer section too small/vocab "
                "mismatch\n");
        return -1;
    }
    p->n_merges = rd32(p->tok + 4);
    if (p->n_merges > PACK_MAX_MERGES) {
        fprintf(stderr, "error: merges count %u out of range\n",
                p->n_merges);
        return -1;
    }
    p->byte_token_id = (const uint32_t *)(p->tok + 16);
    p->tok_offsets = (const uint32_t *)(p->tok + 16 + 256 * 4);
    p->special_bitmap = p->tok + 16 + 256 * 4 + (size_t)(vocab + 1) * 4;
    p->tok_blob = p->special_bitmap + (vocab + 7) / 8;
    for (int i = 0; i < 256; i++)
        if (p->byte_token_id[i] != 0xFFFFFFFFu &&
            p->byte_token_id[i] >= vocab) {
            fprintf(stderr, "error: byte_token_id[%d] out of range\n", i);
            return -1;
        }
    /* bpe_chunk expands missing bytes to U+FFFD; its bytes must exist */
    if (p->byte_token_id[0xEF] == 0xFFFFFFFFu ||
        p->byte_token_id[0xBF] == 0xFFFFFFFFu ||
        p->byte_token_id[0xBD] == 0xFFFFFFFFu) {
        fprintf(stderr, "error: tokenizer lacks U+FFFD byte tokens\n");
        return -1;
    }
    if (p->tok_offsets[0] != 0) {
        fprintf(stderr, "error: token offsets do not start at 0\n");
        return -1;
    }
    for (uint32_t i = 0; i < vocab; i++) {
        uint32_t a = p->tok_offsets[i], c = p->tok_offsets[i + 1];
        if (c < a || c - a > PACK_MAX_TOKEN_LEN) {
            fprintf(stderr, "error: token %u offsets non-monotonic/"
                    "too long\n", i);
            return -1;
        }
    }
    uint32_t blob_len = p->tok_offsets[vocab];
    p->merges = p->tok_blob + blob_len;
    if (!range_ok((uint64_t)(p->merges - p->tok),
                  (uint64_t)p->n_merges * 12, tok_len)) {
        fprintf(stderr, "error: merges out of bounds\n"); return -1;
    }
    for (uint32_t r = 0; r < p->n_merges; r++) {
        const uint8_t *mm = p->merges + (size_t)r * 12;
        if (rd32(mm) >= vocab || rd32(mm + 4) >= vocab ||
            rd32(mm + 8) >= vocab) {
            fprintf(stderr, "error: merge %u token id out of range\n", r);
            return -1;
        }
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

/* ---------- tokenizer ---------- */
typedef struct { uint64_t key; uint32_t merged, rank; int used; } MergeEnt;
static MergeEnt *merge_hash;
static uint32_t merge_hash_size;

static void merge_hash_build(const Pack *p) {
    merge_hash_size = 1;
    while ((uint64_t)merge_hash_size < (uint64_t)p->n_merges * 3)
        merge_hash_size <<= 1;
    merge_hash = xcalloc(merge_hash_size, sizeof(MergeEnt));
    for (uint32_t r = 0; r < p->n_merges; r++) {
        const uint8_t *m = p->merges + (size_t)r * 12;
        uint64_t key = ((uint64_t)rd32(m) << 32) | rd32(m + 4);
        uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 32) &
                     (merge_hash_size - 1);
        while (merge_hash[h].used) h = (h + 1) & (merge_hash_size - 1);
        merge_hash[h].key = key;
        merge_hash[h].merged = rd32(m + 8);
        merge_hash[h].rank = r;
        merge_hash[h].used = 1;
    }
}
static const MergeEnt *merge_lookup(uint32_t a, uint32_t b) {
    uint64_t key = ((uint64_t)a << 32) | b;
    uint32_t h = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 32) &
                 (merge_hash_size - 1);
    while (merge_hash[h].used) {
        if (merge_hash[h].key == key) return &merge_hash[h];
        h = (h + 1) & (merge_hash_size - 1);
    }
    return NULL;
}

/* UTF-8 decode one codepoint; returns byte length (1 on invalid). */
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
static int cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == 0x0B || cp == 0x0C || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
static int cp_is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
static int cp_is_letter(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return 1;
    if (cp < 0xAA) return 0;
    /* approximation of \p{L}: exclude punctuation/symbol blocks */
    if (cp >= 0x2000 && cp <= 0x2BFF) return 0;   /* punct, symbols, arrows */
    if (cp >= 0x3000 && cp <= 0x303F) return 0;   /* CJK punctuation */
    if (cp >= 0xFF01 && cp <= 0xFF65) return 0;   /* fullwidth punct */
    return 1;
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

/* BPE-encode one pre-token chunk (raw bytes) and append ids. */
static void bpe_chunk(const Pack *p, const uint8_t *bytes, size_t n, IdVec *out) {
    /* expand bytes without a single-byte token to U+FFFD (EF BF BD) */
    uint8_t *exp = malloc(n * 3 + 3);
    size_t en = 0;
    for (size_t i = 0; i < n; i++) {
        if (p->byte_token_id[bytes[i]] == 0xFFFFFFFFu) {
            exp[en++] = 0xEF; exp[en++] = 0xBF; exp[en++] = 0xBD;
        } else exp[en++] = bytes[i];
    }
    uint32_t *sym = malloc((en + 1) * sizeof(uint32_t));
    int ns = 0;
    for (size_t i = 0; i < en; i++)
        if (p->byte_token_id[exp[i]] != 0xFFFFFFFFu)
            sym[ns++] = p->byte_token_id[exp[i]];
    free(exp);
    while (ns > 1) {
        const MergeEnt *best = NULL;
        for (int i = 0; i + 1 < ns; i++) {
            const MergeEnt *e = merge_lookup(sym[i], sym[i + 1]);
            if (e && (!best || e->rank < best->rank)) best = e;
        }
        if (!best) break;
        uint32_t left = (uint32_t)(best->key >> 32), right = (uint32_t)best->key;
        int w = 0;
        for (int i = 0; i < ns; ) {
            if (i + 1 < ns && sym[i] == left && sym[i + 1] == right) {
                sym[w++] = best->merged; i += 2;
            } else sym[w++] = sym[i++];
        }
        ns = w;
    }
    for (int i = 0; i < ns; i++) idvec_push(out, sym[i]);
    free(sym);
}

static int lower_ascii(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (int)cp + 32 : (int)cp;
}

/* Encode text (no special tokens) with GPT-2-style pre-tokenization plus
 * the Digits pre-tokenizer (each digit its own chunk; a space before a
 * digit is its own chunk). Approximation of \p{L}/\p{N} classes. */
static void encode_text(const Pack *p, const char *text, IdVec *out) {
    const uint8_t *s = (const uint8_t *)text;
    size_t n = strlen(text);
    /* codepoint index: cp + byte offset */
    uint32_t *cps = malloc((n + 1) * sizeof(uint32_t));
    size_t *offs = malloc((n + 2) * sizeof(size_t));
    int nc = 0;
    for (size_t i = 0; i < n; ) {
        uint32_t cp; int len = utf8_decode(s + i, n - i, &cp);
        cps[nc] = cp; offs[nc] = i; nc++; i += len;
    }
    offs[nc] = n;
    int i = 0;
    while (i < nc) {
        int start = i;
        uint32_t cp = cps[i];
        /* contractions: 's 't 'm 'd 're 've 'll (case-insensitive) */
        if (cp == '\'' && i + 1 < nc) {
            int a = lower_ascii(cps[i + 1]);
            int b = (i + 2 < nc) ? lower_ascii(cps[i + 2]) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') i += 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
                     (a == 'l' && b == 'l')) i += 3;
            else i += 1; /* lone apostrophe: punctuation chunk below */
            if (i > start + 1 || cps[start] == '\'') {
                if (i == start + 1) { /* fall through to punct run */
                    while (i < nc && !cp_is_space(cps[i]) &&
                           !cp_is_letter(cps[i]) && !cp_is_digit(cps[i])) i++;
                }
                bpe_chunk(p, s + offs[start], offs[i] - offs[start], out);
                continue;
            }
        }
        if (cp == ' ' && i + 1 < nc && cp_is_letter(cps[i + 1])) {
            i++;
            while (i < nc && cp_is_letter(cps[i])) i++;
        } else if (cp == ' ' && i + 1 < nc && !cp_is_space(cps[i + 1]) &&
                   !cp_is_letter(cps[i + 1]) && !cp_is_digit(cps[i + 1])) {
            i++; /* space + punctuation run */
            while (i < nc && !cp_is_space(cps[i]) && !cp_is_letter(cps[i]) &&
                   !cp_is_digit(cps[i])) i++;
        } else if (cp_is_letter(cp)) {
            while (i < nc && cp_is_letter(cps[i])) i++;
        } else if (cp_is_digit(cp)) {
            i++; /* Digits pre-tokenizer: individual digits */
        } else if (cp_is_space(cp)) {
            int j = i;
            while (j < nc && cp_is_space(cps[j])) j++;
            if (j == nc) i = j;                 /* trailing whitespace */
            else if (j - i >= 2) i = j - 1;     /* leave last for next chunk */
            else i = j;                         /* single ws (incl. before digit) */
        } else { /* punctuation run */
            while (i < nc && !cp_is_space(cps[i]) && !cp_is_letter(cps[i]) &&
                   !cp_is_digit(cps[i])) i++;
        }
        bpe_chunk(p, s + offs[start], offs[i] - offs[start], out);
    }
    free(cps); free(offs);
}

static void decode_id(const Pack *p, uint32_t id, FILE *out) {
    if ((int)id >= p->vocab) return;
    uint32_t a = p->tok_offsets[id], b = p->tok_offsets[id + 1];
    fwrite(p->tok_blob + a, 1, b - a, out);
}

/* ---------- math ---------- */
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

/* Matvec summation order (scalar and SSE2 paths identical, so greedy
 * output is bit-stable across paths): per 32-weight block, four partial
 * sums s_j accumulate elements i=j (mod 4) in ascending i; block total
 * is scale * ((s0+s1) + (s2+s3)); blocks accumulate in ascending order. */
#if defined(__SSE2__)
/* Convert low 4 int8 lanes of v to __m128 float (sign-extending). */
static __m128 cvt_i8x4(__m128i v) {
    __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(), v);
    __m128i words = _mm_unpacklo_epi8(v, sign);
    __m128i wsign = _mm_cmpgt_epi16(_mm_setzero_si128(), words);
    return _mm_cvtepi32_ps(_mm_unpacklo_epi16(words, wsign));
}
#define Q8_CHUNK(acc, bytes16, xb, off) do { \
    __m128 qv = cvt_i8x4(_mm_srli_si128((bytes16), (off))); \
    (acc) = _mm_add_ps((acc), _mm_mul_ps(qv, _mm_loadu_ps((xb) + (off)))); \
} while (0)
#endif

/* out[rows] = W[rows x cols] (Q8_0) * x[cols] */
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
            Q8_CHUNK(acc, lo, xb, 0);  Q8_CHUNK(acc, lo, xb, 4);
            Q8_CHUNK(acc, lo, xb, 8);  Q8_CHUNK(acc, lo, xb, 12);
            Q8_CHUNK(acc, hi, xb + 16, 0);  Q8_CHUNK(acc, hi, xb + 16, 4);
            Q8_CHUNK(acc, hi, xb + 16, 8);  Q8_CHUNK(acc, hi, xb + 16, 12);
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

/* out[rows] = W[rows x cols] (Q4_0) * x[cols]; ggml nibble layout:
 * element i<16 is low nibble of qs[i], element i>=16 high nibble of
 * qs[i-16]; value = (nibble - 8) * scale. */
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
            Q8_CHUNK(acc, lo, xb, 0);  Q8_CHUNK(acc, lo, xb, 4);
            Q8_CHUNK(acc, lo, xb, 8);  Q8_CHUNK(acc, lo, xb, 12);
            Q8_CHUNK(acc, hi, xb + 16, 0);  Q8_CHUNK(acc, hi, xb + 16, 4);
            Q8_CHUNK(acc, hi, xb + 16, 8);  Q8_CHUNK(acc, hi, xb + 16, 12);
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

static void dequant_row(float *out, const Tensor *w, int row, int cols) {
    if (w->dtype == 2) { /* Q4_0 */
        const uint8_t *bp = w->data + (size_t)row * (cols / 32) * 18;
        for (int b = 0; b < cols / 32; b++, bp += 18) {
            uint16_t hb; memcpy(&hb, bp, 2);
            float scale = f16_to_f32(hb);
            const uint8_t *qs = bp + 2;
            for (int i = 0; i < 16; i++) {
                out[b * 32 + i] = ((qs[i] & 0x0F) - 8) * scale;
                out[b * 32 + i + 16] = ((qs[i] >> 4) - 8) * scale;
            }
        }
        return;
    }
    const uint8_t *bp = w->data + (size_t)row * (cols / 32) * 34;
    for (int b = 0; b < cols / 32; b++, bp += 34) {
        uint16_t hb; memcpy(&hb, bp, 2);
        float scale = f16_to_f32(hb);
        const int8_t *q = (const int8_t *)(bp + 2);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = q[i] * scale;
    }
}

typedef struct {
    const Pack *p;
    const Tensor *embed, *norm, *head;
    const Tensor *attn_norm[128], *wq[128], *wk[128], *wv[128], *wo[128];
    const Tensor *bq[128], *bk[128], *bv[128];       /* qwen2 biases */
    const Tensor *qnorm[128], *knorm[128];           /* qwen3 QK-norm */
    const Tensor *ffn_norm[128], *gate[128], *up[128], *down[128];
    float *kcache, *vcache; /* [layer][pos][kv_dim] */
    int ctx_cap;
    float *rope_cos, *rope_sin; /* [ctx_cap][head_dim/2], precomputed */
    float *scores;              /* [ctx_cap] attention score buffer */
    float *kbuf, *vbuf;         /* [kv_dim] current-token K/V */
    float *x, *xb, *q, *att, *hb, *hb2, *logits;
    int debug_norms; /* NOEMA_DEBUG_NORMS=1: per-layer residual stats */
} Model;

static int model_init(Model *m, const Pack *p, int ctx_cap) {
    memset(m, 0, sizeof(*m));
    m->p = p;
    if (p->n_layers > 128) return -1;
    m->embed = find_tensor(p, "embed");
    m->norm = find_tensor(p, "norm");
    m->head = p->tied ? m->embed : find_tensor(p, "head");
    if (!m->embed || !m->norm || !m->head) return -1;
    if (ctx_cap < 1 || ctx_cap > p->max_ctx) return -1;
    {
        int q_dim = p->n_heads * p->head_dim;
        int kv_dim = p->kv_heads * p->head_dim;
        if (expect2(m->embed, p->vocab, p->hidden, 1, "embed") ||
            expect2(m->head, p->vocab, p->hidden, 1, "head") ||
            expect1(m->norm, p->hidden, "norm")) return -1;
        (void)q_dim; (void)kv_dim;
    }
    char name[32];
    for (int i = 0; i < p->n_layers; i++) {
#define GET(dst, suffix) do { \
        snprintf(name, sizeof(name), "L%02d.%s", i, suffix); \
        m->dst[i] = find_tensor(p, name); \
        if (!m->dst[i]) { fprintf(stderr, "error: missing %s\n", name); return -1; } \
    } while (0)
        GET(attn_norm, "attn_norm"); GET(wq, "q"); GET(wk, "k");
        GET(wv, "v"); GET(wo, "o"); GET(ffn_norm, "ffn_norm");
        GET(gate, "gate"); GET(up, "up"); GET(down, "down");
#undef GET
#define GET_OPT(dst, suffix, required) do { \
        snprintf(name, sizeof(name), "L%02d.%s", i, suffix); \
        m->dst[i] = find_tensor(p, name); \
        if ((required) && !m->dst[i]) { \
            fprintf(stderr, "error: missing %s\n", name); return -1; } \
    } while (0)
        GET_OPT(bq, "q_b", p->flags & 1);
        GET_OPT(bk, "k_b", p->flags & 1);
        GET_OPT(bv, "v_b", p->flags & 1);
        GET_OPT(qnorm, "q_norm", p->flags & 2);
        GET_OPT(knorm, "k_norm", p->flags & 2);
#undef GET_OPT
        {
            int q_dim = p->n_heads * p->head_dim;
            int kv_dim = p->kv_heads * p->head_dim;
            char nm[32];
#define EXP2(field, rows, cols, suffix) do {             snprintf(nm, sizeof(nm), "L%02d.%s", i, suffix);             if (expect2(m->field[i], rows, cols, 1, nm)) return -1;         } while (0)
#define EXP1(field, n_, suffix) do {             snprintf(nm, sizeof(nm), "L%02d.%s", i, suffix);             if (m->field[i] && expect1(m->field[i], n_, nm)) return -1;         } while (0)
            if (expect1(m->attn_norm[i], p->hidden, "attn_norm") ||
                expect1(m->ffn_norm[i], p->hidden, "ffn_norm"))
                return -1;
            EXP2(wq, q_dim, p->hidden, "q");
            EXP2(wk, kv_dim, p->hidden, "k");
            EXP2(wv, kv_dim, p->hidden, "v");
            EXP2(wo, p->hidden, q_dim, "o");
            EXP2(gate, p->ffn, p->hidden, "gate");
            EXP2(up, p->ffn, p->hidden, "up");
            EXP2(down, p->hidden, p->ffn, "down");
            EXP1(bq, q_dim, "q_b"); EXP1(bk, kv_dim, "k_b");
            EXP1(bv, kv_dim, "v_b");
            EXP1(qnorm, p->head_dim, "q_norm");
            EXP1(knorm, p->head_dim, "k_norm");
#undef EXP2
#undef EXP1
        }
    }
    int kv_dim = p->kv_heads * p->head_dim;
    m->ctx_cap = ctx_cap;
    m->kcache = xmalloc((size_t)p->n_layers * ctx_cap * kv_dim * sizeof(float));
    m->vcache = xmalloc((size_t)p->n_layers * ctx_cap * kv_dim * sizeof(float));
    m->x = xmalloc(p->hidden * sizeof(float));
    m->xb = xmalloc(p->hidden * sizeof(float));
    m->q = xmalloc(p->n_heads * p->head_dim * sizeof(float));
    m->att = xmalloc(p->n_heads * p->head_dim * sizeof(float));
    m->hb = xmalloc(p->ffn * sizeof(float));
    m->hb2 = xmalloc(p->ffn * sizeof(float));
    m->logits = xmalloc(p->vocab * sizeof(float));
    m->debug_norms = getenv("NOEMA_DEBUG_NORMS") != NULL;
    m->scores = xmalloc(ctx_cap * sizeof(float));
    m->kbuf = xmalloc(kv_dim * sizeof(float));
    m->vbuf = xmalloc(kv_dim * sizeof(float));
    /* RoPE table: same powf/cosf/sinf expressions as the per-element
     * phase-2 code, evaluated once per (pos, i) instead of per layer,
     * head and token — bit-identical values. */
    int half = p->head_dim / 2;
    m->rope_cos = xmalloc((size_t)ctx_cap * half * sizeof(float));
    m->rope_sin = xmalloc((size_t)ctx_cap * half * sizeof(float));
    for (int pos = 0; pos < ctx_cap; pos++)
        for (int i = 0; i < half; i++) {
            float freq = powf(p->rope_theta, -2.0f * i / p->head_dim);
            float ang = pos * freq;
            m->rope_cos[pos * half + i] = cosf(ang);
            m->rope_sin[pos * half + i] = sinf(ang);
        }
    return 0;
}

/* Forward one token at position pos; logits in m->logits. */
static void forward(Model *m, int token, int pos) {
    const Pack *p = m->p;
    int H = p->hidden, hd = p->head_dim;
    int q_dim = p->n_heads * hd, kv_dim = p->kv_heads * hd;
    int group = p->n_heads / p->kv_heads;
    if (token < 0 || token >= p->vocab) token = p->eos_id;
    if (pos < 0 || pos >= m->ctx_cap) return;
    dequant_row(m->x, m->embed, token, H);
    float *kbuf = m->kbuf, *vbuf = m->vbuf;
    const float *rcos = m->rope_cos + (size_t)pos * (hd / 2);
    const float *rsin = m->rope_sin + (size_t)pos * (hd / 2);
    for (int l = 0; l < p->n_layers; l++) {
        rmsnorm(m->xb, m->x, (const float *)m->attn_norm[l]->data, H, p->norm_eps);
        matvec(m->q, m->wq[l], m->xb, q_dim, H);
        matvec(kbuf, m->wk[l], m->xb, kv_dim, H);
        matvec(vbuf, m->wv[l], m->xb, kv_dim, H);
        if (m->bq[l]) { /* qwen2 attention biases */
            const float *bq = (const float *)m->bq[l]->data;
            const float *bk = (const float *)m->bk[l]->data;
            const float *bv = (const float *)m->bv[l]->data;
            for (int i = 0; i < q_dim; i++) m->q[i] += bq[i];
            for (int i = 0; i < kv_dim; i++) {
                kbuf[i] += bk[i]; vbuf[i] += bv[i];
            }
        }
        if (m->qnorm[l]) { /* qwen3 per-head QK RMSNorm, before RoPE */
            for (int h = 0; h < p->n_heads; h++)
                rmsnorm(m->q + h * hd, m->q + h * hd,
                        (const float *)m->qnorm[l]->data, hd, p->norm_eps);
            for (int h = 0; h < p->kv_heads; h++)
                rmsnorm(kbuf + h * hd, kbuf + h * hd,
                        (const float *)m->knorm[l]->data, hd, p->norm_eps);
        }
        /* RoPE rotate-half: pairs (i, i+hd/2), freq theta^(-2i/hd) */
        for (int h = 0; h < p->n_heads; h++) {
            float *qh = m->q + h * hd;
            for (int i = 0; i < hd / 2; i++) {
                float c = rcos[i], s = rsin[i];
                float a = qh[i], b = qh[i + hd / 2];
                qh[i] = a * c - b * s;
                qh[i + hd / 2] = a * s + b * c;
            }
        }
        for (int h = 0; h < p->kv_heads; h++) {
            float *kh = kbuf + h * hd;
            for (int i = 0; i < hd / 2; i++) {
                float c = rcos[i], s = rsin[i];
                float a = kh[i], b = kh[i + hd / 2];
                kh[i] = a * c - b * s;
                kh[i + hd / 2] = a * s + b * c;
            }
        }
        float *kc = m->kcache + ((size_t)l * m->ctx_cap + pos) * kv_dim;
        float *vc = m->vcache + ((size_t)l * m->ctx_cap + pos) * kv_dim;
        memcpy(kc, kbuf, kv_dim * sizeof(float));
        memcpy(vc, vbuf, kv_dim * sizeof(float));
        /* attention */
        float scale = 1.0f / sqrtf((float)hd);
        for (int h = 0; h < p->n_heads; h++) {
            int kvh = h / group;
            float *qh = m->q + h * hd;
            float *outh = m->att + h * hd;
            for (int i = 0; i < hd; i++) outh[i] = 0;
            /* single pass over cache into score buffer (phase 2 computed
             * every dot twice); arithmetic order unchanged */
            float maxv = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const float *kt = m->kcache +
                    ((size_t)l * m->ctx_cap + t) * kv_dim + kvh * hd;
                float dot = 0;
                for (int i = 0; i < hd; i++) dot += qh[i] * kt[i];
                dot *= scale;
                m->scores[t] = dot;
                if (dot > maxv) maxv = dot;
            }
            float denom = 0;
            for (int t = 0; t <= pos; t++) {
                const float *vt = m->vcache +
                    ((size_t)l * m->ctx_cap + t) * kv_dim + kvh * hd;
                float w = expf(m->scores[t] - maxv);
                denom += w;
                for (int i = 0; i < hd; i++) outh[i] += w * vt[i];
            }
            for (int i = 0; i < hd; i++) outh[i] /= denom;
        }
        matvec(m->xb, m->wo[l], m->att, H, q_dim);
        for (int i = 0; i < H; i++) m->x[i] += m->xb[i];
        /* SwiGLU */
        rmsnorm(m->xb, m->x, (const float *)m->ffn_norm[l]->data, H, p->norm_eps);
        matvec(m->hb, m->gate[l], m->xb, p->ffn, H);
        matvec(m->hb2, m->up[l], m->xb, p->ffn, H);
        for (int i = 0; i < p->ffn; i++) {
            float g = m->hb[i];
            m->hb[i] = (g / (1.0f + expf(-g))) * m->hb2[i];
        }
        matvec(m->xb, m->down[l], m->hb, H, p->ffn);
        for (int i = 0; i < H; i++) m->x[i] += m->xb[i];
        if (m->debug_norms && pos == 0) {
            double ss = 0; float mx = 0;
            for (int i = 0; i < H; i++) {
                ss += (double)m->x[i] * m->x[i];
                if (fabsf(m->x[i]) > mx) mx = fabsf(m->x[i]);
            }
            fprintf(stderr, "  layer %02d residual rms=%.4f max=%.4f\n",
                    l, sqrt(ss / H), mx);
        }
    }
    rmsnorm(m->xb, m->x, (const float *)m->norm->data, H, p->norm_eps);
    matvec(m->logits, m->head, m->xb, p->vocab, H);
}

static uint64_t rng_state;
static float rng_float(void) { /* xorshift64* */
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (float)((rng_state * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.0f;
}
static int sample(Model *m, float temp) {
    int best = 0;
    if (temp <= 0.0f) {
        for (int i = 1; i < m->p->vocab; i++)
            if (m->logits[i] > m->logits[best]) best = i;
        return best;
    }
    float maxv = m->logits[0];
    for (int i = 1; i < m->p->vocab; i++)
        if (m->logits[i] > maxv) maxv = m->logits[i];
    double sum = 0;
    for (int i = 0; i < m->p->vocab; i++) {
        m->logits[i] = expf((m->logits[i] - maxv) / temp);
        sum += m->logits[i];
    }
    double r = rng_float() * sum;
    for (int i = 0; i < m->p->vocab; i++) {
        r -= m->logits[i];
        if (r <= 0) return i;
    }
    return m->p->vocab - 1;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr,
            "usage: %s <pack> \"<prompt>\" <max_tokens> [--temp T] [--seed N] [--raw] [--no-think]\n"
            "       %s --encode <pack> \"<text>\"\n"
            "       %s --roundtrip <pack> \"<text>\"\n"
            "       %s --score <pack> \"<text>\"\n",
            argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    int mode_encode = strcmp(argv[1], "--encode") == 0;
    int mode_rt = strcmp(argv[1], "--roundtrip") == 0;
    int mode_score = strcmp(argv[1], "--score") == 0;
    const char *pack_path = (mode_encode || mode_rt || mode_score)
                            ? argv[2] : argv[1];
    Pack pack;
    double t0 = now_s();
    if (pack_load(&pack, pack_path) < 0) return 1;
    merge_hash_build(&pack);
    double t_load = now_s() - t0;
    int n_q8 = 0, n_q4 = 0;
    for (int i = 0; i < pack.n_tensors; i++) {
        if (pack.tensors[i].dtype == 0) n_q8++;
        else if (pack.tensors[i].dtype == 2) n_q4++;
    }
    char quant_label[32];
    if (n_q4 && n_q8) snprintf(quant_label, sizeof(quant_label),
                               "mixed(q8:%d,q4:%d)", n_q8, n_q4);
    else snprintf(quant_label, sizeof(quant_label), "%s",
                  n_q4 ? "q4_0" : "q8_0");
    fprintf(stderr, "pack: arch=%s v%d flags=%d %d layers hidden=%d ffn=%d "
            "heads=%d/%d head_dim=%d vocab=%d tensors=%d merges=%u "
            "quant=%s load+crc=%.3fs\n",
            pack.arch == 3 ? "qwen2" : pack.arch == 4 ? "qwen3" : "llama",
            pack.version, pack.flags,
            pack.n_layers, pack.hidden, pack.ffn, pack.n_heads, pack.kv_heads,
            pack.head_dim, pack.vocab, pack.n_tensors, pack.n_merges,
            quant_label, t_load);

    if (mode_encode || mode_rt) {
        IdVec ids = {0};
        encode_text(&pack, argv[3], &ids);
        printf("ids:");
        for (int i = 0; i < ids.n; i++) printf(" %u", ids.ids[i]);
        printf("\ndecoded: ");
        for (int i = 0; i < ids.n; i++) decode_id(&pack, ids.ids[i], stdout);
        printf("\n");
        if (mode_rt) {
            /* compare decoded bytes with input */
            size_t cap = 0;
            for (int i = 0; i < ids.n; i++)
                cap += pack.tok_offsets[ids.ids[i] + 1] - pack.tok_offsets[ids.ids[i]];
            char *buf = malloc(cap + 1);
            size_t w = 0;
            for (int i = 0; i < ids.n; i++) {
                uint32_t a = pack.tok_offsets[ids.ids[i]];
                uint32_t len = pack.tok_offsets[ids.ids[i] + 1] - a;
                memcpy(buf + w, pack.tok_blob + a, len); w += len;
            }
            buf[w] = 0;
            int ok = strcmp(buf, argv[3]) == 0;
            printf("roundtrip: %s (%d tokens)\n", ok ? "PASS" : "FAIL", ids.n);
            return ok ? 0 : 1;
        }
        return 0;
    }

    if (mode_score) {
        /* teacher-forced average NLL of the raw text (no ChatML wrap) */
        IdVec ids = {0};
        encode_text(&pack, argv[3], &ids);
        if (ids.n < 2) { fprintf(stderr, "error: need >=2 tokens\n"); return 1; }
        int ctx_cap = ids.n > pack.max_ctx ? pack.max_ctx : ids.n;
        Model model;
        if (model_init(&model, &pack, ctx_cap) < 0) return 1;
        double t_s = now_s(), total_nll = 0;
        int scored = 0;
        for (int i = 0; i + 1 < ctx_cap; i++) {
            forward(&model, ids.ids[i], i);
            float maxv = model.logits[0];
            for (int v = 1; v < pack.vocab; v++)
                if (model.logits[v] > maxv) maxv = model.logits[v];
            double sum = 0;
            for (int v = 0; v < pack.vocab; v++)
                sum += exp((double)model.logits[v] - maxv);
            double lse = maxv + log(sum);
            total_nll += lse - model.logits[ids.ids[i + 1]];
            scored++;
        }
        double avg = total_nll / scored;
        printf("score_tokens=%d avg_nll=%.6f perplexity=%.4f\n",
               scored, avg, exp(avg));
        fprintf(stderr, "scored %d tok in %.3fs (%.2f tok/s)\n",
                scored, now_s() - t_s, scored / (now_s() - t_s));
        return 0;
    }

    const char *prompt = argv[2];
    int max_tokens = atoi(argv[3]);
    float temp = 0.0f;
    int raw = 0, no_think = 0;
    const char *system_prompt = NULL;
    rng_state = 0x9E3779B97F4A7C15ull;
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            rng_state = strtoull(argv[++i], NULL, 10) | 1;
        else if (strcmp(argv[i], "--raw") == 0) raw = 1;
        else if (strcmp(argv[i], "--no-think") == 0) no_think = 1;
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc)
            system_prompt = argv[++i];
    }
    IdVec ids = {0};
    if (raw) {
        encode_text(&pack, prompt, &ids);
    } else {
        /* model's ChatML template, system prompt included */
        if (!system_prompt)
            system_prompt = (pack.arch == 3 || pack.arch == 4)
                ? "You are Qwen, created by Alibaba Cloud. "
                  "You are a helpful assistant."
                : "You are a helpful AI assistant named SmolLM, "
                  "trained by Hugging Face";
        idvec_push(&ids, pack.im_start_id);
        encode_text(&pack, "system\n", &ids);
        encode_text(&pack, system_prompt, &ids);
        idvec_push(&ids, pack.im_end_id);
        encode_text(&pack, "\n", &ids);
        idvec_push(&ids, pack.im_start_id);
        encode_text(&pack, "user\n", &ids);
        encode_text(&pack, prompt, &ids);
        idvec_push(&ids, pack.im_end_id);
        encode_text(&pack, "\n", &ids);
        idvec_push(&ids, pack.im_start_id);
        encode_text(&pack, "assistant\n", &ids);
        if (no_think) {
            /* Qwen3 hard switch (template enable_thinking=false):
               empty think block as assistant prefix. The /no_think
               soft switch in the user prompt was measured IGNORED by
               greedy Qwen3-0.6B (emitted <think> reasoning anyway),
               so the broker must use this prefix form. */
            int think = find_token(&pack, "<think>");
            int endthink = find_token(&pack, "</think>");
            if (think < 0 || endthink < 0) {
                fprintf(stderr, "error: --no-think but pack has no "
                        "<think>/</think> tokens\n");
                return 1;
            }
            idvec_push(&ids, think);
            encode_text(&pack, "\n\n", &ids);
            idvec_push(&ids, endthink);
            encode_text(&pack, "\n\n", &ids);
        }
    }
    if (max_tokens < 0) max_tokens = 0;
    int ctx_cap = ids.n + max_tokens;
    if (ctx_cap > pack.max_ctx) ctx_cap = pack.max_ctx;
    if (ctx_cap < 1) ctx_cap = 1;
    if (ids.n > ctx_cap) ids.n = ctx_cap; /* prompt longer than ctx */
    Model model;
    if (model_init(&model, &pack, ctx_cap) < 0) return 1;
    fprintf(stderr, "prompt_tokens=%d ctx_cap=%d temp=%.2f\n",
            ids.n, ctx_cap, temp);
    double t_pre = now_s();
    for (int i = 0; i < ids.n; i++) forward(&model, ids.ids[i], i);
    double prefill_s = now_s() - t_pre;
    int pos = ids.n, generated = 0;
    double t_gen = now_s();
    for (int g = 0; g < max_tokens && pos < ctx_cap; g++) {
        int next = sample(&model, temp);
        if (next == pack.eos_id || next == pack.im_end_id) break;
        decode_id(&pack, next, stdout);
        fflush(stdout);
        generated++;
        forward(&model, next, pos++);
    }
    double gen_s = now_s() - t_gen;
    printf("\n");
    fprintf(stderr, "prefill: %d tok in %.3fs (%.2f tok/s)\n",
            ids.n, prefill_s, ids.n / prefill_s);
    fprintf(stderr, "generated: %d tok in %.3fs (%.2f tok/s)\n",
            generated, gen_s, gen_s > 0 ? generated / gen_s : 0);
    return 0;
}
