/* KittenTTS nano native runtime for the Noema voice cell (v1.8.1).
 * Own C reimplementation of the Apache-2.0 KittenML nano graph
 * (ALBERT + text_encoder + predictor + F0/N + StyleTTS2 decoder +
 * iSTFTNet generator), golden-tested module by module in prep
 * (~/workspace/noema-v18-prep/KITTEN_NATIVE.md). No ONNX runtime,
 * no GPL phonemizer: own CMUdict G2P (g2p_port.c, BSD dict pack).
 *
 * Pack: single blob "kitten-nano" in the model store, RO shared:
 *   header NKIT1 + 3 sections (model NKTP1 int8/fp16, voices NKTV1,
 *   g2p NKTG1), each section SHA-256 verified at cell start;
 *   whole-pack SHA-256 pinned in catalogue/manifest and verified
 *   by ai pull / make_ai_image. Weights never in git/tarball.
 * Compute: fp32 in the i686 cell (AVX512-VNNI int8 path exists in
 * gen_int8.c for x86_64 hosts; CPUID dispatch below reports it,
 * TCG/i686 honestly falls back to fp32 - not realtime in-OS).
 * All mutable state in caller demand memory; no malloc, no
 * mutable statics (code pages are read-only). */
#ifndef NOEMA_KITTEN_H
#define NOEMA_KITTEN_H

#define KITTEN_OK        0
#define KITTEN_ERR_PACK (-30)  /* magic/section/hash/bounds */
#define KITTEN_ERR_VOICE (-31) /* unknown voice name */
#define KITTEN_ERR_TEXT (-32)  /* empty/oversize text */
#define KITTEN_ERR_STOP (-2)   /* STOP barge-in honoured */
#define KITTEN_ERR_MEM  (-33)  /* demand arena too small */

#define KITTEN_MAX_IDS   1024
#define KITTEN_CHUNK_IDS 40    /* clause chunk cap (ids) */
#define KITTEN_MAX_T2    384   /* hard frame cap x2 (scratch bound) */
#define KITTEN_TARGET_T2 256   /* preferred cap; split above this */

/* Implemented by the hosting cell (voice_service.c) / host test:
 * poll for STOP barge-in; nonzero = abort synthesis now. Called
 * between ALBERT layers, decoder blocks, generator resblocks and
 * chunks, so STOP lands mid-chunk, not only between chunks. */
int kitten_stop_poll(void);
void kitten_stage(int stage); /* host/cell progress hook */

/* PCM sink: 16 kHz PCM16 samples (decimated from 24 kHz in-cell).
 * Return nonzero to abort. */
typedef int (*kitten_pcm_cb)(void *ctx, const short *pcm, int n);

struct kitten_state {
    const unsigned char *pack;
    unsigned pack_len;
    const unsigned char *model;  unsigned model_len;
    const unsigned char *voices; unsigned voices_len;
    const unsigned char *g2p;    unsigned g2p_len;
    float *w[6];                 /* dequantized fp32 module weights */
    struct { const unsigned char *pack; unsigned *off;
             unsigned count; } g2p_state;
    float *scratch;              /* generator-sized */
    float *bert, *text, *enc, *f0, *en, *dec, *pcm24;
    short *pcm16;
    int *ids, *dur;
    float style[256];
    float tail[128];             /* crossfade tail @16k */
    int tail_n;
    int vnni;                    /* CPUID AVX512-VNNI present */
};

/* Demand bytes needed (weights fp32 + scratch + buffers). */
unsigned kitten_demand_needed(void);
/* Parse+verify pack, dequantize weights into demand region.
 * demand_cap is the cell quota; fails KITTEN_ERR_MEM if short. */
int kitten_init(struct kitten_state *st, const unsigned char *pack,
                unsigned pack_len, void *demand, unsigned demand_cap);
/* Voice names: expr-voice-{2,3,4,5}-{f,m} plus friendly aliases
 * Bella/Jasper/Luna/Bruno/Rosie/Hugo/Kiki/Leo (same order).
 * Returns index 0..7 or -1 unknown. */
int kitten_voice_index(const char *name);
/* Synthesize text (English) at speed (0.5..2.0, 1.0 natural),
 * streaming 16 kHz PCM16 via cb. Chunked at clause boundaries,
 * pause-trimmed, crossfaded, peak-limited. */
int kitten_speak(struct kitten_state *st, const char *voice,
                 float speed, const char *text,
                 kitten_pcm_cb cb, void *ctx);
/* CPUID AVX512-VNNI check (dispatch gate for gen_int8.c). */
int kitten_cpu_vnni(void);
int kitten_cpu_ssse3(void);
/* Arena hooks implemented by hosting cell / host test: bump
 * allocator over demand memory + persistent root block (int8
 * prepared-weight cache). No mutable statics in kitten code. */
void *kitten_arena_alloc(unsigned n);
void *kitten_arena_root(unsigned n);

#endif
