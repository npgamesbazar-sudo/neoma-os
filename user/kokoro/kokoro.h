/* Kokoro-82M quality voice, native C runtime for the Noema
 * voice cell. Own reimplementation of the Apache-2.0 Kokoro
 * StyleTTS2 graph (ALBERT + text_encoder + predictor + F0/N +
 * decoder + iSTFTNet generator), golden-tested module by module
 * against the verified numpy reference in
 * ~/workspace/noema-kokoro-prep/. No ONNX runtime, no GPL
 * phonemizer: own CMUdict G2P shared with Kitten.
 *
 * Pack: single blob "kokoro-82m" in the model store, RO shared:
 * header NKOK1 + 3 sections (model NKTP2 int8-per-column/fp16,
 * voices NKTV1 8 English voices x510x256, g2p NKTG1), each
 * section SHA-256 verified at cell start; whole-pack SHA-256
 * pinned in catalogue/manifest. Catalogue-optional quality
 * pack only: never in the base image or default AI bundle,
 * router picks it only when installed and the RAM budget fits
 * (Kitten/formant fallback otherwise). Weights never in git.
 * Compute: fp32 with int8 conv/matmul dispatch (AVX512-VNNI
 * host, SSSE3 i686 cell when CPUID allows, fp32 fallback).
 * In-OS TCG synthesis is batch, not realtime. No voice cloning:
 * fixed style rows from the pack only. All mutable state in
 * caller demand memory; no malloc, no mutable statics. */
#ifndef NOEMA_KOKORO_H
#define NOEMA_KOKORO_H

#define KOKORO_OK        0
#define KOKORO_ERR_PACK (-30)
#define KOKORO_ERR_VOICE (-31)
#define KOKORO_ERR_TEXT (-32)
#define KOKORO_ERR_STOP (-2)
#define KOKORO_ERR_MEM  (-33)

#define KOKORO_MAX_IDS   1024
#define KOKORO_CHUNK_IDS 40
#define KOKORO_MAX_T2    384
#define KOKORO_TARGET_T2 256

typedef int (*kokoro_pcm_cb)(void *ctx, const short *pcm, int n);

struct kokoro_state {
    const unsigned char *pack;
    unsigned pack_len;
    const unsigned char *model;  unsigned model_len;
    const unsigned char *voices; unsigned voices_len;
    const unsigned char *g2p;    unsigned g2p_len;
    float *w[6];
    struct { const unsigned char *pack; unsigned *off;
             unsigned count; } g2p_state;
    float *scratch;
    float *bert, *text, *enc, *f0, *en, *dec, *pcm24;
    short *pcm16;
    int *ids, *dur;
    float style[256];
    float tail[128];
    int tail_n;
};

unsigned kokoro_demand_needed(void);
int kokoro_init(struct kokoro_state *st, const unsigned char *pack,
                unsigned pack_len, void *demand, unsigned demand_cap);
/* Voices: af_heart af_bella af_nicole af_sarah am_adam
 * am_michael bf_emma bm_george, plus aliases heart/bella/
 * nicole/sarah/adam/michael/emma/george. Default af_heart.
 * Returns 0..7 or -1 unknown. */
int kokoro_voice_index(const char *name);
int kokoro_speak(struct kokoro_state *st, const char *voice,
                 float speed, const char *text,
                 kokoro_pcm_cb cb, void *ctx);

/* Module entry points (golden-tested host-side). All take the
 * dequantized module weight blob + caller scratch; return 0 ok,
 * -1 bad args, -2 STOP. */
int kokoro_albert(const float *W, const int *ids, int T,
                  float *scratch, float *out);        /* out T x 512 */
int kokoro_textenc(const float *W, const int *ids, int T,
                   float *scratch, float *out);       /* out T x 512 */
int kokoro_predictor(const float *W, const float *bert,
                     const float *style, int T, float speed,
                     float *scratch, int *durations,
                     float *logits, float *enc_out);  /* enc T x 640 */
int kokoro_f0n(const float *W, const float *enc,
               const float *style, const int *durations, int T,
               float *scratch, float *f0_out, float *n_out);
int kokoro_decoder(const float *W, const float *text_enc,
                   const int *durations, int T, const float *f0,
                   const float *n, const float *style,
                   float *scratch, float *out);       /* out 2F x 512 */
int kokoro_generator(const float *W, const float *dec,
                     const float *f0, const float *style, int T2,
                     unsigned seed, float *scratch, float *out);

#endif
