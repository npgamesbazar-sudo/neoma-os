/* KittenTTS nano ALBERT text encoder, native C (Noema v1.8 prep).
 * 12 shared layers, hidden 768, embedding 128, 12 heads.
 * Weights: flat fp32 blob, offsets in albert_weights.h.
 * Scratch: caller provides float buffer >= albert_scratch_floats(T).
 * out: T x 128 bert_encoder output. Returns 0 ok, -1 bad args.
 */
#ifndef NOEMA_ALBERT_H
#define NOEMA_ALBERT_H
int albert_scratch_floats(int T);
int albert_encode(const float *W, const int *ids, int T,
                  float *scratch, float *out);
#endif
