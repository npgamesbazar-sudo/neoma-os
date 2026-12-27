/* KittenTTS nano text_encoder: embedding -> CNN x2 -> BiLSTM(64).
 * Native C, no malloc, caller scratch >= textenc_scratch_floats(T).
 * out: T x 128. Weights flat fp32, offsets in textenc_weights.h.
 * Full-length input only (padding/length handled by caller).
 */
#ifndef NOEMA_TEXTENC_H
#define NOEMA_TEXTENC_H
int textenc_scratch_floats(int T);
int text_encode(const float *W, const int *ids, int T,
                float *scratch, float *out);
#endif
