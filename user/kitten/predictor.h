/* KittenTTS nano predictor duration path, native C.
 * bert_out(Tx128) + style(256) -> durations[T] (+ optional logits Tx50, enc_out Tx256).
 * No malloc; scratch >= predictor_scratch_floats(T).
 */
#ifndef NOEMA_PREDICTOR_H
#define NOEMA_PREDICTOR_H
int predictor_scratch_floats(int T);
int predictor_durations(const float *W, const float *bert_out,
                        const float *style, int T, float speed,
                        float *scratch, int *durations, float *logits,
                        float *enc_out);
#endif
