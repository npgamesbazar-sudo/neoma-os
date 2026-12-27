/* KittenTTS nano decoder front: encode + decode.0-3 AdaIN blocks.
 * text_enc T x 128, durations[T], f0/n 2*frames, style 256.
 * out: 2*frames x 256. No malloc; scratch >= decoder_scratch_floats(frames).
 */
#ifndef NOEMA_DECODER_H
#define NOEMA_DECODER_H
int decoder_scratch_floats(int frames);
int decoder_front(const float *W, const float *text_enc,
                  const int *durations, int T, const float *f0,
                  const float *n, const float *style, float *scratch,
                  float *out);
#endif
