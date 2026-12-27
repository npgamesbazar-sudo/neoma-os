/* KittenTTS nano F0/energy: alignment -> shared BiLSTM -> AdaIN
 * ResNets. enc: T x 256 duration-encoder output (+style concat).
 * durations[T]; outputs f0/n each 2*sum(durations) floats.
 * No malloc; scratch >= f0n_scratch_floats(frames).
 */
#ifndef NOEMA_F0N_H
#define NOEMA_F0N_H
int f0n_scratch_floats(int frames);
int f0n_predict(const float *W, const float *enc, const float *style,
                const int *durations, int T, float *scratch,
                float *f0_out, float *n_out);
#endif
