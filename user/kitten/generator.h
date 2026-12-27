/* KittenTTS nano generator: harmonic source + ups + Snake AdaIN
 * resblocks + iSTFT. dec: T2 x 256 (T2 = 2*frames), f0: T2.
 * out: 300*T2 samples at 24 kHz. seed: source RNG seed.
 * No malloc; scratch >= generator_scratch_floats(T2).
 */
#ifndef NOEMA_GENERATOR_H
#define NOEMA_GENERATOR_H
int generator_scratch_floats(int T2);
int generator_synth(const float *W, const float *dec, const float *f0,
                    const float *style, int T2, unsigned seed,
                    float *scratch, float *out);
#endif
