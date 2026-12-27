/* Int8 VNNI conv for generator resblocks (host prototype).
 * Same signature shape as conv_gen for square C, K odd.
 * Falls back to fp32 when VNNI unavailable at compile time.
 */
#ifndef NOEMA_GEN_INT8_H
#define NOEMA_GEN_INT8_H
int gen_conv_int8(const float *x, const float *w, const float *b,
                  float *y, int T, int C, int K, int dilation);
#endif
/* Rectangular int8 conv/matmul: x T x cin, w [cin][K][cout], y T x cout.
 * cout multiple of 16. Returns -1 to fall back to fp32. */
int conv_int8_rect(const float *x, const float *w, const float *b,
                   float *y, int T, int cin, int cout, int K, int dilation);
