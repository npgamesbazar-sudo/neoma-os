#include "generator.h"
#include "generator_weights.h"
#include "generator_offsets.h"
#include <math.h>
#include <string.h>
#include "gen_int8.h"
#include "kitten.h"
int generator_scratch_floats(int T2) { return 33000 * T2 + 8192; }
/* RNG state lives in caller scratch tail: code pages are RO,
 * so no mutable statics anywhere in the kitten modules. */
static float rng_uniform(unsigned *st) {
  *st ^= *st << 13; *st ^= *st >> 17; *st ^= *st << 5;
  return (*st >> 8) * (1.0f / 16777216.0f);
}
static float rng_normal(unsigned *st) {
  float u1 = rng_uniform(st) + 1e-9f, u2 = rng_uniform(st);
  return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static void conv_gen(const float *x, const float *w, const float *b,
                     float *y, int T, int cin, int cout, int K,
                     int dilation, int pad, int stride, int T_out) {
  for (int t = 0; t < T_out; t++) {
    if((t&1023)==0&&kitten_stop_poll()) return;
    float *yr = y + t * cout;
    for (int o = 0; o < cout; o++) yr[o] = b ? b[o] : 0;
    for (int kk = 0; kk < K; kk++) {
      int src = t * stride + kk * dilation - pad;
      if (src < 0 || src >= T) continue;
      const float *xr = x + src * cin;
      for (int i = 0; i < cin; i++) {
        float xv = xr[i];
        const float *wr = w + (i * K + kk) * cout;
        for (int o = 0; o < cout; o++) yr[o] += xv * wr[o];
      }
    }
  }
}
static void conv_transpose_gen(const float *x, const float *w, const float *b,
                               float *y, int T, int cin, int cout, int K,
                               int stride, int pad) {
  int T2 = (T - 1) * stride + K - 2 * pad;
  for (int t = 0; t < T2; t++)
    for (int o = 0; o < cout; o++) y[t * cout + o] = b ? b[o] : 0;
  for (int t = 0; t < T; t++)
    for (int kk = 0; kk < K; kk++) {
      int o = t * stride + kk - pad;
      if (o < 0 || o >= T2) continue;
      float *yr = y + o * cout;
      for (int i = 0; i < cin; i++) {
        float xv = x[t * cin + i];
        const float *wr = w + (i * K + kk) * cout;
        for (int c = 0; c < cout; c++) yr[c] += xv * wr[c];
      }
    }
}
static void adain_snake(const float *x, const float *sd, const float *W,
                        const int *off, float *y, int T, int C) {
  float gb[512];
  const float *fcw = W + off[2], *fcb = W + off[3];
  for (int o = 0; o < 2 * C; o++) {
    float s = fcb[o];
    for (int i = 0; i < 128; i++) s += sd[i] * fcw[i * 2 * C + o];
    gb[o] = s;
  }
  const float *inw = W + off[0], *inb = W + off[1], *alpha = W + off[4];
  for (int ch = 0; ch < C; ch++) {
    double mu = 0, var = 0;
    for (int t = 0; t < T; t++) mu += x[t * C + ch];
    mu /= T;
    for (int t = 0; t < T; t++) { double d = x[t * C + ch] - mu; var += d * d; }
    float inv = 1.0f / sqrtf((float)(var / T) + 1e-5f);
    float scale = (1.0f + gb[ch]) * inw[ch] * inv;
    float shift = inb[ch] * (1.0f + gb[ch]) + gb[C + ch] - (float)mu * scale;
    float a = alpha[ch];
    for (int t = 0; t < T; t++) {
      float v = x[t * C + ch] * scale + shift;
      float s = sinf(a * v);
      y[t * C + ch] = v + s * s / a;
    }
  }
}
static void resblock(const float *W, const float *sd, float *x, float *tmp,
                     int blk, int T, int C, int K) {
  static const int dil[3] = {1, 3, 5};
  float *y = tmp, *z = tmp + T * C;
  for (int j = 0; j < 3; j++) {
    if(kitten_stop_poll()) return;
    const int *off = GEN_OFF[blk][j];
    adain_snake(x, sd, W, off, y, T, C);
    if (gen_conv_int8(y, W + off[5], W + off[6], z, T, C, K, dil[j]))
      conv_gen(y, W + off[5], W + off[6], z, T, C, C, K, dil[j],
               dil[j] * (K - 1) / 2, 1, T);
    adain_snake(z, sd, W, off + 7, y, T, C);
    if (gen_conv_int8(y, W + off[12], W + off[13], z, T, C, K, 1))
      conv_gen(y, W + off[12], W + off[13], z, T, C, C, K, 1, (K - 1) / 2, 1, T);
    for (int i = 0; i < T * C; i++) x[i] += z[i];
  }
}
int generator_synth(const float *W, const float *dec, const float *f0,
                    const float *style, int T2, unsigned seed,
                    float *scratch, float *out) {
  if (!W || !dec || !f0 || !style || !scratch || !out ||
      T2 <= 0 || T2 > 4096) return -1;
  unsigned *rng_state=(unsigned*)(scratch+33000*T2+8000);
  *rng_state = seed ? seed : 0x9e3779b9u;
  int S = 300 * T2;                 /* samples */
  int specT = S / 5 + 1;            /* 9841 at T2=164 */
  float *src = scratch;             /* S + 20 */
  float *spec = src + S + 32;       /* specT x 22 */
  float *bufA = spec + specT * 22;  /* stage buffers */
  int stage1T = 60 * T2 + 1;
  float *bufB = bufA + stage1T * 128;
  float *bufC = bufB + stage1T * 128;
  float *tmp = bufC + stage1T * 128;
  /* harmonic source */
  double phase[9] = {0};
  float init_phase[9] = {0};
  for (int h = 1; h < 9; h++) init_phase[h] = (rng_uniform(rng_state) * 2 - 1) * 3.14159265f;
  const float *lw = W + GW_MSOURCE_W;
  float lb = W[GW_MSOURCE_B];
  for (int s = 0; s < S; s++) {
    float f = f0[s / 300];
    float voiced = f > 10 ? 1.0f : 0.0f;
    float sum = lb;
    for (int h = 0; h < 9; h++) {
      phase[h] += (double)f * (h + 1) / 24000.0 * 6.283185307179586;
      float sine = sinf((float)phase[h] + init_phase[h]) * 0.1f * voiced;
      float noise = rng_normal(rng_state) * (voiced ? 0.003f : 0.1f / 3);
      sum += (sine + noise) * lw[h];
    }
    src[s + 10] = tanhf(sum);
  }
  for (int i = 0; i < 10; i++) { src[i] = src[10]; src[S + 10 + i] = src[S + 9]; }
  /* STFT of source */
  conv_gen(src, W + GW_STFT_WEIGHT_FORWARD_REAL, 0, bufA, S + 20, 1, 11, 20, 1, 0, 5, specT);
  conv_gen(src, W + GW_STFT_WEIGHT_FORWARD_IMAG, 0, bufB, S + 20, 1, 11, 20, 1, 0, 5, specT);
  for (int t = 0; t < specT; t++)
    for (int c = 0; c < 11; c++) {
      float re = bufA[t * 11 + c], im = bufB[t * 11 + c];
      spec[t * 22 + c] = sqrtf(re * re + im * im + 1e-14f);
      spec[t * 22 + 11 + c] = atan2f(im, re);
    }
  const float *sd = style;
  /* stage 0 */
  int T0 = 10 * T2;
  for (int i = 0; i < T2 * 256; i++) bufA[i] = dec[i] > 0 ? dec[i] : 0.1f * dec[i];
  conv_transpose_gen(bufA, W + GW_UPS0_W, W + GW_UPS0_B, bufB, T2, 256, 128, 20, 10, 5);
  conv_gen(spec, W + GW_NOISE_CONV0_W, W + GW_NOISE_CONV0_B, bufC,
           specT, 22, 128, 12, 1, 3, 6, T0);
  if(kitten_stop_poll()) return -2;
  resblock(W, sd, bufC, tmp, 0, T0, 128, 7);
  for (int i = 0; i < T0 * 128; i++) bufB[i] += bufC[i];
  memcpy(bufA, bufB, T0 * 128 * sizeof(float));
  if(kitten_stop_poll()) return -2;
  resblock(W, sd, bufA, tmp, 2, T0, 128, 3);
  if(kitten_stop_poll()) return -2;
  resblock(W, sd, bufB, tmp, 3, T0, 128, 3);
  for (int i = 0; i < T0 * 128; i++) bufA[i] = (bufA[i] + bufB[i]) / 2;
  /* stage 1 */
  for (int i = 0; i < T0 * 128; i++) if (bufA[i] < 0) bufA[i] *= 0.1f;
  conv_transpose_gen(bufA, W + GW_UPS1_W, W + GW_UPS1_B, bufB, T0, 128, 64, 12, 6, 3);
  int T1 = stage1T; /* 60*T2+1 after reflection pad (1,0) */
  memmove(bufB + 64, bufB, (T1 - 1) * 64 * sizeof(float));
  memcpy(bufB, bufB + 128, 64 * sizeof(float));
  conv_gen(spec, W + GW_NOISE_CONV1_W, W + GW_NOISE_CONV1_B, bufC,
           specT, 22, 64, 1, 1, 0, 1, T1);
  if(kitten_stop_poll()) return -2;
  resblock(W, sd, bufC, tmp, 1, T1, 64, 11);
  for (int i = 0; i < T1 * 64; i++) bufB[i] += bufC[i];
  memcpy(bufA, bufB, T1 * 64 * sizeof(float));
  if(kitten_stop_poll()) return -2;
  resblock(W, sd, bufA, tmp, 4, T1, 64, 3);
  if(kitten_stop_poll()) return -2;
  resblock(W, sd, bufB, tmp, 5, T1, 64, 3);
  for (int i = 0; i < T1 * 64; i++) bufA[i] = (bufA[i] + bufB[i]) / 2;
  for (int i = 0; i < T1 * 64; i++) if (bufA[i] < 0) bufA[i] *= 0.01f;
  conv_gen(bufA, W + GW_CONV_POST_W, W + GW_CONV_POST_B, bufB, T1, 64, 22, 7, 1, 3, 1, T1);
  /* iSTFT */
  for (int i = 0; i < S + 20; i++) out[i] = 0;
  const float *bwr = W + GW_STFT_WEIGHT_BACKWARD_REAL;
  const float *bwi = W + GW_STFT_WEIGHT_BACKWARD_IMAG;
  for (int t = 0; t < T1; t++) {
    float re[11], im[11];
    for (int c = 0; c < 11; c++) {
      float mag = expf(bufB[t * 22 + c]);
      float ph = sinf(bufB[t * 22 + 11 + c]);
      re[c] = mag * cosf(ph);
      im[c] = mag * sinf(ph);
    }
    for (int kk = 0; kk < 20; kk++) {
      float s = 0;
      for (int c = 0; c < 11; c++)
        s += re[c] * bwr[c * 20 + kk] - im[c] * bwi[c * 20 + kk];
      out[t * 5 + kk] += s;
    }
  }
  memmove(out, out + 10, S * sizeof(float));
  return 0;
}
