#include "decoder.h"
#include "decoder_weights.h"
#include "decoder_offsets.h"
#include <math.h>
#include <string.h>
#include "gen_int8.h"
#include "kitten.h"
int decoder_scratch_floats(int frames) { return 3400 * frames; }
static void adain(const float *x, const float *sd, const float *W,
                  const int *off, float *y, int T, int C) {
  float gb[644];
  const float *fcw = W + off[2], *fcb = W + off[3];
  for (int o = 0; o < 2 * C; o++) {
    float s = fcb[o];
    for (int i = 0; i < 128; i++) s += sd[i] * fcw[i * 2 * C + o];
    gb[o] = s;
  }
  const float *inw = W + off[0], *inb = W + off[1];
  for (int ch = 0; ch < C; ch++) {
    double mu = 0, var = 0;
    for (int t = 0; t < T; t++) mu += x[t * C + ch];
    mu /= T;
    for (int t = 0; t < T; t++) { double d = x[t * C + ch] - mu; var += d * d; }
    float inv = 1.0f / sqrtf((float)(var / T) + 1e-5f);
    float scale = (1.0f + gb[ch]) * inw[ch] * inv;
    float shift = inb[ch] * (1.0f + gb[ch]) + gb[C + ch] - (float)mu * scale;
    for (int t = 0; t < T; t++) y[t * C + ch] = x[t * C + ch] * scale + shift;
  }
}
static void conv3(const float *x, const float *w, const float *b,
                  float *y, int T, int cin, int cout) {
  for (int t = 0; t < T; t++) {
    if((t&63)==0&&kitten_stop_poll()) return;
    float *yr = y + t * cout;
    for (int o = 0; o < cout; o++) yr[o] = b[o];
    for (int kk = 0; kk < 3; kk++) {
      int src = t + kk - 1;
      if (src < 0 || src >= T) continue;
      const float *xr = x + src * cin;
      for (int i = 0; i < cin; i++) {
        float xv = xr[i];
        const float *wr = w + (i * 3 + kk) * cout;
        for (int o = 0; o < cout; o++) yr[o] += xv * wr[o];
      }
    }
  }
}
static void leaky(float *x, int n) {
  for (int i = 0; i < n; i++) if (x[i] < 0) x[i] *= 0.2f;
}
static int block(const float *W, const float *sd, const float *x,
                 float *out, float *tmp, const int *off,
                 int T, int cin, int upsample) {
  int cout = 256, T2 = upsample ? 2 * T : T;
  float *shortcut = tmp, *y = tmp + 2 * T * cout, *z = y + 2 * T * cin;
  const float *w1 = W + off[10], *b1 = W + off[11];
  for (int t = 0; t < T2; t++)
    for (int o = 0; o < cout; o++) {
      float s = b1[o];
      const float *xr = x + (upsample ? t / 2 : t) * cin;
      for (int i = 0; i < cin; i++) s += xr[i] * w1[i * cout + o];
      shortcut[t * cout + o] = s;
    }
  adain(x, sd, W, off, y, T, cin);
  leaky(y, T * cin);
  int curT = T;
  if (upsample) {
    const float *pw = W + off[8], *pb = W + off[9];
    for (int t = 0; t < T2; t++)
      for (int ch = 0; ch < cin; ch++) z[t * cin + ch] = pb[ch];
    for (int t = 0; t < T; t++)
      for (int kk = 0; kk < 3; kk++) {
        int o = 2 * t + kk - 1;
        if (o < 0 || o >= T2) continue;
        for (int ch = 0; ch < cin; ch++)
          z[o * cin + ch] += y[t * cin + ch] * pw[ch * 3 + kk];
      }
    memcpy(y, z, T2 * cin * sizeof(float));
    curT = T2;
  }
  if (conv_int8_rect(y, W + off[12], W + off[13], z, curT, cin, cout, 3, 1))
    conv3(y, W + off[12], W + off[13], z, curT, cin, cout);
  adain(z, sd, W, off + 4, y, curT, cout);
  leaky(y, curT * cout);
  if (conv_int8_rect(y, W + off[14], W + off[15], z, curT, cout, cout, 3, 1))
    conv3(y, W + off[14], W + off[15], z, curT, cout, cout);
  float inv = 0.70710678118f;
  for (int i = 0; i < curT * cout; i++) out[i] = (z[i] + shortcut[i]) * inv;
  return curT;
}
int decoder_front(const float *W, const float *text_enc,
                  const int *durations, int T, const float *f0,
                  const float *n, const float *style, float *scratch,
                  float *out) {
  if (!W || !text_enc || !durations || !f0 || !n || !style || !scratch ||
      !out || T <= 0 || T > 512) return -1;
  int frames = 0;
  for (int t = 0; t < T; t++) {
    if (durations[t] < 0 || durations[t] > 1000) return -1;
    frames += durations[t];
  }
  if (frames <= 0 || frames > 8192) return -1;
  int F = frames;
  float *asr = scratch;                    /* F x 128 */
  float *asr_res = asr + F * 128;          /* F x 64 */
  float *f0c = asr_res + F * 64, *nc = f0c + F;
  float *concat = nc + F;                  /* F x 322 */
  float *bufA = concat + F * 322;          /* 2F x 256 */
  float *bufB = bufA + 2 * F * 256;
  float *tmp = bufB + 2 * F * 256;
  int pos = 0;
  for (int t = 0; t < T; t++)
    for (int r = 0; r < durations[t]; r++) {
      memcpy(asr + pos * 128, text_enc + t * 128, 128 * sizeof(float));
      pos++;
    }
  const float *arw = W + DW_ASR_RES_W, *arb = W + DW_ASR_RES_B;
  for (int t = 0; t < F; t++)
    for (int o = 0; o < 64; o++) {
      float s = arb[o];
      for (int i = 0; i < 128; i++) s += asr[t * 128 + i] * arw[i * 64 + o];
      asr_res[t * 64 + o] = s;
    }
  const float *fw = W + DW_F0_CONV_W, *nw = W + DW_N_CONV_W;
  float fb = W[DW_F0_CONV_B], nb = W[DW_N_CONV_B];
  for (int t = 0; t < F; t++) {
    float f0a = 2 * t > 0 ? f0[2 * t - 1] : 0, f0b = f0[2 * t], f0d = f0[2 * t + 1];
    float na = 2 * t > 0 ? n[2 * t - 1] : 0, nbv = n[2 * t], nd = n[2 * t + 1];
    f0c[t] = f0a * fw[0] + f0b * fw[1] + f0d * fw[2] + fb;
    nc[t] = na * nw[0] + nbv * nw[1] + nd * nw[2] + nb;
  }
  for (int t = 0; t < F; t++) {
    memcpy(concat + t * 130, asr + t * 128, 128 * sizeof(float));
    concat[t * 130 + 128] = f0c[t];
    concat[t * 130 + 129] = nc[t];
  }
  const float *sd = style;
  block(W, sd, concat, bufA, tmp, DEC_OFF[0], F, 130, 0);
  for (int blk = 0; blk < 4; blk++) {
    if(kitten_stop_poll()) return -2;
    float *src = (blk % 2 == 0) ? bufA : bufB;
    float *dst = (blk % 2 == 0) ? bufB : bufA;
    for (int t = 0; t < F; t++) {
      memcpy(concat + t * 322, src + t * 256, 256 * sizeof(float));
      memcpy(concat + t * 322 + 256, asr_res + t * 64, 64 * sizeof(float));
      concat[t * 322 + 320] = f0c[t];
      concat[t * 322 + 321] = nc[t];
    }
    block(W, sd, concat, dst, tmp, DEC_OFF[blk + 1], F, 322, blk == 3);
  }
  memcpy(out, bufA, 2 * F * 256 * sizeof(float));
  return 0;
}
