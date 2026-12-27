#include "f0n.h"
#include "f0n_weights.h"
#include "f0n_offsets.h"
#include <math.h>
#include <string.h>
#include "kitten.h"
#define HID 64
int f0n_scratch_floats(int frames) { return 6 * frames * 256; }
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static void bilstm256(const float *x, const float *Wm, const float *Rm,
                      const float *B, float *out, int T) {
  for (int dir = 0; dir < 2; dir++) {
    float h[HID] = {0}, c[HID] = {0};
    const float *Wd = Wm + dir * 256 * 4 * HID;
    const float *Rd = Rm + dir * HID * 4 * HID;
    const float *Bd = B + dir * 8 * HID;
    for (int step = 0; step < T; step++) {
      if((step&15)==0&&kitten_stop_poll()) return;
      int t = dir == 0 ? step : T - 1 - step;
      float g[4 * HID];
      for (int o = 0; o < 4 * HID; o++) g[o] = Bd[o] + Bd[4 * HID + o];
      for (int i = 0; i < 256; i++) {
        float xv = x[t * 256 + i];
        const float *wr = Wd + i * 4 * HID;
        for (int o = 0; o < 4 * HID; o++) g[o] += xv * wr[o];
      }
      for (int i = 0; i < HID; i++) {
        float hv = h[i];
        const float *rr = Rd + i * 4 * HID;
        for (int o = 0; o < 4 * HID; o++) g[o] += hv * rr[o];
      }
      for (int i = 0; i < HID; i++) {
        c[i] = sigmoid(g[2 * HID + i]) * c[i]
             + sigmoid(g[i]) * tanhf(g[3 * HID + i]);
        h[i] = sigmoid(g[HID + i]) * tanhf(c[i]);
      }
      memcpy(out + t * 128 + dir * HID, h, HID * sizeof(float));
    }
  }
}
static void adain(const float *x, const float *sp, const float *W,
                  const int *off, float *y, int T, int C) {
  float gb[256];
  const float *fcw = W + off[2], *fcb = W + off[3];
  for (int o = 0; o < 2 * C; o++) {
    float s = fcb[o];
    for (int i = 0; i < 128; i++) s += sp[i] * fcw[i * 2 * C + o];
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
/* block: x (T,cin) -> out (T2,cout); tmp scratch (2T x 128) */
static int block(const float *W, const float *sp, const float *x,
                 float *out, float *tmp, const int *off,
                 int T, int cin, int cout, int upsample) {
  int T2 = upsample ? 2 * T : T;
  float *shortcut = tmp, *y = tmp + 2 * T * 128, *z = y + 2 * T * 128;
  if (upsample) {
    const float *w1 = W + off[10]; /* conv1x1 (64,128,1), no bias */
    for (int t = 0; t < T2; t++)
      for (int o = 0; o < cout; o++) {
        float s = 0;
        for (int i = 0; i < cin; i++) s += x[(t / 2) * cin + i] * w1[i * cout + o];
        shortcut[t * cout + o] = s;
      }
  } else {
    memcpy(shortcut, x, T * cin * sizeof(float));
  }
  adain(x, sp, W, off, y, T, cin);
  leaky(y, T * cin);
  int curT = T;
  if (upsample) { /* depthwise ConvTranspose k3 s2 p1 */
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
  conv3(y, W + off[11], W + off[12], z, curT, cin, cout);
  adain(z, sp, W, off + 4, y, curT, cout);
  leaky(y, curT * cout);
  conv3(y, W + off[13], W + off[14], z, curT, cout, cout);
  float inv = 0.70710678118f;
  for (int i = 0; i < curT * cout; i++) out[i] = (z[i] + shortcut[i]) * inv;
  return curT;
}
int f0n_predict(const float *W, const float *enc, const float *style,
                const int *durations, int T, float *scratch,
                float *f0_out, float *n_out) {
  if (!W || !enc || !style || !durations || !scratch || !f0_out || !n_out ||
      T <= 0 || T > 512) return -1;
  int frames = 0;
  for (int t = 0; t < T; t++) {
    if (durations[t] < 0 || durations[t] > 1000) return -1;
    frames += durations[t];
  }
  if (frames <= 0 || frames > 8192) return -1;
  float *aligned = scratch;                 /* frames x 256 */
  float *shared = aligned + frames * 256;   /* frames x 128 */
  float *bufA = shared + frames * 128;      /* 2*frames x 128 */
  float *bufB = bufA + 2 * frames * 128;
  float *tmp = bufB + 2 * frames * 128;     /* 3 x 2*frames x 128 in block */
  int pos = 0;
  for (int t = 0; t < T; t++)
    for (int r = 0; r < durations[t]; r++) {
      memcpy(aligned + pos * 256, enc + t * 256, 256 * sizeof(float));
      pos++;
    }
  bilstm256(aligned, W + FW_SHARED_W, W + FW_SHARED_R, W + FW_SHARED_B,
            shared, frames);
  const float *sp = style + 128;
  float *outs[2] = {f0_out, n_out};
  int proj_w[2] = {FW_F0_PROJ_W, FW_N_PROJ_W};
  int proj_b[2] = {FW_F0_PROJ_B, FW_N_PROJ_B};
  for (int s = 0; s < 2; s++) {
    int curT = block(W, sp, shared, bufA, tmp, F0N_OFF[s][0], frames, 128, 128, 0);
    curT = block(W, sp, bufA, bufB, tmp, F0N_OFF[s][1], curT, 128, 64, 1);
    curT = block(W, sp, bufB, bufA, tmp, F0N_OFF[s][2], curT, 64, 64, 0);
    const float *pw = W + proj_w[s];
    float pb = W[proj_b[s]];
    for (int t = 0; t < curT; t++) {
      float sum = pb;
      for (int i = 0; i < 64; i++) sum += bufA[t * 64 + i] * pw[i];
      outs[s][t] = sum;
    }
  }
  return 0;
}
