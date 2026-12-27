#include "predictor.h"
#include "predictor_weights.h"
#include <math.h>
#include <string.h>
#include "kitten.h"
#define D 128
#define HID 64
int predictor_scratch_floats(int T) { return 2 * T * 256; }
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
      memcpy(out + t * D + dir * HID, h, HID * sizeof(float));
    }
  }
}
static void adaln(float *x, const float *style_p, const float *fc_w,
                  const float *fc_b, int T) {
  float gb[256];
  for (int o = 0; o < 256; o++) {
    float s = fc_b[o];
    for (int i = 0; i < D; i++) s += style_p[i] * fc_w[i * 256 + o];
    gb[o] = s;
  }
  for (int t = 0; t < T; t++) {
    float *r = x + t * D, mu = 0, var = 0;
    for (int i = 0; i < D; i++) mu += r[i];
    mu /= D;
    for (int i = 0; i < D; i++) { float d = r[i] - mu; var += d * d; }
    float inv = 1.0f / sqrtf(var / D + 1e-5f);
    for (int i = 0; i < D; i++)
      r[i] = (r[i] - mu) * inv * (1.0f + gb[i]) + gb[D + i];
  }
}
static void concat_style(const float *x128, const float *style_p,
                         float *out256, int T) {
  for (int t = 0; t < T; t++) {
    memcpy(out256 + t * 256, x128 + t * D, D * sizeof(float));
    memcpy(out256 + t * 256 + D, style_p, D * sizeof(float));
  }
}
int predictor_durations(const float *W, const float *bert_out,
                        const float *style, int T, float speed,
                        float *scratch, int *durations, float *logits, float *enc_out) {
  if (!W || !bert_out || !style || !scratch || !durations ||
      T <= 0 || T > 512 || speed <= 0) return -1;
  const float *sp = style + D;
  float *x = scratch, *y = scratch + T * 256;
  concat_style(bert_out, sp, x, T);
  bilstm256(x, W + PW_L0_W, W + PW_L0_R, W + PW_L0_B, y, T);
  adaln(y, sp, W + PW_FC1_W, W + PW_FC1_B, T);
  concat_style(y, sp, x, T);
  bilstm256(x, W + PW_L2_W, W + PW_L2_R, W + PW_L2_B, y, T);
  adaln(y, sp, W + PW_FC3_W, W + PW_FC3_B, T);
  concat_style(y, sp, x, T);
  if (enc_out) memcpy(enc_out, x, T * 256 * sizeof(float));
  bilstm256(x, W + PW_DUR_W, W + PW_DUR_R, W + PW_DUR_B, y, T);
  for (int t = 0; t < T; t++) {
    float sum = 0;
    for (int o = 0; o < 50; o++) {
      float s = W[PW_DURPROJ_B + o];
      for (int i = 0; i < D; i++) s += y[t * D + i] * W[PW_DURPROJ_W + i * 50 + o];
      if (logits) logits[t * 50 + o] = s;
      sum += sigmoid(s);
    }
    int d = (int)lrintf(sum / speed);
    durations[t] = d < 1 ? 1 : d;
  }
  return 0;
}
