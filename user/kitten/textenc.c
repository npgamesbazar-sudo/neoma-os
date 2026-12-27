#include "textenc.h"
#include "textenc_weights.h"
#include <math.h>
#include <string.h>
#define D 128
#define HID 64
int textenc_scratch_floats(int T) { return 2 * T * D; }
static void layernorm(float *x, const float *g, const float *b, int T) {
  for (int t = 0; t < T; t++) {
    float *r = x + t * D, mu = 0, var = 0;
    for (int i = 0; i < D; i++) mu += r[i];
    mu /= D;
    for (int i = 0; i < D; i++) { float d = r[i] - mu; var += d * d; }
    float inv = 1.0f / sqrtf(var / D + 1e-5f);
    for (int i = 0; i < D; i++) r[i] = (r[i] - mu) * inv * g[i] + b[i];
  }
}
static void cnn_block(const float *x, const float *w, const float *b,
                      const float *g, const float *beta, float *y, int T) {
  for (int t = 0; t < T; t++) {
    float *yr = y + t * D;
    for (int o = 0; o < D; o++) yr[o] = b[o];
    for (int kk = 0; kk < 5; kk++) {
      int src = t + kk - 2;
      if (src < 0 || src >= T) continue;
      const float *xr = x + src * D;
      for (int i = 0; i < D; i++) {
        float xv = xr[i];
        const float *wr = w + i * 5 + kk; /* w[out][in][k] stride in*5 */
        for (int o = 0; o < D; o++) yr[o] += xv * wr[o * D * 5];
      }
    }
  }
  layernorm(y, g, beta, T);
  for (int i = 0; i < T * D; i++) if (y[i] < 0) y[i] *= 0.2f;
}
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
int text_encode(const float *W, const int *ids, int T,
                float *scratch, float *out) {
  if (!W || !ids || !scratch || !out || T <= 0 || T > 512) return -1;
  float *x = scratch, *y = scratch + T * D;
  for (int t = 0; t < T; t++) {
    if (ids[t] < 0 || ids[t] >= 178) return -1;
    memcpy(x + t * D, W + TW_EMB + ids[t] * D, D * sizeof(float));
  }
  cnn_block(x, W + TW_CNN0_W, W + TW_CNN0_B, W + TW_CNN0_G, W + TW_CNN0_BETA, y, T);
  cnn_block(y, W + TW_CNN1_W, W + TW_CNN1_B, W + TW_CNN1_G, W + TW_CNN1_BETA, x, T);
  for (int dir = 0; dir < 2; dir++) {
    float h[HID] = {0}, c[HID] = {0};
    const float *Wm = W + TW_LSTM_W + dir * D * 4 * HID;
    const float *Rm = W + TW_LSTM_R + dir * HID * 4 * HID;
    const float *B = W + TW_LSTM_B + dir * 8 * HID;
    for (int step = 0; step < T; step++) {
      int t = dir == 0 ? step : T - 1 - step;
      float g[4 * HID];
      for (int o = 0; o < 4 * HID; o++) g[o] = B[o] + B[4 * HID + o];
      for (int i = 0; i < D; i++) {
        float xv = x[t * D + i];
        const float *wr = Wm + i * 4 * HID;
        for (int o = 0; o < 4 * HID; o++) g[o] += xv * wr[o];
      }
      for (int i = 0; i < HID; i++) {
        float hv = h[i];
        const float *rr = Rm + i * 4 * HID;
        for (int o = 0; o < 4 * HID; o++) g[o] += hv * rr[o];
      }
      for (int i = 0; i < HID; i++) { /* ONNX gate order i,o,f,c */
        c[i] = sigmoid(g[2 * HID + i]) * c[i]
             + sigmoid(g[i]) * tanhf(g[3 * HID + i]);
        h[i] = sigmoid(g[HID + i]) * tanhf(c[i]);
      }
      memcpy(out + t * D + dir * HID, h, HID * sizeof(float));
    }
  }
  return 0;
}
