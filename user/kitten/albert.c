#include "albert.h"
#include "gen_int8.h"
#include "kitten.h"
#include "albert_weights.h"
#include <math.h>
#include <string.h>
#define HID 768
#define EMB 128
#define HEADS 12
#define HDIM 64
#define FFN 2048
#define LAYERS 12
int albert_scratch_floats(int T) {
  /* h, q, k, v, ctx (T*768 x5), att (12*T*T), f (T*2048) */
  return 5 * T * HID + HEADS * T * T + T * FFN;
}
static void matmul(const float *x, const float *w, const float *b,
                   float *y, int T, int in, int out) {
  if (out % 16 == 0 && conv_int8_rect(x, w, b, y, T, in, out, 1, 1) == 0)
    return;
  for (int t = 0; t < T; t++) {
    float *yr = y + t * out;
    for (int o = 0; o < out; o++) yr[o] = b ? b[o] : 0.0f;
    for (int i = 0; i < in; i++) {
      float xv = x[t * in + i];
      const float *wr = w + i * out;
      for (int o = 0; o < out; o++) yr[o] += xv * wr[o];
    }
  }
}
static void layernorm(float *x, const float *w, const float *b, int T, int D) {
  for (int t = 0; t < T; t++) {
    float *r = x + t * D, mu = 0, var = 0;
    for (int i = 0; i < D; i++) mu += r[i];
    mu /= D;
    for (int i = 0; i < D; i++) { float d = r[i] - mu; var += d * d; }
    var /= D;
    float inv = 1.0f / sqrtf(var + 1e-12f);
    for (int i = 0; i < D; i++) r[i] = (r[i] - mu) * inv * w[i] + b[i];
  }
}
static float gelu_new(float x) {
  return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
int albert_encode(const float *W, const int *ids, int T,
                  float *scratch, float *out) {
  if (!W || !ids || !scratch || !out || T <= 0 || T > 512) return -1;
  float *h = scratch;
  float *q = h + T * HID, *k = q + T * HID, *v = k + T * HID;
  float *ctx = v + T * HID, *att = ctx + T * HID, *f = att + HEADS * T * T;
  /* embeddings into ctx (T x 128 used), LN, map to h (T x 768) */
  for (int t = 0; t < T; t++) {
    if (ids[t] < 0 || ids[t] >= 178) return -1;
    for (int i = 0; i < EMB; i++)
      ctx[t * EMB + i] = W[W_WORD_EMB + ids[t] * EMB + i]
                       + W[W_POS_EMB + t * EMB + i]
                       + W[W_TOK_EMB + i];
  }
  layernorm(ctx, W + W_EMB_LN_W, W + W_EMB_LN_B, T, EMB);
  matmul(ctx, W + W_MAP_W, W + W_MAP_B, h, T, EMB, HID);
  for (int layer = 0; layer < LAYERS; layer++) {
    if(kitten_stop_poll()) return -2;
    matmul(h, W + W_Q_W, W + W_Q_B, q, T, HID, HID);
    matmul(h, W + W_K_W, W + W_K_B, k, T, HID, HID);
    matmul(h, W + W_V_W, W + W_V_B, v, T, HID, HID);
    for (int hd = 0; hd < HEADS; hd++) {
      float *a = att + hd * T * T;
      for (int i = 0; i < T; i++) {
        float mx = -1e30f;
        for (int j = 0; j < T; j++) {
          float s = 0;
          for (int d = 0; d < HDIM; d++)
            s += q[i * HID + hd * HDIM + d] * k[j * HID + hd * HDIM + d];
          a[i * T + j] = s * 0.125f; /* 1/sqrt(64) */
          if (a[i * T + j] > mx) mx = a[i * T + j];
        }
        float sum = 0;
        for (int j = 0; j < T; j++) { a[i * T + j] = expf(a[i * T + j] - mx); sum += a[i * T + j]; }
        for (int j = 0; j < T; j++) a[i * T + j] /= sum;
      }
      for (int i = 0; i < T; i++)
        for (int d = 0; d < HDIM; d++) {
          float s = 0;
          for (int j = 0; j < T; j++) s += a[i * T + j] * v[j * HID + hd * HDIM + d];
          ctx[i * HID + hd * HDIM + d] = s;
        }
    }
    matmul(ctx, W + W_DENSE_W, W + W_DENSE_B, q, T, HID, HID);
    for (int i = 0; i < T * HID; i++) h[i] += q[i];
    layernorm(h, W + W_ATTN_LN_W, W + W_ATTN_LN_B, T, HID);
    matmul(h, W + W_FFN_W, W + W_FFN_B, f, T, HID, FFN);
    for (int i = 0; i < T * FFN; i++) f[i] = gelu_new(f[i]);
    matmul(f, W + W_FFN_OUT_W, W + W_FFN_OUT_B, q, T, FFN, HID);
    for (int i = 0; i < T * HID; i++) h[i] += q[i];
    layernorm(h, W + W_FULL_LN_W, W + W_FULL_LN_B, T, HID);
  }
  matmul(h, W + W_PROJ_W, W + W_PROJ_B, out, T, HID, EMB);
  return 0;
}
