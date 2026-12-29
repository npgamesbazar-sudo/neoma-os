#include "gen_int8.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- SSSE3 int8 path (i686 cell): pmaddubsw + pmaddwd ----
 * AVX512-VNNI dpbusd is x86_64-only; the i686 voice cell uses
 * SSSE3 (CPUID-checked) with the same prepared-weight scheme.
 * Activations are 7-bit unsigned offset (u in [0,127], centre 64,
 * step mx/63) so pmaddubsw pair sums cannot saturate int16
 * (127*127*2 < 32767). Weights int8 per-tensor scale.
 * Prepared cache lives in the caller arena (kitten_arena_root):
 * code pages are read-only, no mutable statics. */
#if defined(__i386__) || defined(KITTEN_FORCE_SSSE3)
#include "kitten.h"
typedef char v16qi __attribute__((vector_size(16)));
typedef short v8hi __attribute__((vector_size(16)));
typedef int v4si __attribute__((vector_size(16)));
struct prep8 {
  const float *w; int cin, cout, K;
  signed char *packed; /* [kk][g][ob][4o][4j] */
  int *corr;           /* [kk][cout] 64*sum_j w_q */
  float wscale;
};
struct cache8 {
  struct prep8 e[128]; int n;
  unsigned char *act; int act_cap;
  float *row_scale; int row_cap;
};
int kitten_cpu_ssse3(void){
#if defined(__i386__) || defined(__x86_64__)
  unsigned a,b,c,d;
  __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(1));
  return (c&(1u<<9))!=0; /* SSSE3 */
#else
  return 0;
#endif
}
static struct prep8 *prep8_get(struct cache8 *ca,const float *w,
                               int cin,int cout,int K){
  for(int i=0;i<ca->n;i++)
    if(ca->e[i].w==w&&ca->e[i].cin==cin&&ca->e[i].cout==cout&&
       ca->e[i].K==K) return &ca->e[i];
  if(ca->n>=128) return 0;
  struct prep8 *p=&ca->e[ca->n];
  int cin_pad=(cin+3)&~3;
  float mx=0;
  for(int i=0;i<cin*K*cout;i++) if(fabsf(w[i])>mx) mx=fabsf(w[i]);
  p->wscale=mx/127.0f; if(p->wscale==0) p->wscale=1;
  p->packed=kitten_arena_alloc((unsigned long)K*(cin_pad/4)*(cout/4)*16);
  p->corr=kitten_arena_alloc((unsigned long)K*cout*sizeof(int));
  if(!p->packed||!p->corr) return 0;
  for(int i=0;i<K*cout;i++) p->corr[i]=0;
  for(int kk=0;kk<K;kk++)
    for(int g=0;g<cin_pad/4;g++)
      for(int ob=0;ob<cout/4;ob++)
        for(int o=0;o<4;o++)
          for(int j=0;j<4;j++){
            int ci=g*4+j;
            int q=0;
            if(ci<cin){
              float v=w[(ci*K+kk)*cout+ob*4+o]/p->wscale;
              q=(int)(v+(v>=0?0.5f:-0.5f));
              q=q>127?127:q<-127?-127:q;
            }
            p->packed[(((kk*(cin_pad/4)+g)*(cout/4)+ob)*4+o)*4+j]
              =(signed char)q;
            p->corr[kk*cout+ob*4+o]+=64*q;
          }
  p->w=w; p->cin=cin; p->cout=cout; p->K=K;
  ca->n++;
  return p;
}
__attribute__((target("ssse3")))
static void conv8_kernel(const unsigned char *act,const struct prep8 *p,
                         const float *b,float *y,int T,int cin_pad,
                         int cout,int K,int dilation,
                         const float *row_scale,float global_scale){
  int pad=dilation*(K-1)/2;
  v8hi ones={1,1,1,1,1,1,1,1};
  for(int t=0;t<T;t++){
    float out_scale=(row_scale?row_scale[t]:global_scale)*p->wscale;
    for(int ob=0;ob<cout/4;ob++){
      v4si acc={0,0,0,0};
      for(int kk=0;kk<K;kk++){
        int src=t+kk*dilation-pad;
        if(src<0||src>=T) continue;
        const unsigned char *xr=act+(unsigned)src*cin_pad;
        for(int g=0;g<cin_pad/4;g++){
          unsigned a4;
          memcpy(&a4,xr+g*4,4);
          v16qi av;
          unsigned tmp[4]={a4,a4,a4,a4};
          memcpy(&av,tmp,16);
          v16qi wv;
          memcpy(&wv,p->packed+
                 (((kk*(cin_pad/4)+g)*(cout/4)+ob)*16),16);
          v8hi pair=__builtin_ia32_pmaddubsw128(av,wv);
          acc+=__builtin_ia32_pmaddwd128(pair,ones);
        }
        int corr[4];
        for(int o=0;o<4;o++) corr[o]=p->corr[kk*cout+ob*4+o];
        v4si cv; memcpy(&cv,corr,16);
        acc-=cv;
      }
      float out[4];
      memcpy(out,&acc,16);
      int *ai=(int*)out;
      for(int o=0;o<4;o++)
        y[t*cout+ob*4+o]=ai[o]*out_scale+(b?b[ob*4+o]:0);
    }
  }
}
static int ssse3_conv_rect(const float *x,const float *w,const float *b,
                           float *y,int T,int cin,int cout,int K,
                           int dilation){
  if(cout%4||K%2==0||!kitten_cpu_ssse3()) return -1;
  struct cache8 *ca=kitten_arena_root(sizeof(struct cache8));
  if(!ca) return -1;
  struct prep8 *p=prep8_get(ca,w,cin,cout,K);
  if(!p) return -1;
  int cin_pad=(cin+3)&~3;
  if(ca->act_cap<T*cin_pad){
    ca->act=kitten_arena_alloc((unsigned long)T*cin_pad);
    if(!ca->act) return -1;
    ca->act_cap=T*cin_pad;
  }
  float *row_scale=0;
  float global_scale=1;
  if(K==1){ /* per-row act scale (ALBERT matmul) */
    if(ca->row_cap<T){
      ca->row_scale=kitten_arena_alloc((unsigned long)T*sizeof(float));
      if(!ca->row_scale) return -1;
      ca->row_cap=T;
    }
    row_scale=ca->row_scale;
    for(int t=0;t<T;t++){
      float mx=0;
      for(int i=0;i<cin;i++) if(fabsf(x[t*cin+i])>mx) mx=fabsf(x[t*cin+i]);
      float sc=mx/63.0f; if(sc==0) sc=1;
      row_scale[t]=sc;
      float inv=1.0f/sc;
      unsigned char *ar=ca->act+(unsigned)t*cin_pad;
      for(int i=0;i<cin;i++){
        int q=(int)(x[t*cin+i]*inv+(x[t*cin+i]>=0?0.5f:-0.5f))+64;
        ar[i]=(unsigned char)(q<0?0:q>127?127:q);
      }
      for(int i=cin;i<cin_pad;i++) ar[i]=64;
    }
  }else{
    float mx=0;
    for(int i=0;i<T*cin;i++) if(fabsf(x[i])>mx) mx=fabsf(x[i]);
    global_scale=mx/63.0f; if(global_scale==0) global_scale=1;
    float inv=1.0f/global_scale;
    for(int t=0;t<T;t++){
      unsigned char *ar=ca->act+(unsigned)t*cin_pad;
      for(int i=0;i<cin;i++){
        float v=x[t*cin+i];
        int q=(int)(v*inv+(v>=0?0.5f:-0.5f))+64;
        ar[i]=(unsigned char)(q<0?0:q>127?127:q);
      }
      for(int i=cin;i<cin_pad;i++) ar[i]=64;
    }
  }
  conv8_kernel(ca->act,p,b,y,T,cin_pad,cout,K,dilation,
               row_scale,global_scale);
  return 0;
}
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__x86_64__)
#include <immintrin.h>
#include <stdint.h>
#define MAX_CACHE 128
typedef struct {
  const float *w;
  int C, K;
  int8_t *packed;      /* [K][C/4][C][4] */
  int *corr;           /* [K][C] 128*sum_i w */
  float wscale;
} Prepared;
static Prepared cache[MAX_CACHE];
static int ncache;
static uint8_t *act_buf;
static int act_cap;
static Prepared *prepare(const float *w, int C, int K) {
  for (int i = 0; i < ncache; i++)
    if (cache[i].w == w && cache[i].C == C && cache[i].K == K)
      return &cache[i];
  if (ncache >= MAX_CACHE) return NULL;
  Prepared *p = &cache[ncache++];
  p->w = w; p->C = C; p->K = K;
  float mx = 0;
  for (int i = 0; i < C * K * C; i++) if (fabsf(w[i]) > mx) mx = fabsf(w[i]);
  p->wscale = mx / 127.0f;
  if (p->wscale == 0) p->wscale = 1;
  p->packed = malloc(K * (C / 4) * C * 4);
  p->corr = calloc(K * C, sizeof(int));
  for (int kk = 0; kk < K; kk++)
    for (int g = 0; g < C / 4; g++)
      for (int o = 0; o < C; o++)
        for (int j = 0; j < 4; j++) {
          int i = g * 4 + j;
          int q = lrintf(w[(i * K + kk) * C + o] / p->wscale);
          q = q > 127 ? 127 : q < -127 ? -127 : q;
          p->packed[((kk * (C / 4) + g) * C + o) * 4 + j] = (int8_t)q;
          p->corr[kk * C + o] += 128 * q;
        }
  return p;
}
int gen_conv_int8(const float *x, const float *w, const float *b,
                  float *y, int T, int C, int K, int dilation) {
  if (C % 16 || K % 2 == 0) return -1;
  Prepared *p = prepare(w, C, K);
  if (!p) return -1;
  if (act_cap < T * C) {
    free(act_buf);
    act_cap = T * C;
    act_buf = malloc(act_cap);
  }
  float mx = 0;
  for (int i = 0; i < T * C; i++) if (fabsf(x[i]) > mx) mx = fabsf(x[i]);
  float xscale = mx / 127.0f;
  if (xscale == 0) xscale = 1;
  float inv = 1.0f / xscale;
  for (int i = 0; i < T * C; i++) {
    int q = lrintf(x[i] * inv) + 128;
    act_buf[i] = q > 255 ? 255 : q < 0 ? 0 : (uint8_t)q;
  }
  int pad = dilation * (K - 1) / 2;
  float out_scale = xscale * p->wscale;
  int blocks = C / 16;
  for (int t = 0; t < T; t++) {
    __m512i acc[8];
    for (int bl = 0; bl < blocks; bl++) acc[bl] = _mm512_setzero_si512();
    for (int kk = 0; kk < K; kk++) {
      int src = t + kk * dilation - pad;
      if (src < 0 || src >= T) continue;
      for (int bl = 0; bl < blocks; bl++)
        acc[bl] = _mm512_sub_epi32(acc[bl],
                    _mm512_loadu_si512(p->corr + kk * C + bl * 16));
      const uint8_t *xr = act_buf + src * C;
      for (int g = 0; g < C / 4; g++) {
        __m512i act = _mm512_set1_epi32(*(const int *)(xr + g * 4));
        const int8_t *wr = p->packed + (kk * (C / 4) + g) * C * 4;
        for (int bl = 0; bl < blocks; bl++)
          acc[bl] = _mm512_dpbusd_epi32(acc[bl], act,
                      _mm512_loadu_si512(wr + bl * 16 * 4));
      }
    }
    for (int bl = 0; bl < blocks; bl++) {
      __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(acc[bl]),
                               _mm512_set1_ps(out_scale));
      if (b) v = _mm512_add_ps(v, _mm512_loadu_ps(b + bl * 16));
      _mm512_storeu_ps(y + t * C + bl * 16, v);
    }
  }
  return 0;
}
#else
int gen_conv_int8(const float *x, const float *w, const float *b,
                  float *y, int T, int C, int K, int dilation) {
#if defined(__i386__) || defined(KITTEN_FORCE_SSSE3)
  return ssse3_conv_rect(x,w,b,y,T,C,C,K,dilation);
#else
  (void)x; (void)w; (void)b; (void)y; (void)T; (void)C; (void)K; (void)dilation;
  return -1;
#endif
}
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__x86_64__)
typedef struct {
  const float *w;
  int cin, cout, K, cin_pad;
  int8_t *packed;
  int *corr;
  float wscale;
} PreparedRect;
static PreparedRect rcache[128];
static int nrcache;
static uint8_t *ract_buf;
static int ract_cap;
int conv_int8_rect(const float *x, const float *w, const float *b,
                   float *y, int T, int cin, int cout, int K, int dilation) {
  if (cout % 16 || K % 2 == 0) return -1;
  int cin_pad = (cin + 3) & ~3;
  PreparedRect *p = NULL;
  for (int i = 0; i < nrcache; i++)
    if (rcache[i].w == w && rcache[i].cin == cin && rcache[i].cout == cout &&
        rcache[i].K == K) { p = &rcache[i]; break; }
  if (!p) {
    if (nrcache >= 128) return -1;
    p = &rcache[nrcache++];
    p->w = w; p->cin = cin; p->cout = cout; p->K = K; p->cin_pad = cin_pad;
    float mx = 0;
    for (int i = 0; i < cin * K * cout; i++)
      if (fabsf(w[i]) > mx) mx = fabsf(w[i]);
    p->wscale = mx / 127.0f;
    if (p->wscale == 0) p->wscale = 1;
    p->packed = calloc(K * (cin_pad / 4) * cout * 4, 1);
    p->corr = calloc(K * cout, sizeof(int));
    for (int kk = 0; kk < K; kk++)
      for (int g = 0; g < cin_pad / 4; g++)
        for (int o = 0; o < cout; o++)
          for (int j = 0; j < 4; j++) {
            int i = g * 4 + j;
            if (i >= cin) continue;
            int q = lrintf(w[(i * K + kk) * cout + o] / p->wscale);
            q = q > 127 ? 127 : q < -127 ? -127 : q;
            p->packed[((kk * (cin_pad / 4) + g) * cout + o) * 4 + j] = (int8_t)q;
            p->corr[kk * cout + o] += 128 * q;
          }
  }
  if (ract_cap < T * cin_pad) {
    free(ract_buf);
    ract_cap = T * cin_pad;
    ract_buf = malloc(ract_cap);
  }
  static float *row_scale;
  static int row_cap;
  if (row_cap < T) { free(row_scale); row_cap = T; row_scale = malloc(T * sizeof(float)); }
  float global_mx = 0;
  if (K > 1)
    for (int i = 0; i < T * cin; i++)
      if (fabsf(x[i]) > global_mx) global_mx = fabsf(x[i]);
  for (int t = 0; t < T; t++) {
    float mx = global_mx;
    if (K == 1) {
      mx = 0;
      for (int i = 0; i < cin; i++)
        if (fabsf(x[t * cin + i]) > mx) mx = fabsf(x[t * cin + i]);
    }
    float xscale = mx / 127.0f;
    if (xscale == 0) xscale = 1;
    row_scale[t] = xscale;
    float inv = 1.0f / xscale;
    for (int i = 0; i < cin; i++) {
      int q = lrintf(x[t * cin + i] * inv) + 128;
      ract_buf[t * cin_pad + i] = q > 255 ? 255 : q < 0 ? 0 : (uint8_t)q;
    }
    for (int i = cin; i < cin_pad; i++) ract_buf[t * cin_pad + i] = 128;
  }
  int pad = dilation * (K - 1) / 2;
  int blocks = cout / 16;
  for (int t = 0; t < T; t++) {
    __m512i acc[128];
    for (int bl = 0; bl < blocks; bl++) acc[bl] = _mm512_setzero_si512();
    for (int kk = 0; kk < K; kk++) {
      int src = t + kk * dilation - pad;
      if (src < 0 || src >= T) continue;
      for (int bl = 0; bl < blocks; bl++)
        acc[bl] = _mm512_sub_epi32(acc[bl],
                    _mm512_loadu_si512(p->corr + kk * cout + bl * 16));
      const uint8_t *xr = ract_buf + src * cin_pad;
      for (int g = 0; g < cin_pad / 4; g++) {
        __m512i act = _mm512_set1_epi32(*(const int *)(xr + g * 4));
        const int8_t *wr = p->packed + (kk * (cin_pad / 4) + g) * cout * 4;
        for (int bl = 0; bl < blocks; bl++)
          acc[bl] = _mm512_dpbusd_epi32(acc[bl], act,
                      _mm512_loadu_si512(wr + bl * 16 * 4));
      }
    }
    for (int bl = 0; bl < blocks; bl++) {
      __m512 v = _mm512_mul_ps(_mm512_cvtepi32_ps(acc[bl]),
                               _mm512_set1_ps(row_scale[t] * p->wscale));
      if (b) v = _mm512_add_ps(v, _mm512_loadu_ps(b + bl * 16));
      _mm512_storeu_ps(y + t * cout + bl * 16, v);
    }
  }
  return 0;
}
#else
int conv_int8_rect(const float *x, const float *w, const float *b,
                   float *y, int T, int cin, int cout, int K, int dilation) {
#if defined(__i386__) || defined(KITTEN_FORCE_SSSE3)
  return ssse3_conv_rect(x,w,b,y,T,cin,cout,K,dilation);
#else
  (void)x; (void)w; (void)b; (void)y; (void)T; (void)cin; (void)cout;
  (void)K; (void)dilation;
  return -1;
#endif
}
#endif
