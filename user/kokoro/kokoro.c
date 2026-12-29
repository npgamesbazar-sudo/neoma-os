/* Kokoro native modules + driver. See kokoro.h.
 * Freestanding: shim headers only, caller memory. Module dims
 * and forms follow the verified numpy reference
 * (~/workspace/noema-kokoro-prep refs, e2e Whisper-checked)
 * scaled from the Kitten C patterns. */
#include "kokoro.h"
#include "kokoro_weights.h"
#include "../kitten/kitten.h"
#include "../kitten/gen_int8.h"
#include "../kitten/g2p_port.h"
#include <string.h>
#include <math.h>

typedef unsigned int u32;
typedef unsigned char u8;

/* ---------- shared ops ---------- */
static float sigmoidf_(float x){ return 1.0f/(1.0f+expf(-x)); }

/* y[T][out] = x[T][in] @ w[in][out] + b */
/* fp32 matmul: ALBERT int8 activation quantization measurably
 * drifted bert output (corr 0.933 vs 0.993 numpy), T is small. */
static void matmul(const float *x,const float *w,const float *b,
                   float *y,int T,int in,int out){
    for(int t=0;t<T;t++){
        float *yr=y+t*out;
        for(int o=0;o<out;o++) yr[o]=b?b[o]:0.0f;
        for(int i=0;i<in;i++){
            float xv=x[t*in+i];
            const float *wr=w+i*out;
            for(int o=0;o<out;o++) yr[o]+=xv*wr[o];
        }
    }
}
/* conv1d w layout [cin][K][cout], zero pad K/2 (pad arg overrides),
 * dilation, stride. y has T_out rows. */
static void conv(const float *x,const float *w,const float *b,
                 float *y,int T,int cin,int cout,int K,
                 int dilation,int pad,int stride,int T_out){
#ifndef KOKORO_FORCE_FP32
    if(stride==1 && pad==dilation*(K-1)/2 && cout%16==0 &&
       conv_int8_rect(x,w,b,y,T,cin,cout,K,dilation)==0) return;
#endif
    for(int t=0;t<T_out;t++){
        if((t&1023)==0 && kitten_stop_poll()) return;
        float *yr=y+t*cout;
        for(int o=0;o<cout;o++) yr[o]=b?b[o]:0.0f;
        for(int kk=0;kk<K;kk++){
            int src=t*stride+kk*dilation-pad;
            if(src<0||src>=T) continue;
            const float *xr=x+src*cin;
            for(int i=0;i<cin;i++){
                float xv=xr[i];
                const float *wr=w+(i*K+kk)*cout;
                for(int o=0;o<cout;o++) yr[o]+=xv*wr[o];
            }
        }
    }
}
/* w layout [K][cin][cout]: per-tap int8 matmul + scatter-add,
 * fp32 fallback same layout. tmp holds T x cout. */
static void conv_transpose(const float *x,const float *w,const float *b,
                           float *y,float *tmp,int T,int cin,int cout,
                           int K,int stride,int pad){
    int T2=(T-1)*stride+K-2*pad;
    for(int t=0;t<T2;t++)
        for(int o=0;o<cout;o++) y[t*cout+o]=b?b[o]:0.0f;
    for(int kk=0;kk<K;kk++){
        if(kitten_stop_poll()) return;
        const float *wk=w+kk*cin*cout;
        int int8_ok=0;
#ifndef KOKORO_FORCE_FP32
        int8_ok=cout%16==0 &&
            conv_int8_rect(x,wk,0,tmp,T,cin,cout,1,1)==0;
#endif
        if(!int8_ok){
            for(int t=0;t<T;t++){
                float *yr=tmp+t*cout;
                for(int o=0;o<cout;o++) yr[o]=0;
                for(int i=0;i<cin;i++){
                    float xv=x[t*cin+i];
                    const float *wr=wk+i*cout;
                    for(int o=0;o<cout;o++) yr[o]+=xv*wr[o];
                }
            }
        }
        for(int t=0;t<T;t++){
            int o=t*stride+kk-pad;
            if(o<0||o>=T2) continue;
            float *yr=y+o*cout;
            const float *xr=tmp+t*cout;
            for(int c=0;c<cout;c++) yr[c]+=xr[c];
        }
    }
}
static void layernorm(float *x,const float *w,const float *b,
                      int T,int D,float eps){
    for(int t=0;t<T;t++){
        float *r=x+t*D,mu=0,var=0;
        for(int i=0;i<D;i++) mu+=r[i];
        mu/=D;
        for(int i=0;i<D;i++){ float d=r[i]-mu; var+=d*d; }
        float inv=1.0f/sqrtf(var/D+eps);
        for(int i=0;i<D;i++)
            r[i]=(r[i]-mu)*inv*(w?w[i]:1.0f)+(b?b[i]:0.0f);
    }
}
/* BiLSTM H=256, ONNX gate order i,o,f,c. Wm per dir [in][1024],
 * Rm [256][1024], B [2048]. out T x 512. */
static void bilstm256(const float *x,const float *Wm,const float *Rm,
                      const float *B,float *out,int T,int in){
    for(int dir=0;dir<2;dir++){
        float h[256]={0},c[256]={0};
        const float *Wd=Wm+dir*in*1024;
        const float *Rd=Rm+dir*256*1024;
        const float *Bd=B+dir*2048;
        for(int step=0;step<T;step++){
            if((step&15)==0 && kitten_stop_poll()) return;
            int t=dir==0?step:T-1-step;
            float g[1024];
            for(int o=0;o<1024;o++) g[o]=Bd[o]+Bd[1024+o];
            for(int i=0;i<in;i++){
                float xv=x[t*in+i];
                const float *wr=Wd+i*1024;
                for(int o=0;o<1024;o++) g[o]+=xv*wr[o];
            }
            for(int i=0;i<256;i++){
                float hv=h[i];
                const float *rr=Rd+i*1024;
                for(int o=0;o<1024;o++) g[o]+=hv*rr[o];
            }
            for(int i=0;i<256;i++){
                c[i]=sigmoidf_(g[512+i])*c[i]
                    +sigmoidf_(g[i])*tanhf(g[768+i]);
                h[i]=sigmoidf_(g[256+i])*tanhf(c[i]);
            }
            memcpy(out+t*512+dir*256,h,256*sizeof(float));
        }
    }
}
/* AdaIN: instance norm over T per channel, style fc [128][2C].
 * No norm weight/bias in Kokoro (affine=False, numpy-verified). */
static void adain(const float *x,const float *style128,
                  const float *fcw,const float *fcb,
                  float *y,int T,int C){
    float gb[4096]; /* 2*C, C<=1090 decoder concat; 64K cell stack */
    for(int o=0;o<2*C;o++){
        float s=fcb[o];
        for(int i=0;i<128;i++) s+=style128[i]*fcw[i*2*C+o];
        gb[o]=s;
    }
    for(int ch=0;ch<C;ch++){
        double mu=0,var=0;
        for(int t=0;t<T;t++) mu+=x[t*C+ch];
        mu/=T;
        for(int t=0;t<T;t++){ double d=x[t*C+ch]-mu; var+=d*d; }
        float inv=1.0f/sqrtf((float)(var/T)+1e-5f);
        float scale=(1.0f+gb[ch])*inv;
        float shift=gb[C+ch]-(float)mu*scale;
        for(int t=0;t<T;t++) y[t*C+ch]=x[t*C+ch]*scale+shift;
    }
}
static void leaky(float *x,int n,float a){
    for(int i=0;i<n;i++) if(x[i]<0) x[i]*=a;
}

/* ---------- ALBERT: emb128 -> 12 shared layers 768 -> proj512 -- */
int kokoro_albert(const float *W,const int *ids,int T,
                  float *scratch,float *out){
    if(!W||!ids||!scratch||!out||T<=0||T>512) return -1;
    float *h=scratch;
    float *q=h+T*768,*k=q+T*768,*v=k+T*768;
    float *ctx=v+T*768,*att=ctx+T*768,*f=att+12*T*T;
    for(int t=0;t<T;t++){
        if(ids[t]<0||ids[t]>=178) return -1;
        for(int i=0;i<128;i++)
            ctx[t*128+i]=W[KA_WORD_EMB+ids[t]*128+i]
                        +W[KA_POS_EMB+t*128+i]+W[KA_TOK_EMB+i];
    }
    layernorm(ctx,W+KA_EMB_LN_W,W+KA_EMB_LN_B,T,128,1e-12f);
    matmul(ctx,W+KA_MAP_W,W+KA_MAP_B,h,T,128,768);
    for(int layer=0;layer<12;layer++){
        if(kitten_stop_poll()) return -2;
        matmul(h,W+KA_Q_W,W+KA_Q_B,q,T,768,768);
        matmul(h,W+KA_K_W,W+KA_K_B,k,T,768,768);
        matmul(h,W+KA_V_W,W+KA_V_B,v,T,768,768);
        for(int hd=0;hd<12;hd++){
            float *a=att+hd*T*T;
            for(int i=0;i<T;i++){
                float mx=-1e30f;
                for(int j=0;j<T;j++){
                    float s=0;
                    for(int d=0;d<64;d++)
                        s+=q[i*768+hd*64+d]*k[j*768+hd*64+d];
                    a[i*T+j]=s*0.125f;
                    if(a[i*T+j]>mx) mx=a[i*T+j];
                }
                float sum=0;
                for(int j=0;j<T;j++){
                    a[i*T+j]=expf(a[i*T+j]-mx); sum+=a[i*T+j];
                }
                for(int j=0;j<T;j++) a[i*T+j]/=sum;
            }
            for(int i=0;i<T;i++)
                for(int d=0;d<64;d++){
                    float s=0;
                    for(int j=0;j<T;j++)
                        s+=a[i*T+j]*v[j*768+hd*64+d];
                    ctx[i*768+hd*64+d]=s;
                }
        }
        matmul(ctx,W+KA_DENSE_W,W+KA_DENSE_B,q,T,768,768);
        for(int i=0;i<T*768;i++) h[i]+=q[i];
        layernorm(h,W+KA_ATTN_LN_W,W+KA_ATTN_LN_B,T,768,1e-12f);
        matmul(h,W+KA_FFN_W,W+KA_FFN_B,f,T,768,2048);
        for(int i=0;i<T*2048;i++){
            float x=f[i];
            f[i]=0.5f*x*(1.0f+tanhf(0.7978845608f*
                 (x+0.044715f*x*x*x)));
        }
        matmul(f,W+KA_FFN_OUT_W,W+KA_FFN_OUT_B,q,T,2048,768);
        for(int i=0;i<T*768;i++) h[i]+=q[i];
        layernorm(h,W+KA_FULL_LN_W,W+KA_FULL_LN_B,T,768,1e-12f);
    }
    matmul(h,W+KA_PROJ_W,W+KA_PROJ_B,out,T,768,512);
    return 0;
}

/* ---------- text encoder: emb512, 3 CNN k5, BiLSTM256 ---------- */
int kokoro_textenc(const float *W,const int *ids,int T,
                   float *scratch,float *out){
    if(!W||!ids||!scratch||!out||T<=0||T>512) return -1;
    float *x=scratch,*y=scratch+T*512;
    for(int t=0;t<T;t++){
        if(ids[t]<0||ids[t]>=178) return -1;
        memcpy(x+t*512,W+KT_EMB+ids[t]*512,512*sizeof(float));
    }
    const int cw[3]={KT_CNN0_W,KT_CNN1_W,KT_CNN2_W};
    const int cb[3]={KT_CNN0_B,KT_CNN1_B,KT_CNN2_B};
    const int cg[3]={KT_CNN0_G,KT_CNN1_G,KT_CNN2_G};
    const int ct[3]={KT_CNN0_BETA,KT_CNN1_BETA,KT_CNN2_BETA};
    for(int i=0;i<3;i++){
        conv(x,W+cw[i],W+cb[i],y,T,512,512,5,1,2,1,T);
        layernorm(y,W+cg[i],W+ct[i],T,512,1e-5f);
        leaky(y,T*512,0.2f);
        float *tmp=x; x=y; y=tmp;
    }
    bilstm256(x,W+KT_LSTM_W,W+KT_LSTM_R,W+KT_LSTM_B,out,T,512);
    return kitten_stop_poll()?-2:0;
}

/* ---------- predictor: duration + alignment enc ---------------- */
static void adaln512(float *x,const float *sp,const float *fcw,
                     const float *fcb,int T){
    float gb[1024];
    for(int o=0;o<1024;o++){
        float s=fcb[o];
        for(int i=0;i<128;i++) s+=sp[i]*fcw[i*1024+o];
        gb[o]=s;
    }
    for(int t=0;t<T;t++){
        float *r=x+t*512,mu=0,var=0;
        for(int i=0;i<512;i++) mu+=r[i];
        mu/=512;
        for(int i=0;i<512;i++){ float d=r[i]-mu; var+=d*d; }
        float inv=1.0f/sqrtf(var/512+1e-5f);
        for(int i=0;i<512;i++)
            r[i]=(r[i]-mu)*inv*(1.0f+gb[i])+gb[512+i];
    }
}
static void concat_style640(const float *x512,const float *sp,
                            float *out,int T){
    for(int t=0;t<T;t++){
        memcpy(out+t*640,x512+t*512,512*sizeof(float));
        memcpy(out+t*640+512,sp,128*sizeof(float));
    }
}
int kokoro_predictor(const float *W,const float *bert,
                     const float *style,int T,float speed,
                     float *scratch,int *durations,
                     float *logits,float *enc_out){
    if(!W||!bert||!style||!scratch||!durations||T<=0||T>512||
       speed<=0) return -1;
    const float *sp=style+128;
    float *x=scratch,*y=scratch+T*640;
    const int lw[4]={KP_LSTM0_W,KP_LSTM1_W,KP_LSTM2_W,KP_LSTM3_W};
    const int lr[4]={KP_LSTM0_R,KP_LSTM1_R,KP_LSTM2_R,KP_LSTM3_R};
    const int lb[4]={KP_LSTM0_B,KP_LSTM1_B,KP_LSTM2_B,KP_LSTM3_B};
    const int fw[3]={KP_ADALN1_W,KP_ADALN3_W,KP_ADALN5_W};
    const int fb[3]={KP_ADALN1_B,KP_ADALN3_B,KP_ADALN5_B};
    concat_style640(bert,sp,x,T);
    for(int i=0;i<3;i++){
        bilstm256(x,W+lw[i],W+lr[i],W+lb[i],y,T,640);
        adaln512(y,sp,W+fw[i],W+fb[i],T);
        concat_style640(y,sp,x,T);
        if(kitten_stop_poll()) return -2;
    }
    if(enc_out) memcpy(enc_out,x,T*640*sizeof(float));
    bilstm256(x,W+lw[3],W+lr[3],W+lb[3],y,T,640);
    for(int t=0;t<T;t++){
        float sum=0;
        for(int o=0;o<50;o++){
            float s=W[KP_DUR_B+o];
            for(int i=0;i<512;i++)
                s+=y[t*512+i]*W[KP_DUR_W+i*50+o];
            if(logits) logits[t*50+o]=s;
            sum+=sigmoidf_(s);
        }
        int d=(int)lrintf(sum/speed);
        durations[t]=d<1?1:d;
    }
    return 0;
}

/* ---------- AdaIN ResNet block (F0/N + decoder) ---------------- */
struct block_off {
    int n1w,n1b,n2w,n2b,c1x1,poolw,poolb,c1w,c1b,c2w,c2b;
};
#define BOFF_PLAIN(P) {P##_NORM1_FC_W,P##_NORM1_FC_B, \
    P##_NORM2_FC_W,P##_NORM2_FC_B,-1,-1,-1, \
    P##_CONV1_W,P##_CONV1_B,P##_CONV2_W,P##_CONV2_B}
#define BOFF_UP(P) {P##_NORM1_FC_W,P##_NORM1_FC_B, \
    P##_NORM2_FC_W,P##_NORM2_FC_B,P##_CONV1X1_W, \
    P##_POOL_W,P##_POOL_B, \
    P##_CONV1_W,P##_CONV1_B,P##_CONV2_W,P##_CONV2_B}
#define BOFF_1X1(P) {P##_NORM1_FC_W,P##_NORM1_FC_B, \
    P##_NORM2_FC_W,P##_NORM2_FC_B,P##_CONV1X1_W,-1,-1, \
    P##_CONV1_W,P##_CONV1_B,P##_CONV2_W,P##_CONV2_B}

/* x T x cin -> out T2 x cout (T2 = upsample?2T:T).
 * tmp: shortcut T2*cout, y T2*max(cin,cout), z T2*max(cin,cout)
 * (y must hold cout-wide norm2 output when cout>cin). */
static int adain_block(const float *W,const float *style128,
                       const float *x,float *out,float *tmp,
                       const struct block_off *off,
                       int T,int cin,int cout,int upsample){
    int T2=upsample?2*T:T;
    int cmax=cin>cout?cin:cout;
    float *shortcut=tmp;
    float *y=tmp+T2*cout;
    float *z=y+T2*cmax;
    if(off->c1x1>=0){
        const float *w1=W+off->c1x1;
        for(int t=0;t<T2;t++){
            const float *xr=x+(upsample?t/2:t)*cin;
            float *sr=shortcut+t*cout;
            for(int o=0;o<cout;o++) sr[o]=0;
            for(int i=0;i<cin;i++){
                float xv=xr[i];
                const float *wr=w1+i*cout;
                for(int o=0;o<cout;o++) sr[o]+=xv*wr[o];
            }
        }
    }else{
        memcpy(shortcut,x,T*cin*sizeof(float));
    }
    adain(x,style128,W+off->n1w,W+off->n1b,y,T,cin);
    leaky(y,T*cin,0.2f);
    int curT=T;
    if(upsample){
        const float *pw=W+off->poolw,*pb=W+off->poolb;
        for(int t=0;t<T2;t++)
            for(int ch=0;ch<cin;ch++) z[t*cin+ch]=pb[ch];
        for(int t=0;t<T;t++)
            for(int kk=0;kk<3;kk++){
                int o=2*t+kk-1;
                if(o<0||o>=T2) continue;
                for(int ch=0;ch<cin;ch++)
                    z[o*cin+ch]+=y[t*cin+ch]*pw[ch*3+kk];
            }
        memcpy(y,z,T2*cin*sizeof(float));
        curT=T2;
    }
    conv(y,W+off->c1w,W+off->c1b,z,curT,cin,cout,3,1,1,1,curT);
    adain(z,style128,W+off->n2w,W+off->n2b,y,curT,cout);
    leaky(y,curT*cout,0.2f);
    conv(y,W+off->c2w,W+off->c2b,z,curT,cout,cout,3,1,1,1,curT);
    float inv=0.70710678118f;
    for(int i=0;i<curT*cout;i++) out[i]=(z[i]+shortcut[i])*inv;
    return curT;
}

/* ---------- F0 / energy ---------------------------------------- */
static const struct block_off f0_off[3]={
    BOFF_PLAIN(KF_F00),BOFF_UP(KF_F01),BOFF_PLAIN(KF_F02)};
static const struct block_off n_off[3]={
    BOFF_PLAIN(KF_N0),BOFF_UP(KF_N1),BOFF_PLAIN(KF_N2)};

int kokoro_f0n(const float *W,const float *enc,const float *style,
               const int *durations,int T,float *scratch,
               float *f0_out,float *n_out){
    if(!W||!enc||!style||!durations||!scratch||!f0_out||!n_out||
       T<=0||T>512) return -1;
    int frames=0;
    for(int t=0;t<T;t++){
        if(durations[t]<0||durations[t]>1000) return -1;
        frames+=durations[t];
    }
    if(frames<=0||frames>8192) return -1;
    int F=frames;
    float *aligned=scratch;                  /* F x 640 */
    float *shared=aligned+F*640;             /* F x 512 */
    float *bufA=shared+F*512;                /* 2F x 512 */
    float *bufB=bufA+2*F*512;
    float *tmp=bufB+2*F*512;
    int pos=0;
    for(int t=0;t<T;t++)
        for(int r=0;r<durations[t];r++){
            memcpy(aligned+pos*640,enc+t*640,640*sizeof(float));
            pos++;
        }
    bilstm256(aligned,W+KF_SHARED_W,W+KF_SHARED_R,W+KF_SHARED_B,
              shared,F,640);
    if(kitten_stop_poll()) return -2;
    const float *sp=style+128;
    const struct block_off *offs[2]={f0_off,n_off};
    float *outs[2]={f0_out,n_out};
    const int proj_w[2]={KF_F0_PROJ_W,KF_N_PROJ_W};
    const int proj_b[2]={KF_F0_PROJ_B,KF_N_PROJ_B};
    for(int s=0;s<2;s++){
        int curT=adain_block(W,sp,shared,bufA,tmp,&offs[s][0],
                             F,512,512,0);
        curT=adain_block(W,sp,bufA,bufB,tmp,&offs[s][1],
                         curT,512,256,1);
        curT=adain_block(W,sp,bufB,bufA,tmp,&offs[s][2],
                         curT,256,256,0);
        const float *pw=W+proj_w[s];
        float pb=W[proj_b[s]];
        for(int t=0;t<curT;t++){
            float sum=pb;
            for(int i=0;i<256;i++) sum+=bufA[t*256+i]*pw[i];
            outs[s][t]=sum;
        }
        if(kitten_stop_poll()) return -2;
    }
    return 0;
}

/* ---------- decoder front -------------------------------------- */
static const struct block_off dec_off[5]={
    BOFF_1X1(KD_ENCODE),BOFF_1X1(KD_DECODE0),BOFF_1X1(KD_DECODE1),
    BOFF_1X1(KD_DECODE2),BOFF_UP(KD_DECODE3)};

int kokoro_decoder(const float *W,const float *text_enc,
                   const int *durations,int T,const float *f0,
                   const float *n,const float *style,
                   float *scratch,float *out){
    if(!W||!text_enc||!durations||!f0||!n||!style||!scratch||
       !out||T<=0||T>512) return -1;
    int frames=0;
    for(int t=0;t<T;t++){
        if(durations[t]<0||durations[t]>1000) return -1;
        frames+=durations[t];
    }
    if(frames<=0||frames>8192) return -1;
    int F=frames;
    float *asr=scratch;                      /* F x 512 */
    float *asr_res=asr+F*512;                /* F x 64 */
    float *f0c=asr_res+F*64,*nc=f0c+F;
    float *concat=nc+F;                      /* F x 1090 */
    float *bufA=concat+F*1090;               /* 2F x 1024 */
    float *bufB=bufA+2*F*1024;
    float *tmp=bufB+2*F*1024;
    int pos=0;
    for(int t=0;t<T;t++)
        for(int r=0;r<durations[t];r++){
            memcpy(asr+pos*512,text_enc+t*512,512*sizeof(float));
            pos++;
        }
    matmul(asr,W+KD_ASR_RES_W,W+KD_ASR_RES_B,asr_res,F,512,64);
    const float *fw=W+KD_F0_CONV_W,*nw=W+KD_N_CONV_W;
    float fb=W[KD_F0_CONV_B],nb=W[KD_N_CONV_B];
    for(int t=0;t<F;t++){
        float f0a=2*t>0?f0[2*t-1]:0,f0b=f0[2*t],f0d=f0[2*t+1];
        float na=2*t>0?n[2*t-1]:0,nbv=n[2*t],nd=n[2*t+1];
        f0c[t]=f0a*fw[0]+f0b*fw[1]+f0d*fw[2]+fb;
        nc[t]=na*nw[0]+nbv*nw[1]+nd*nw[2]+nb;
    }
    const float *sd=style;
    for(int t=0;t<F;t++){
        memcpy(concat+t*514,asr+t*512,512*sizeof(float));
        concat[t*514+512]=f0c[t];
        concat[t*514+513]=nc[t];
    }
    adain_block(W,sd,concat,bufA,tmp,&dec_off[0],F,514,1024,0);
    for(int blk=0;blk<4;blk++){
        if(kitten_stop_poll()) return -2;
        float *src=(blk%2==0)?bufA:bufB;
        float *dst=(blk%2==0)?bufB:bufA;
        int cout=blk==3?512:1024;
        for(int t=0;t<F;t++){
            memcpy(concat+t*1090,src+t*1024,1024*sizeof(float));
            memcpy(concat+t*1090+1024,asr_res+t*64,64*sizeof(float));
            concat[t*1090+1088]=f0c[t];
            concat[t*1090+1089]=nc[t];
        }
        adain_block(W,sd,concat,dst,tmp,&dec_off[blk+1],
                    F,1090,cout,blk==3);
    }
    memcpy(out,bufA,2*F*512*sizeof(float));
    return 0;
}

/* ---------- generator ------------------------------------------ */
struct gen_off { int fc1w,fc1b,alpha1,c1w,c1b,fc2w,fc2b,alpha2,c2w,c2b; };
#define GOFF(P,J) {P##_ADAIN1_##J##_FC_W,P##_ADAIN1_##J##_FC_B, \
    P##_ALPHA1_##J,P##_CONVS1_##J##_W,P##_CONVS1_##J##_B, \
    P##_ADAIN2_##J##_FC_W,P##_ADAIN2_##J##_FC_B, \
    P##_ALPHA2_##J,P##_CONVS2_##J##_W,P##_CONVS2_##J##_B}
#define GBLOCK(P) {GOFF(P,0),GOFF(P,1),GOFF(P,2)}
/* 0 noise_res.0, 1 noise_res.1, 2..7 resblocks.0..5 */
static const struct gen_off gen_off[8][3]={
    GBLOCK(KG_NOISE_RES0),GBLOCK(KG_NOISE_RES1),
    GBLOCK(KG_RESBLOCKS0),GBLOCK(KG_RESBLOCKS1),
    GBLOCK(KG_RESBLOCKS2),GBLOCK(KG_RESBLOCKS3),
    GBLOCK(KG_RESBLOCKS4),GBLOCK(KG_RESBLOCKS5)};

static float rng_uniform(unsigned *st){
    *st^=*st<<13; *st^=*st>>17; *st^=*st<<5;
    return (*st>>8)*(1.0f/16777216.0f);
}
static float rng_normal(unsigned *st){
    float u1=rng_uniform(st)+1e-9f,u2=rng_uniform(st);
    return sqrtf(-2.0f*logf(u1))*cosf(6.28318530718f*u2);
}
static void adain_snake(const float *x,const float *sd,
                        const float *W,const struct gen_off *off,
                        int second,float *y,int T,int C){
    float gb[512];
    const float *fcw=W+(second?off->fc2w:off->fc1w);
    const float *fcb=W+(second?off->fc2b:off->fc1b);
    const float *alpha=W+(second?off->alpha2:off->alpha1);
    for(int o=0;o<2*C;o++){
        float s=fcb[o];
        for(int i=0;i<128;i++) s+=sd[i]*fcw[i*2*C+o];
        gb[o]=s;
    }
    for(int ch=0;ch<C;ch++){
        double mu=0,var=0;
        for(int t=0;t<T;t++) mu+=x[t*C+ch];
        mu/=T;
        for(int t=0;t<T;t++){ double d=x[t*C+ch]-mu; var+=d*d; }
        float inv=1.0f/sqrtf((float)(var/T)+1e-5f);
        float scale=(1.0f+gb[ch])*inv;
        float shift=gb[C+ch]-(float)mu*scale;
        float a=alpha[ch];
        for(int t=0;t<T;t++){
            float v=x[t*C+ch]*scale+shift;
            float s=sinf(a*v);
            y[t*C+ch]=v+s*s/a;
        }
    }
}
static void resblock(const float *W,const float *sd,float *x,
                     float *tmp,int blk,int T,int C,int K){
    static const int dil[3]={1,3,5};
    float *y=tmp,*z=tmp+T*C;
    for(int j=0;j<3;j++){
        if(kitten_stop_poll()) return;
        const struct gen_off *off=&gen_off[blk][j];
        adain_snake(x,sd,W,off,0,y,T,C);
        conv(y,W+off->c1w,W+off->c1b,z,T,C,C,K,dil[j],
             dil[j]*(K-1)/2,1,T);
        adain_snake(z,sd,W,off,1,y,T,C);
        conv(y,W+off->c2w,W+off->c2b,z,T,C,C,K,1,(K-1)/2,1,T);
        for(int i=0;i<T*C;i++) x[i]+=z[i];
    }
}
int kokoro_generator(const float *W,const float *dec,const float *f0,
                     const float *style,int T2,unsigned seed,
                     float *scratch,float *out){
    if(!W||!dec||!f0||!style||!scratch||!out||T2<=0||T2>4096)
        return -1;
    int S=300*T2;
    int specT=S/5+1;
    int T0=10*T2;
    int T1=60*T2+1;
    float *src=scratch;                      /* S+32 */
    float *spec=src+S+32;                    /* specT x 22 */
    float *bufA=spec+specT*22;               /* T1 x 128 */
    float *bufB=bufA+T1*128;
    float *bufC=bufB+T1*128;
    float *tmp=bufC+T1*128;                  /* 2 x T1 x 128 */
    unsigned rng=seed?seed:0x9e3779b9u;
    /* harmonic source (numpy source(): phase cumsum, random
     * harmonic phase offsets, voiced noise) */
    double phase[9]={0};
    float init_phase[9]={0};
    for(int h=1;h<9;h++)
        init_phase[h]=(rng_uniform(&rng)*2-1)*3.14159265f;
    const float *lw=W+KG_MSOURCE_W;
    float lb=W[KG_MSOURCE_B];
    for(int s=0;s<S;s++){
        float f=f0[s/300];
        float voiced=f>10?1.0f:0.0f;
        float sum=lb;
        for(int h=0;h<9;h++){
            phase[h]+=(double)f*(h+1)/24000.0*6.283185307179586;
            float sine=sinf((float)phase[h]+init_phase[h])
                      *0.1f*voiced;
            float noise=rng_normal(&rng)
                       *(voiced?0.003f:0.1f/3);
            sum+=(sine+noise)*lw[h];
        }
        src[s+10]=tanhf(sum);
    }
    for(int i=0;i<10;i++){ src[i]=src[10]; src[S+10+i]=src[S+9]; }
    /* STFT forward basis (periodic hann 20, 11 bins) into tmp */
    float *fre=tmp,*fim=tmp+220;
    for(int kk=0;kk<20;kk++)
        for(int c=0;c<11;c++){
            float win=0.5f-0.5f*cosf(6.28318530718f*kk/20.0f);
            float ang=-6.28318530718f*c*kk/20.0f;
            fre[kk*11+c]=cosf(ang)*win;
            fim[kk*11+c]=sinf(ang)*win;
        }
    conv(src,fre,0,bufA,S+20,1,11,20,1,0,5,specT);
    conv(src,fim,0,bufB,S+20,1,11,20,1,0,5,specT);
    for(int t=0;t<specT;t++)
        for(int c=0;c<11;c++){
            float re=bufA[t*11+c],im=bufB[t*11+c];
            spec[t*22+c]=sqrtf(re*re+im*im+1e-14f);
            spec[t*22+11+c]=atan2f(im,re);
        }
    const float *sd=style;
    /* stage 0: 512 -> 256, x10 */
    for(int i=0;i<T2*512;i++)
        bufA[i]=dec[i]>0?dec[i]:0.1f*dec[i];
    conv_transpose(bufA,W+KG_UPS0_W,W+KG_UPS0_B,bufB,tmp,
                   T2,512,256,20,10,5);
    conv(spec,W+KG_NOISE_CONV0_W,W+KG_NOISE_CONV0_B,bufC,
         specT,22,256,12,1,3,6,T0);
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufC,tmp,0,T0,256,7);
    for(int i=0;i<T0*256;i++) bufB[i]+=bufC[i];
    memcpy(bufA,bufB,T0*256*sizeof(float));
    memcpy(bufC,bufB,T0*256*sizeof(float));
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufA,tmp,2,T0,256,3);
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufB,tmp,3,T0,256,7);
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufC,tmp,4,T0,256,11);
    for(int i=0;i<T0*256;i++)
        bufA[i]=(bufA[i]+bufB[i]+bufC[i])/3.0f;
    /* stage 1: 256 -> 128, x6, reflection pad (1,0) */
    leaky(bufA,T0*256,0.1f);
    conv_transpose(bufA,W+KG_UPS1_W,W+KG_UPS1_B,bufB,tmp,
                   T0,256,128,12,6,3);
    memmove(bufB+128,bufB,(T1-1)*128*sizeof(float));
    memcpy(bufB,bufB+256,128*sizeof(float));
    conv(spec,W+KG_NOISE_CONV1_W,W+KG_NOISE_CONV1_B,bufC,
         specT,22,128,1,1,0,1,T1);
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufC,tmp,1,T1,128,11);
    for(int i=0;i<T1*128;i++) bufB[i]+=bufC[i];
    memcpy(bufA,bufB,T1*128*sizeof(float));
    memcpy(bufC,bufB,T1*128*sizeof(float));
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufA,tmp,5,T1,128,3);
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufB,tmp,6,T1,128,7);
    if(kitten_stop_poll()) return -2;
    resblock(W,sd,bufC,tmp,7,T1,128,11);
    for(int i=0;i<T1*128;i++)
        bufA[i]=(bufA[i]+bufB[i]+bufC[i])/3.0f;
    leaky(bufA,T1*128,0.01f);
    conv(bufA,W+KG_CONV_POST_W,W+KG_CONV_POST_B,bufB,
         T1,128,22,7,1,3,1,T1);
    /* iSTFT: inverse_basis [22][20], scale x4, trim 10 */
    for(int i=0;i<S+20;i++) out[i]=0;
    const float *ib=W+KG_INVERSE_BASIS;
    for(int t=0;t<T1;t++){
        float sp[22];
        for(int c=0;c<11;c++){
            float mag=expf(bufB[t*22+c]);
            float ph=sinf(bufB[t*22+11+c]);
            sp[c]=mag*cosf(ph);
            sp[11+c]=mag*sinf(ph);
        }
        for(int kk=0;kk<20;kk++){
            float s=0;
            for(int c=0;c<22;c++) s+=sp[c]*ib[c*20+kk];
            out[t*5+kk]+=s*4.0f;
        }
    }
    memmove(out,out+10,S*sizeof(float));
    return kitten_stop_poll()?-2:0;
}
/* ---------- SHA-256 (own, FIPS 180-4) ---------- */


static const u32 sha_k[64] = {
 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,
 0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
 0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,
 0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,
 0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
 0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,
 0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,
 0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
 0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define RR(x,n) (((x)>>(n))|((x)<<(32-(n))))
struct sha256 { u32 h[8]; unsigned long long len; u8 buf[64]; int n; };
static void sha_block(struct sha256 *s, const u8 *p){
    u32 w[64];
    for(int i=0;i<16;i++)
        w[i]=((u32)p[i*4]<<24)|((u32)p[i*4+1]<<16)|((u32)p[i*4+2]<<8)|p[i*4+3];
    for(int i=16;i<64;i++){
        u32 s0=RR(w[i-15],7)^RR(w[i-15],18)^(w[i-15]>>3);
        u32 s1=RR(w[i-2],17)^RR(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    u32 a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],
        g=s->h[6],h=s->h[7];
    for(int i=0;i<64;i++){
        u32 S1=RR(e,6)^RR(e,11)^RR(e,25);
        u32 ch=(e&f)^(~e&g);
        u32 t1=h+S1+ch+sha_k[i]+w[i];
        u32 S0=RR(a,2)^RR(a,13)^RR(a,22);
        u32 mj=(a&b)^(a&c)^(b&c);
        u32 t2=S0+mj;
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;
    s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;
}
static void sha256(const u8 *data, unsigned len, u8 out[32]){
    struct sha256 s = {{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19},0,{0},0};
    s.len=len;
    while(len>=64){ sha_block(&s,data); data+=64; len-=64; }
    u8 tail[128]; int tn=0;
    for(unsigned i=0;i<len;i++) tail[tn++]=data[i];
    tail[tn++]=0x80;
    int total = tn<=56 ? 64 : 128;
    while(tn<total-8) tail[tn++]=0;
    unsigned long long bits=s.len*8;
    for(int i=7;i>=0;i--) tail[tn++]=(u8)(bits>>(i*8));
    sha_block(&s,tail);
    if(total==128) sha_block(&s,tail+64);
    for(int i=0;i<8;i++)
        for(int j=0;j<4;j++) out[i*4+j]=(u8)(s.h[i]>>(24-j*8));
}

/* ---------- driver: pack verify/dequant + chunked synth -------- */
static u32 rd32(const u8 *p){
    return p[0]|((u32)p[1]<<8)|((u32)p[2]<<16)|((u32)p[3]<<24);
}
static float fp16f(unsigned h){
    int sign=(h>>15)&1,exp=(h>>10)&31,frac=h&1023;
    float v;
    if(exp==0) v=frac*5.96046448e-8f;
    else if(exp==31) v=frac?0.0f:3.4028235e38f;
    else { union{u32 u;float f;}c;
           c.u=((u32)(exp-15+127)<<23)|((u32)frac<<13); v=c.f; }
    return sign?-v:v;
}
static const char *mod_names[6]={
    "albert","textenc","predictor","f0n","decoder","generator"};
#define SCRATCH_FLOATS (42000*KOKORO_MAX_T2+8192)
unsigned kokoro_demand_needed(void){
    unsigned w=0;
    for(int i=0;i<6;i++) w+=kokoro_mod_floats[i]*4u;
    return w+130000u*4u
         +(unsigned)SCRATCH_FLOATS*4u
         +512*512*4u*2+512*640*4u
         +8192*4u*2
         +KOKORO_MAX_T2*512*4u
         +(300*KOKORO_MAX_T2+64)*4u
         +(200*KOKORO_MAX_T2+64)*2u
         +KOKORO_MAX_IDS*4u+512*4u+4096u;
}
/* NKTP2 dequantize one module. Tensor record: u32 off, u32 cnt,
 * u8 dtype; dtype1 fp16[cnt]; dtype2 int8[cnt] + f32 scale in
 * record tail (unused); dtype3 u32 cols + f32 scales[cols] +
 * int8[cnt] with per-column scale (column = index % cols). */
static int dequant_module(const u8 *pack,unsigned len,
                          const char *want,float *dst,
                          unsigned dst_floats){
    if(len<12||memcmp(pack,"NKTP2",5)) return -1;
    u32 nmod=rd32(pack+8);
    if(nmod>16) return -1;
    unsigned off=12;
    for(u32 m=0;m<nmod;m++){
        if(off+1>len) return -1;
        unsigned nlen=pack[off++];
        if(nlen>=64||off+nlen+8>len) return -1;
        unsigned wlen=0; while(want[wlen]) wlen++;
        int match=nlen==wlen;
        for(unsigned i=0;match&&i<nlen;i++)
            if(pack[off+i]!=(u8)want[i]) match=0;
        off+=nlen;
        u32 total=rd32(pack+off),ntens=rd32(pack+off+4); off+=8;
        if(ntens>4096) return -1;
        if(match&&total!=dst_floats) return -1;
        for(u32 t=0;t<ntens;t++){
            if(off+9>len) return -1;
            u32 toff=rd32(pack+off),cnt=rd32(pack+off+4);
            unsigned dtype=pack[off+8];
            off+=9;
            if(dtype==1){
                if(off+cnt*2u>len) return -1;
                if(match){
                    if(toff>total||cnt>total-toff) return -1;
                    for(u32 i=0;i<cnt;i++)
                        dst[toff+i]=fp16f(pack[off+i*2]|
                                          (pack[off+i*2+1]<<8));
                }
                off+=cnt*2u;
            }else if(dtype==3){
                if(off+4>len) return -1;
                u32 cols=rd32(pack+off); off+=4;
                if(cols==0||cols>8192||cnt%cols) return -1;
                if(off+cols*4u+cnt>len) return -1;
                if(match){
                    if(toff>total||cnt>total-toff) return -1;
                    const u8 *scales=pack+off;
                    const signed char *q=(const signed char*)
                                         (pack+off+cols*4u);
                    for(u32 i=0;i<cnt;i++){
                        union{u32 u;float f;} sc;
                        sc.u=rd32(scales+(i%cols)*4u);
                        dst[toff+i]=q[i]*sc.f;
                    }
                }
                off+=cols*4u+cnt;
            }else return -1;
        }
        if(match) return 0;
    }
    return -1;
}
int kokoro_init(struct kokoro_state *st,const unsigned char *pack,
                unsigned pack_len,void *demand,unsigned demand_cap){
    memset(st,0,sizeof *st);
    if(kokoro_demand_needed()>demand_cap) return KOKORO_ERR_MEM;
    if(pack_len<12||memcmp(pack,"NKOK1",5)) return KOKORO_ERR_PACK;
    u32 nsec=rd32(pack+8);
    if(nsec!=3||pack_len<12+nsec*56u) return KOKORO_ERR_PACK;
    st->pack=pack; st->pack_len=pack_len;
    for(u32 i=0;i<nsec;i++){
        const u8 *e=pack+12+i*56u;
        u32 off=rd32(e+16),slen=rd32(e+20);
        if(off>pack_len||slen>pack_len-off) return KOKORO_ERR_PACK;
        u8 digest[32];
        sha256(pack+off,slen,digest);
        if(memcmp(digest,e+24,32)) return KOKORO_ERR_PACK;
        if(!memcmp(e,"model",6)){ st->model=pack+off; st->model_len=slen; }
        else if(!memcmp(e,"voices",7)){ st->voices=pack+off; st->voices_len=slen; }
        else if(!memcmp(e,"g2p",4)){ st->g2p=pack+off; st->g2p_len=slen; }
        else return KOKORO_ERR_PACK;
    }
    if(!st->model||!st->voices||!st->g2p) return KOKORO_ERR_PACK;
    if(memcmp(st->model,"NKTP2",5)||memcmp(st->voices,"NKTV1",5)||
       memcmp(st->g2p,"NKTG1",5)) return KOKORO_ERR_PACK;
    u8 *p=(u8*)demand;
    for(int i=0;i<6;i++){
        st->w[i]=(float*)p; p+=kokoro_mod_floats[i]*4u;
        if(dequant_module(st->model,st->model_len,mod_names[i],
                          st->w[i],kokoro_mod_floats[i]))
            return KOKORO_ERR_PACK;
    }
    unsigned *gidx=(unsigned*)p; p+=130000u*4u;
    if(g2p_index(st->g2p,st->g2p_len,gidx,130000,&st->g2p_state)<=0)
        return KOKORO_ERR_PACK;
    st->scratch=(float*)p; p+=(unsigned)SCRATCH_FLOATS*4u;
    st->bert=(float*)p; p+=512*512*4u;
    st->text=(float*)p; p+=512*512*4u;
    st->enc=(float*)p; p+=512*640*4u;
    st->f0=(float*)p; p+=8192*4u;
    st->en=(float*)p; p+=8192*4u;
    st->dec=(float*)p; p+=KOKORO_MAX_T2*512*4u;
    st->pcm24=(float*)p; p+=(300*KOKORO_MAX_T2+64)*4u;
    st->pcm16=(short*)p; p+=(200*KOKORO_MAX_T2+64)*2u;
    st->ids=(int*)p; p+=KOKORO_MAX_IDS*4u;
    st->dur=(int*)p;
    return KOKORO_OK;
}
static const char *voice_names[8]={
    "af_heart","af_bella","af_nicole","af_sarah",
    "am_adam","am_michael","bf_emma","bm_george"};
static const char *voice_alias[8]={
    "heart","bella","nicole","sarah",
    "adam","michael","emma","george"};
static int name_eq(const char *a,const char *b){
    while(*a&&*b){
        char ca=*a,cb=*b;
        if(ca>='A'&&ca<='Z') ca+=32;
        if(cb>='A'&&cb<='Z') cb+=32;
        if(ca!=cb) return 0;
        a++; b++;
    }
    return *a==*b;
}
int kokoro_voice_index(const char *name){
    if(!name||!*name) return 0;
    for(int i=0;i<8;i++)
        if(name_eq(name,voice_alias[i])||name_eq(name,voice_names[i]))
            return i;
    return -1;
}
static const u8 *voice_table(struct kokoro_state *st,int idx,
                             unsigned *rows,unsigned *cols){
    const u8 *vp=st->voices;
    if(st->voices_len<12||rd32(vp+8)!=8) return 0;
    unsigned off=12;
    for(int i=0;i<8;i++){
        if(off+1>st->voices_len) return 0;
        unsigned nlen=vp[off++];
        if(off+nlen+8>st->voices_len) return 0;
        off+=nlen;
        unsigned r=rd32(vp+off),c=rd32(vp+off+4); off+=8;
        if(r!=510||c!=256) return 0;
        if(off+r*c*2u>st->voices_len) return 0;
        if(i==idx){ *rows=r; *cols=c; return vp+off; }
        off+=r*c*2u;
    }
    return 0;
}
/* Same polish as Kitten: pause trim, peak limit, 24k->16k
 * decimate, 3 ms edge fades, 5 ms crossfade held tail. */
static int emit_chunk(struct kokoro_state *st,const float *pcm,int n,
                      kokoro_pcm_cb cb,void *ctx,int last){
    int lo=0,hi=n;
    while(lo<n&&fabsf(pcm[lo])<0.004f) lo++;
    while(hi>lo&&fabsf(pcm[hi-1])<0.004f) hi--;
    lo-=720; if(lo<0) lo=0;
    hi+=720; if(hi>n) hi=n;
    if(hi<=lo){ lo=0; hi=n; }
    float peak=0;
    for(int i=lo;i<hi;i++) if(fabsf(pcm[i])>peak) peak=fabsf(pcm[i]);
    float gain=peak>0.92f?0.92f/peak:1.0f;
    int out_n=(hi-lo)*2/3;
    if(out_n>200*KOKORO_MAX_T2) out_n=200*KOKORO_MAX_T2;
    for(int i=0;i<out_n;i++){
        float pos=lo+i*1.5f;
        int j=(int)pos; float fr=pos-j;
        float v=pcm[j]*(1-fr)+(j+1<hi?pcm[j+1]:pcm[j])*fr;
        v*=gain;
        if(i<48) v*=i/48.0f;
        if(out_n-i<48) v*=(out_n-i)/48.0f;
        st->pcm16[i]=(short)(v>1?32767:v<-1?-32767:v*32767.0f);
    }
    if(st->tail_n>0){
        int xf=st->tail_n<out_n?st->tail_n:out_n;
        for(int i=0;i<xf;i++){
            float a=(float)i/xf;
            float v=st->tail[i]*(1-a)+st->pcm16[i]/32767.0f*a;
            st->pcm16[i]=(short)(v*32767.0f);
        }
        st->tail_n=0;
    }
    int send_n=out_n;
    if(!last&&out_n>80){
        for(int i=0;i<80;i++)
            st->tail[i]=st->pcm16[out_n-80+i]/32767.0f;
        st->tail_n=80;
        send_n=out_n-80;
    }
    if(send_n>0&&cb(ctx,st->pcm16,send_n)) return KOKORO_ERR_STOP;
    return KOKORO_OK;
}
static int synth_range(struct kokoro_state *st,int voice_idx,
                       float speed,int start,int end,int last,
                       unsigned seed,kokoro_pcm_cb cb,void *ctx){
    if(kitten_stop_poll()) return KOKORO_ERR_STOP;
    int ct=end-start+2;
    if(ct>512) return KOKORO_ERR_TEXT;
    int cids[512];
    cids[0]=0;
    for(int i=0;i<end-start;i++) cids[i+1]=st->ids[start+i];
    cids[ct-1]=0;
    unsigned rows,cols;
    const u8 *table=voice_table(st,voice_idx,&rows,&cols);
    if(!table) return KOKORO_ERR_PACK;
    int row=ct<509?ct:509;
    const u8 *sp=table+(unsigned)row*cols*2u;
    for(int i=0;i<256;i++)
        st->style[i]=fp16f(sp[i*2]|(sp[i*2+1]<<8));
    int rc;
    kitten_stage(1); rc=kokoro_albert(st->w[0],cids,ct,st->scratch,st->bert);
    if(rc) return rc==-2?KOKORO_ERR_STOP:KOKORO_ERR_PACK;
    kitten_stage(2); rc=kokoro_textenc(st->w[1],cids,ct,st->scratch,st->text);
    if(rc) return rc==-2?KOKORO_ERR_STOP:KOKORO_ERR_PACK;
    if(kitten_stop_poll()) return KOKORO_ERR_STOP;
    kitten_stage(3); rc=kokoro_predictor(st->w[2],st->bert,st->style,ct,speed,
                        st->scratch,st->dur,0,st->enc);
    if(rc) return rc==-2?KOKORO_ERR_STOP:KOKORO_ERR_PACK;
    if(kitten_stop_poll()) return KOKORO_ERR_STOP;
    int frames=0;
    for(int i=0;i<ct;i++) frames+=st->dur[i];
    if(frames*2>KOKORO_TARGET_T2&&end-start>12){
        int mid=start+(end-start)/2;
        for(int i=mid;i>start+6;i--)
            if(st->ids[i-1]==16){ mid=i; break; }
        rc=synth_range(st,voice_idx,speed,start,mid,0,seed,cb,ctx);
        if(rc) return rc;
        return synth_range(st,voice_idx,speed,mid,end,last,
                           seed+1,cb,ctx);
    }
    if(frames<=0||frames*2>KOKORO_MAX_T2) return KOKORO_ERR_TEXT;
    kitten_stage(4); rc=kokoro_f0n(st->w[3],st->enc,st->style,st->dur,ct,
                  st->scratch,st->f0,st->en);
    if(rc) return rc==-2?KOKORO_ERR_STOP:KOKORO_ERR_PACK;
    if(kitten_stop_poll()) return KOKORO_ERR_STOP;
    kitten_stage(5); rc=kokoro_decoder(st->w[4],st->text,st->dur,ct,st->f0,st->en,
                      st->style,st->scratch,st->dec);
    if(rc) return rc==-2?KOKORO_ERR_STOP:KOKORO_ERR_PACK;
    kitten_stage(6); rc=kokoro_generator(st->w[5],st->dec,st->f0,st->style,
                        frames*2,seed,st->scratch,st->pcm24);
    if(rc) return rc==-2?KOKORO_ERR_STOP:KOKORO_ERR_PACK;
    return emit_chunk(st,st->pcm24,300*frames*2,cb,ctx,last);
}
int kokoro_speak(struct kokoro_state *st,const char *voice,
                 float speed,const char *text,
                 kokoro_pcm_cb cb,void *ctx){
    int vi=kokoro_voice_index(voice);
    if(vi<0) return KOKORO_ERR_VOICE;
    if(speed<0.5f) speed=0.5f;
    if(speed>2.0f) speed=2.0f;
    int T=g2p_tokenize(st->g2p,st->g2p_len,text,st->ids,
                       KOKORO_MAX_IDS,&st->g2p_state);
    if(T<3) return KOKORO_ERR_TEXT;
    st->tail_n=0;
    int start=1,chunk=0;
    while(start<T-1){
        int end=start;
        while(end<T-1&&end-start<KOKORO_CHUNK_IDS){
            end++;
            int id=st->ids[end-1];
            if((id==4||id==3||id==5||id==6)&&end-start>=16) break;
        }
        if(end<T-1){
            for(int i=end;i>start+12;i--)
                if(st->ids[i-1]==16){ end=i; break; }
        }
        int rc=synth_range(st,vi,speed,start,end,end>=T-1,
                           1234u+chunk*7919u,cb,ctx);
        if(rc) return rc;
        start=end; chunk++;
    }
    return KOKORO_OK;
}
