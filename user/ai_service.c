/* Noema local AI service: a real transformer inference engine running in
 * its own ring-3 cell.
 *
 * The model (.noem format, produced by tools/train_model.py) is preloaded
 * into this cell's private arena by the kernel at spawn. Weights are int8
 * with per-output-channel scales; activations are float32 (SSE). Decoding
 * is incremental with a KV cache. Sampling supports temperature, top-k
 * and top-p. Requests arrive as kernel IPC messages; responses stream
 * back as IPC chunks; a CANCEL message is polled between tokens.
 *
 * This cell holds only the ai-agent principal (READ+EXEC+IPC). It cannot
 * write objects, use the network, read the keyboard, or touch kernel
 * memory. The model proposes text; deterministic kernel code enforces
 * every permission. That separation is the security design.
 *
 * Build as a host binary for off-target testing:
 *   gcc -O2 -DAI_HOST_TEST -Ikernel user/ai_service.c -o /tmp/ai_service -lm
 *   /tmp/ai_service models/noema-tiny.noem "Noema is" 120 70            */
#include "syscall.h"

typedef unsigned int u32;
typedef unsigned char u8;
typedef signed char i8;
#ifndef NULL
#define NULL ((void*)0)
#endif

#ifdef AI_HOST_TEST
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void svc_print(const char*s){ fputs(s,stdout); }
static void svc_print_int(int v){ printf("%d",v); }
static int svc_ticks(void){ return (int)(clock()*100/CLOCKS_PER_SEC); }
static int svc_getpid(void){ return 99; }
static int svc_ipc_send(int dst,const char*buf,int len){
    (void)dst;(void)buf;(void)len; return 0;
}
static int svc_ipc_recv(char*buf,int len,int timeout){
    (void)buf;(void)len;(void)timeout; return 0;
}
static int svc_ipc_sender(void){ return -1; }
#else
#include "libnoema.h"
static int svc_ticks(void){ return ticks(); }
static int svc_getpid(void){ return getpid(); }
static int svc_ipc_send(int dst,const char*buf,int len){
    return sys3(SYS_IPC_SEND,dst,(int)buf,len);
}
static int svc_ipc_recv(char*buf,int len,int timeout){
    return sys3(SYS_IPC_RECV,(int)buf,len,timeout);
}
static int svc_ipc_sender(void){ return sys0(SYS_IPC_SENDER); }
#endif

/* ---------------- small helpers ---------------- */
static int s_len(const char*s){ int n=0; while(s[n]) n++; return n; }
static int s_starts(const char*s,const char*prefix){
    int i=0; while(prefix[i]){ if(s[i]!=prefix[i]) return 0; i++; } return 1;
}
static void s_copy(char*dst,const char*src,int max){
    int i=0; while(src[i]&&i<max-1){ dst[i]=src[i]; i++; } dst[i]=0;
}
static float f_sqrt(float x){
#ifdef AI_HOST_TEST
    extern double sqrt(double);
    return (float)sqrt(x);
#else
    float r;
    __asm__("sqrtss %1,%0":"=x"(r):"x"(x));
    return r;
#endif
}
static float f_exp(float x){
    if(x<-30.0f) return 0.0f;
    if(x>30.0f) x=30.0f;
    /* range reduction: exp(x) = 2^k * exp(r), |r| <= ln2/2 */
    float kf=x*1.4426950408889634f;
    int k=(int)(kf+(kf>=0?0.5f:-0.5f));
    float r=x-(float)k*0.6931471805599453f;
    float p=1.0f+r*(1.0f+r*(0.5f+r*(0.16666667f+r*(0.041666668f+
            r*(0.008333334f+r*0.0013888889f)))));
    /* multiply by 2^k via exponent bits */
    union { u32 u; float f; } v;
    v.u=(u32)(k+127)<<23;
    return p*v.f;
}

/* ---------------- model ---------------- */
#define MAX_LAYERS 8
struct layer_w {
    const float *ln1w,*ln1b,*ln2w,*ln2b;
    const i8 *wq,*wk,*wv,*wo,*w1,*w2;
    const float *sq,*sk,*sv,*so,*s1,*s2;
    const float *bq,*bk,*bv,*bo,*b1,*b2;
};
struct model_state {
    int vocab,d,layers,heads,ctx,ffn,params;
    int tokenizer;              /* 0 char, 1 BPE byte-fallback */
    int merge_count;
    const unsigned short *merges;   /* [merge_count][2] token pairs */
    char vocab_chars[129];
    const i8 *tok_emb,*pos_emb;
    const float *tok_scale,*pos_scale;
    struct layer_w layer[MAX_LAYERS];
    const float *lnfw,*lnfb;
    float *kv;                  /* [layers][2][ctx][d] */
    float *x,*h,*q,*k,*v,*attn,*ff,*logits,*scores;
    float *sample_probs;
    int *sample_idx;
    int valid;
    char name[32];
};
struct pending { int sender; char msg[768]; };
struct ai_state {
    struct model_state m;
    u32 rng_state;
    int stat_requests, stat_tokens;
    char context_text[1024];
    int context_len;
    struct pending pending_q[4];
    int pending_head,pending_tail,pending_count;
    int gen_streamed;
    char gen_buf[2048];
    int gen_len;
};
/* Mutable state lives in the cell arena, not in globals: code pages are
 * read-only. Fixed slot between launch config and the model bytes. */
#ifdef AI_HOST_TEST
static struct ai_state host_state;
static struct ai_state*state_ptr(void){ return &host_state; }
#else
static struct ai_state*state_ptr(void){
    return (struct ai_state*)(USER_ARENA+0x100);
}
#endif
#define ST (*state_ptr())
#define M (ST.m)
static u32 rng_next(void){
    u32 x=ST.rng_state;
    x^=x<<13; x^=x>>17; x^=x<<5;
    ST.rng_state=x;
    return x;
}
static float rng_float(void){ return (rng_next()>>8)*(1.0f/16777216.0f); }

static u32 rd32(const u8*p){
    return (u32)p[0]|((u32)p[1]<<8)|((u32)p[2]<<16)|((u32)p[3]<<24);
}
static u32 fnv1a(const u8*data,u32 len){
    u32 h=2166136261u;
    for(u32 i=0;i<len;i++){ h^=data[i]; h*=16777619u; }
    return h;
}

/* Validate and map the model in the arena. Returns 0 or an error code;
 * the caller prints and exits - a corrupt model must never run. */
static int model_load(const u8*model,u32 model_len,u8*scratch,u32 scratch_cap){
    if(model_len<192) return 1;
    if(!(model[0]=='N'&&model[1]=='O'&&model[2]=='E'&&model[3]=='M')) return 2;
    int version=(int)rd32(model+4);
    if(version!=1&&version!=2) return 3;
    M.vocab=(int)rd32(model+8);
    M.d=(int)rd32(model+12);
    M.layers=(int)rd32(model+16);
    M.heads=(int)rd32(model+20);
    M.ctx=(int)rd32(model+24);
    M.ffn=(int)rd32(model+28);
    M.params=(int)rd32(model+32);
    u32 checksum=rd32(model+36);
    M.tokenizer=version==2?(int)rd32(model+40):0;
    M.merge_count=version==2?(int)rd32(model+44):0;
    if(M.vocab<8||M.vocab>1024||M.d<8||M.d>192||M.layers<1||
       M.layers>MAX_LAYERS||M.heads<1||M.heads>8||M.d%M.heads!=0||
       M.ctx<8||M.ctx>256||M.ffn<M.d||M.ffn>768)
        return 4;
    if(M.tokenizer==1){
        if(M.merge_count<0||M.merge_count>768||
           M.vocab!=256+M.merge_count)
            return 4;
    } else if(M.tokenizer!=0||M.vocab>128) return 4;
    const u8*end=model+model_len;
    const u8*p;
    if(version==2){
        if(fnv1a(model+64,model_len-64)!=checksum) return 5;
        M.merges=(const unsigned short*)(model+64);
        p=model+64+M.merge_count*4;
        if(p>end) return 6;
        /* merge pairs must reference earlier tokens */
        for(int i=0;i<M.merge_count;i++){
            int a=M.merges[i*2],b=M.merges[i*2+1];
            if(a>=256+i||b>=256+i) return 4;
        }
    } else {
        for(int i=0;i<128;i++) M.vocab_chars[i]=(char)model[64+i];
        M.vocab_chars[128]=0;
        p=model+192;
        if(fnv1a(p,(u32)(end-p))!=checksum) return 5;
    }
    /* walk tensors, checking every bound */
    #define TAKE_I8(n) (p+(n)<=end ? (const i8*)(p) : NULL); p+=(n)
    #define TAKE_F32(n) (p+(n)*4<=end ? (const float*)(p) : NULL); p+=(n)*4
    M.tok_emb=TAKE_I8(M.vocab*M.d);       M.tok_scale=TAKE_F32(M.vocab);
    M.pos_emb=TAKE_I8(M.ctx*M.d);         M.pos_scale=TAKE_F32(M.ctx);
    if(!M.tok_emb||!M.tok_scale||!M.pos_emb||!M.pos_scale) return 6;
    for(int i=0;i<M.layers;i++){
        struct layer_w*L=&M.layer[i];
        L->ln1w=TAKE_F32(M.d); L->ln1b=TAKE_F32(M.d);
        L->wq=TAKE_I8(M.d*M.d); L->sq=TAKE_F32(M.d); L->bq=TAKE_F32(M.d);
        L->wk=TAKE_I8(M.d*M.d); L->sk=TAKE_F32(M.d); L->bk=TAKE_F32(M.d);
        L->wv=TAKE_I8(M.d*M.d); L->sv=TAKE_F32(M.d); L->bv=TAKE_F32(M.d);
        L->wo=TAKE_I8(M.d*M.d); L->so=TAKE_F32(M.d); L->bo=TAKE_F32(M.d);
        L->ln2w=TAKE_F32(M.d); L->ln2b=TAKE_F32(M.d);
        L->w1=TAKE_I8(M.ffn*M.d); L->s1=TAKE_F32(M.ffn); L->b1=TAKE_F32(M.ffn);
        L->w2=TAKE_I8(M.d*M.ffn); L->s2=TAKE_F32(M.d); L->b2=TAKE_F32(M.d);
        if(!L->ln1w||!L->wq||!L->wk||!L->wv||!L->wo||!L->ln2w||!L->w1||!L->w2)
            return 6;
    }
    M.lnfw=TAKE_F32(M.d); M.lnfb=TAKE_F32(M.d);
    if(!M.lnfw||!M.lnfb) return 6;
    if(p!=end) return 7;                /* trailing bytes: size mismatch */
    #undef TAKE_I8
    #undef TAKE_F32
    /* scratch layout */
    u32 need=(u32)(M.layers*2*M.ctx*M.d + 6*M.d + M.ffn + M.vocab*3 +
                   M.heads*M.ctx)*4;
    if(need>scratch_cap) return 8;
    float*f=(float*)scratch;
    M.kv=f;     f+=M.layers*2*M.ctx*M.d;
    M.x=f;      f+=M.d;
    M.h=f;      f+=M.d;
    M.q=f;      f+=M.d;
    M.k=f;      f+=M.d;
    M.v=f;      f+=M.d;
    M.attn=f;   f+=M.d;
    M.ff=f;     f+=M.ffn;
    M.logits=f; f+=M.vocab;
    M.sample_probs=f; f+=M.vocab;
    M.sample_idx=(int*)f; f+=M.vocab;
    M.scores=f;
    M.valid=1;
    return 0;
}

/* ---------------- inference ---------------- */
static void layernorm(const float*x,const float*w,const float*b,float*out,int d){
    float mean=0;
    for(int i=0;i<d;i++) mean+=x[i];
    mean/=d;
    float var=0;
    for(int i=0;i<d;i++){ float t=x[i]-mean; var+=t*t; }
    var/=d;
    float inv=1.0f/f_sqrt(var+1e-5f);
    for(int i=0;i<d;i++) out[i]=(x[i]-mean)*inv*w[i]+b[i];
}
/* y[out] = bias + scale * (W int8 [out][in] . x[in]) */
static void matvec_q(const i8*W,const float*scale,const float*bias,
                     const float*x,float*y,int in,int out){
    for(int j=0;j<out;j++){
        const i8*row=W+j*in;
        float acc=0;
        for(int i=0;i<in;i++) acc+=(float)row[i]*x[i];
        y[j]=bias[j]+scale[j]*acc;
    }
}
static void forward_token(int token,int pos){
    int D=M.d,H=M.heads,Dh=D/H;
    float tok_s=M.tok_scale[token], pos_s=M.pos_scale[pos];
    for(int i=0;i<D;i++)
        M.x[i]=M.tok_emb[token*D+i]*tok_s + M.pos_emb[pos*D+i]*pos_s;
    for(int li=0;li<M.layers;li++){
        struct layer_w*L=&M.layer[li];
        layernorm(M.x,L->ln1w,L->ln1b,M.h,D);
        matvec_q(L->wq,L->sq,L->bq,M.h,M.q,D,D);
        matvec_q(L->wk,L->sk,L->bk,M.h,M.k,D,D);
        matvec_q(L->wv,L->sv,L->bv,M.h,M.v,D,D);
        float*K=M.kv+(li*2+0)*M.ctx*D;
        float*V=M.kv+(li*2+1)*M.ctx*D;
        for(int i=0;i<D;i++){ K[pos*D+i]=M.k[i]; V[pos*D+i]=M.v[i]; }
        for(int i=0;i<D;i++) M.attn[i]=0;
        float attn_scale=1.0f/f_sqrt((float)Dh);
        for(int head=0;head<H;head++){
            float*sc=M.scores+head*M.ctx;
            float mx=-1e30f;
            for(int t=0;t<=pos;t++){
                float acc=0;
                const float*kt=K+t*D+head*Dh;
                const float*qh=M.q+head*Dh;
                for(int i=0;i<Dh;i++) acc+=qh[i]*kt[i];
                sc[t]=acc*attn_scale;
                if(sc[t]>mx) mx=sc[t];
            }
            float sum=0;
            for(int t=0;t<=pos;t++){ sc[t]=f_exp(sc[t]-mx); sum+=sc[t]; }
            float inv=1.0f/sum;
            for(int t=0;t<=pos;t++){
                float w=sc[t]*inv;
                const float*vt=V+t*D+head*Dh;
                float*oh=M.attn+head*Dh;
                for(int i=0;i<Dh;i++) oh[i]+=w*vt[i];
            }
        }
        matvec_q(L->wo,L->so,L->bo,M.attn,M.h,D,D);
        for(int i=0;i<D;i++) M.x[i]+=M.h[i];
        layernorm(M.x,L->ln2w,L->ln2b,M.h,D);
        matvec_q(L->w1,L->s1,L->b1,M.h,M.ff,D,M.ffn);
        for(int i=0;i<M.ffn;i++) if(M.ff[i]<0) M.ff[i]=0;
        matvec_q(L->w2,L->s2,L->b2,M.ff,M.h,M.ffn,D);
        for(int i=0;i<D;i++) M.x[i]+=M.h[i];
    }
    layernorm(M.x,M.lnfw,M.lnfb,M.h,D);
    for(int v=0;v<M.vocab;v++){
        const i8*row=M.tok_emb+v*D;
        float acc=0;
        for(int i=0;i<D;i++) acc+=(float)row[i]*M.h[i];
        M.logits[v]=acc*M.tok_scale[v];
    }
}
static int sample_token(float temp){
    if(temp<=0.01f){
        int best=0;
        for(int i=1;i<M.vocab;i++) if(M.logits[i]>M.logits[best]) best=i;
        return best;
    }
    /* temperature + top-k(40) + top-p(0.9) */
    float*probs=M.sample_probs;
    int*idx=M.sample_idx;
    float mx=-1e30f;
    for(int i=0;i<M.vocab;i++){
        probs[i]=M.logits[i]/temp;
        if(probs[i]>mx) mx=probs[i];
        idx[i]=i;
    }
    float sum=0;
    for(int i=0;i<M.vocab;i++){ probs[i]=f_exp(probs[i]-mx); sum+=probs[i]; }
    for(int i=0;i<M.vocab;i++) probs[i]/=sum;
    for(int i=0;i<M.vocab;i++)              /* insertion sort desc */
        for(int j=i;j>0&&probs[idx[j]]>probs[idx[j-1]];j--){
            int t=idx[j]; idx[j]=idx[j-1]; idx[j-1]=t;
        }
    int keep=M.vocab<40?M.vocab:40;
    float cum=0;
    int cut=keep;
    for(int i=0;i<keep;i++){
        cum+=probs[idx[i]];
        if(cum>=0.9f){ cut=i+1; break; }
    }
    float total=0;
    for(int i=0;i<cut;i++) total+=probs[idx[i]];
    float r=rng_float()*total;
    for(int i=0;i<cut;i++){
        r-=probs[idx[i]];
        if(r<=0) return idx[i];
    }
    return idx[cut-1];
}
static int encode_char(char c){
    for(int i=0;i<M.vocab;i++) if(M.vocab_chars[i]==c) return i;
    for(int i=0;i<M.vocab;i++) if(M.vocab_chars[i]==' ') return i;
    return 0;
}
/* Encode text to token ids. BPE: pretokenize exactly like the trainer
 * (optional leading space + letters / digits / punctuation, else a
 * whitespace run), then within each piece repeatedly merge the
 * lowest-rank adjacent pair (merge table order is rank order). */
static int is_alpha_c(char c){
    return (c>='a'&&c<='z')||(c>='A'&&c<='Z');
}
static int is_digit_c(char c){ return c>='0'&&c<='9'; }
static int is_space_c(char c){
    return c==' '||c=='\n'||c=='\t'||c=='\r';
}
static int encode_text(const char*text,int len,int*tokens,int max_tokens){
    if(M.tokenizer==0){
        int n=len<max_tokens?len:max_tokens;
        for(int i=0;i<n;i++) tokens[i]=encode_char(text[i]);
        return n;
    }
    int total=0;
    int i=0;
    while(i<len&&total<max_tokens){
        int start=i;
        char c=text[i];
        char next=i+1<len?text[i+1]:0;
        if(is_alpha_c(c)||(c==' '&&is_alpha_c(next))){
            if(c==' ') i++;
            while(i<len&&is_alpha_c(text[i])) i++;
        } else if(is_digit_c(c)||(c==' '&&is_digit_c(next))){
            if(c==' ') i++;
            while(i<len&&is_digit_c(text[i])) i++;
        } else if((!is_space_c(c)&&!is_alpha_c(c)&&!is_digit_c(c))||
                  (c==' '&&next&&!is_space_c(next)&&
                   !is_alpha_c(next)&&!is_digit_c(next))){
            if(c==' ') i++;
            while(i<len&&!is_space_c(text[i])&&!is_alpha_c(text[i])&&
                  !is_digit_c(text[i])) i++;
        } else {
            while(i<len&&is_space_c(text[i])) i++;
        }
        int piece_start=total;
        for(int j=start;j<i&&total<max_tokens;j++)
            tokens[total++]=(u8)text[j];
        int n=total-piece_start;
        while(n>=2){
            int best_rank=-1,best_i=-1;
            for(int a=0;a<n-1;a++){
                for(int r=0;r<M.merge_count;r++){
                    if(M.merges[r*2]==tokens[piece_start+a]&&
                       M.merges[r*2+1]==tokens[piece_start+a+1]){
                        if(best_rank<0||r<best_rank){
                            best_rank=r; best_i=a;
                        }
                        break;
                    }
                }
            }
            if(best_i<0) break;
            tokens[piece_start+best_i]=256+best_rank;
            for(int a=best_i+1;a<n-1;a++)
                tokens[piece_start+a]=tokens[piece_start+a+1];
            n--;
            total--;
        }
    }
    return total;
}
/* Append a token's bytes to buf at *pos (bounded). */
static void decode_token_append(int token,char*buf,int*pos,int cap){
    if(M.tokenizer==0){
        if(*pos<cap-1){ buf[*pos]=M.vocab_chars[token]; (*pos)++; }
        buf[*pos]=0;
        return;
    }
    int stack[64];
    int sp=0;
    stack[sp++]=token;
    while(sp>0){
        int t=stack[--sp];
        if(t<256){
            if(*pos<cap-1){ buf[*pos]=(char)t; (*pos)++; }
        } else {
            int r=t-256;
            if(r>=0&&r<M.merge_count&&sp<62){
                stack[sp++]=M.merges[r*2+1];
                stack[sp++]=M.merges[r*2];
            }
        }
    }
    buf[*pos]=0;
}

/* ---------------- service state (in arena, see ai_state) ---------------- */

static void send_msg(int dst,const char*msg){
    svc_ipc_send(dst,msg,s_len(msg));
}
static void append_int(char*buf,int*pos,int v){
    char tmp[16]; int n=0;
    if(v<0){ buf[(*pos)++]='-'; v=-v; }
    if(v==0) tmp[n++]='0';
    while(v){ tmp[n++]=(char)('0'+v%10); v/=10; }
    while(n) buf[(*pos)++]=tmp[--n];
    buf[*pos]=0;
}
static void append_str(char*buf,int*pos,const char*s){
    while(*s) buf[(*pos)++]=*s++;
    buf[*pos]=0;
}
static int parse_int(const char**pp){
    const char*p=*pp;
    while(*p==' ') p++;
    int sign=1;
    if(*p=='-'){ sign=-1; p++; }
    int v=0;
    while(*p>='0'&&*p<='9'){ v=v*10+(*p-'0'); p++; }
    *pp=p;
    return sign*v;
}

/* Stream generated text, holding back a possible partial stop sequence. */
static void flush_chunks(int dst,int req_id,int final){
    int safe=ST.gen_len;
    if(!final){
        /* hold back suffix that could grow into "\nUser:" or "\n\n" */
        const char*stop="\nUser:";
        for(int back=1;back<=6&&back<=ST.gen_len;back++){
            int ok=1;
            for(int i=0;i<back;i++)
                if(ST.gen_buf[ST.gen_len-back+i]!=stop[i]) ok=0;
            if(ok){ safe=ST.gen_len-back; break; }
        }
        if(safe>0&&ST.gen_buf[safe-1]=='\n') safe--;
    }
    while(ST.gen_streamed<safe){
        int chunk=safe-ST.gen_streamed;
        if(chunk>100) chunk=100;
        char msg[128]; int pos=0;
        append_str(msg,&pos,"TOK ");
        append_int(msg,&pos,req_id);
        msg[pos++]=' '; msg[pos]=0;
        for(int i=0;i<chunk;i++) msg[pos++]=ST.gen_buf[ST.gen_streamed+i];
        msg[pos]=0;
        send_msg(dst,msg);
        ST.gen_streamed+=chunk;
    }
}
static int stop_sequence_hit(void){
    if(ST.gen_len>=7){
        const char*tail=ST.gen_buf+ST.gen_len-7;
        if(tail[0]=='\n'&&tail[1]=='U'&&tail[2]=='s'&&tail[3]=='e'&&
           tail[4]=='r'&&tail[5]==':'){
            ST.gen_len-=7;
            ST.gen_buf[ST.gen_len]=0;
            return 1;
        }
    }
    if(ST.gen_len>=16&&ST.gen_buf[ST.gen_len-1]=='\n'&&ST.gen_buf[ST.gen_len-2]=='\n'){
        ST.gen_len-=2;
        ST.gen_buf[ST.gen_len]=0;
        return 1;
    }
    return 0;
}

/* Poll for CANCEL / queue other messages. Returns 1 if cancelled. */
static int poll_cancel(int req_id){
    char msg[768];
    int n=svc_ipc_recv(msg,sizeof msg-1,0);
    if(n<=0) return 0;
    msg[n]=0;
    int sender=svc_ipc_sender();
    if(s_starts(msg,"CANCEL ")){
        const char*p=msg+7;
        if(parse_int(&p)==req_id) return 1;
        return 0;
    }
    if(ST.pending_count<4){
        struct pending*pe=&ST.pending_q[ST.pending_head];
        pe->sender=sender;
        s_copy(pe->msg,msg,sizeof pe->msg);
        ST.pending_head=(ST.pending_head+1)%4;
        ST.pending_count++;
    }
    return 0;
}

static void handle_ask(int sender,const char*msg){
    const char*p=msg+4;                 /* "ASK " */
    int req_id=parse_int(&p);
    int max_tokens=parse_int(&p);
    int temp_x100=parse_int(&p);
    int flags=parse_int(&p);
    while(*p==' ') p++;
    if(max_tokens<1) max_tokens=1;
    if(max_tokens>256) max_tokens=256;
    float temp=temp_x100/100.0f;
    ST.stat_requests++;
    int start_tick=svc_ticks();

    /* effective prompt: optional stored context + this prompt */
    char prompt[1024];
    int plen=0;
    if((flags&1)&&ST.context_len>0){
        for(int i=0;i<ST.context_len&&plen<700;i++)
            prompt[plen++]=ST.context_text[i];
    }
    for(int i=0;p[i]&&plen<1000;i++) prompt[plen++]=p[i];
    prompt[plen]=0;
    if(plen==0){ prompt[0]=' '; plen=1; prompt[1]=0; }
    /* tokenize, keeping the tail if prompt + generation overflows ctx */
    int tokens[256];
    int ntok=encode_text(prompt,plen,tokens,256);
    int max_prompt=M.ctx-max_tokens;
    if(max_prompt<8){
        max_prompt=M.ctx-8;
        if(max_tokens>M.ctx-8) max_tokens=M.ctx-8;
    }
    int tok_start=0;
    if(ntok>max_prompt) tok_start=ntok-max_prompt;
    int pos=0;
    for(int i=tok_start;i<ntok;i++)
        forward_token(tokens[i],pos++);
    ST.gen_len=0; ST.gen_streamed=0; ST.gen_buf[0]=0;
    int history[64];
    int history_len=0;
    int generated=0,cancelled=0;
    for(int step=0;step<max_tokens&&pos<M.ctx;step++){
        /* repetition penalty over recent generated tokens */
        for(int i=0;i<history_len;i++){
            int t=history[i];
            if(M.logits[t]>0) M.logits[t]/=1.15f;
            else M.logits[t]*=1.15f;
        }
        int token=sample_token(temp);
        decode_token_append(token,ST.gen_buf,&ST.gen_len,
                            (int)sizeof ST.gen_buf);
        if(history_len<64) history[history_len++]=token;
        else {
            for(int i=0;i<63;i++) history[i]=history[i+1];
            history[63]=token;
        }
        generated++;
        ST.stat_tokens++;
        if(stop_sequence_hit()) break;
        if(ST.gen_len-ST.gen_streamed>=16) flush_chunks(sender,req_id,0);
        if(poll_cancel(req_id)){ cancelled=1; break; }
        if(step+1<max_tokens&&pos<M.ctx) forward_token(token,pos++);
    }
    flush_chunks(sender,req_id,1);
    /* update stored context: tail of prompt + generation */
    {
        char combined[1536];
        int cl=0;
        for(int i=0;i<plen&&cl<1000;i++) combined[cl++]=prompt[i];
        for(int i=0;i<ST.gen_len&&cl<1500;i++) combined[cl++]=ST.gen_buf[i];
        int keep=cl<900?cl:900;
        ST.context_len=keep;
        for(int i=0;i<keep;i++) ST.context_text[i]=combined[cl-keep+i];
        ST.context_text[keep]=0;
    }
    char end[96]; int epos=0;
    append_str(end,&epos,"END ");
    append_int(end,&epos,req_id);
    end[epos++]=' ';
    append_int(end,&epos,generated);
    end[epos++]=' ';
    append_int(end,&epos,cancelled);
    end[epos++]=' ';
    append_int(end,&epos,svc_ticks()-start_tick);
    send_msg(sender,end);
}

static void handle_msg(int sender,char*msg){
    if(s_starts(msg,"ASK ")){
        handle_ask(sender,msg);
    } else if(s_starts(msg,"PING")){
        send_msg(sender,"PONG");
    } else if(s_starts(msg,"STATS")){
        char reply[128]; int pos=0;
        append_str(reply,&pos,"STAT ");
        append_int(reply,&pos,ST.stat_requests);
        reply[pos++]=' ';
        append_int(reply,&pos,ST.stat_tokens);
        reply[pos++]=' ';
        append_int(reply,&pos,ST.context_len);
        reply[pos++]=' ';
        append_int(reply,&pos,M.ctx);
        reply[pos++]=' ';
        append_str(reply,&pos,M.name);
        reply[pos++]=' ';
        append_int(reply,&pos,M.params);
        reply[pos++]=' ';
        append_int(reply,&pos,M.vocab);
        reply[pos++]=' ';
        append_str(reply,&pos,M.tokenizer?"bpe":"char");
        send_msg(sender,reply);
    } else if(s_starts(msg,"CTX")){
        char reply[512]; int pos=0;
        append_str(reply,&pos,"CTXT ");
        for(int i=0;i<ST.context_len&&pos<120;i++)  /* IPC send cap */
            reply[pos++]=ST.context_text[i]=='\n'?' ':ST.context_text[i];
        reply[pos]=0;
        send_msg(sender,reply);
    } else if(s_starts(msg,"CLEARCTX")){
        ST.context_len=0; ST.context_text[0]=0;
        send_msg(sender,"CTXT ");
    } else if(s_starts(msg,"TOKTEST ")){
        const char*text=msg+8;
        int tokens[256];
        int ntok=encode_text(text,s_len(text),tokens,256);
        char reply[512]; int pos=0;
        append_str(reply,&pos,"TOKR ");
        append_int(reply,&pos,ntok);
        reply[pos++]=' ';
        reply[pos]=0;
        for(int i=0;i<ntok;i++)
            decode_token_append(tokens[i],reply,&pos,124);
        send_msg(sender,reply);
    }
    /* CANCEL outside generation: nothing to cancel */
}

#ifndef AI_HOST_TEST
/* Kernel enters with esp 16-aligned and NO return address, but
 * compiled C assumes entry esp%16==12 (post-call). Entering C
 * directly shifts every frame by 4 and aligned SSE spills
 * (movaps in QuickJS JSValue passing) #GP. Naked trampoline:
 * the call itself restores the ABI alignment. */
static void cell_main(void);
__attribute__((used)) static void cell_exit_trampoline(void){
    exit(0);
    for(;;){}
}
__attribute__((naked,section(".text._start")))
void _start(void){
    __asm__ volatile("call cell_main\n\t"
                     "call cell_exit_trampoline\n\t"
                     "ud2\n\t");
}
__attribute__((used)) static void cell_main(void){
    struct ai_launch*cfg=(struct ai_launch*)USER_ARENA;
    if(cfg->magic!=AI_LAUNCH_MAGIC){
        print("[ai] bad launch config\n");
        exit(15);
    }
    s_copy(M.name,cfg->name,sizeof M.name);
    u8*model=(u8*)(USER_ARENA+AI_MODEL_OFFSET);
    u32 scratch_off=AI_MODEL_OFFSET+cfg->model_len;
    scratch_off=(scratch_off+15)&~15u;
    u8*scratch=(u8*)(USER_ARENA+scratch_off);
    u32 scratch_cap=cfg->arena_size>scratch_off?cfg->arena_size-scratch_off:0;
    int rc=model_load(model,cfg->model_len,scratch,scratch_cap);
    if(rc!=0){
        print("[ai] model '"); print(M.name);
        print("' validation failed (code "); print_int(rc);
        print(") - service not started\n");
        exit(10);
    }
    ST.rng_state=0x9E3779B9u^((u32)svc_ticks()*2654435761u)^(u32)svc_getpid();
    print("[ai] service ready: model '"); print(M.name);
    print("' "); print_int(M.params);
    print(" params int8, ctx "); print_int(M.ctx);
    print(", vocab "); print_int(M.vocab);
    print(M.tokenizer?" bpe":" char");
    print(", d "); print_int(M.d);
    print("x"); print_int(M.layers);
    print(" layers, cell "); print_int(svc_getpid());
    print("\n");
    for(;;){
        char msg[768];
        int sender;
        if(ST.pending_count>0){
            struct pending*pe=&ST.pending_q[ST.pending_tail];
            sender=pe->sender;
            s_copy(msg,pe->msg,sizeof msg);
            ST.pending_tail=(ST.pending_tail+1)%4;
            ST.pending_count--;
        } else {
            int n=svc_ipc_recv(msg,sizeof msg-1,1000);
            if(n<=0) continue;
            msg[n]=0;
            sender=svc_ipc_sender();
        }
        handle_msg(sender,msg);
    }
}
#else
int main(int argc,char**argv){
    if(argc<3){
        printf("usage: %s model.noem \"prompt\" [max_tokens] [temp_x100]\n",argv[0]);
        return 2;
    }
    FILE*f=fopen(argv[1],"rb");
    if(!f){ perror("model"); return 2; }
    fseek(f,0,SEEK_END);
    long size=ftell(f);
    fseek(f,0,SEEK_SET);
    u8*model=malloc(size);
    if(fread(model,1,size,f)!=(size_t)size) return 2;
    fclose(f);
    s_copy(M.name,"host",sizeof M.name);
    u8*scratch=malloc(4*1024*1024);
    int rc=model_load(model,(u32)size,scratch,4*1024*1024);
    if(rc!=0){ printf("model validation failed code %d\n",rc); return 1; }
    printf("model ok: %d params, vocab %d, d %d, layers %d, ctx %d\n",
           M.params,M.vocab,M.d,M.layers,M.ctx);
    /* tokenizer roundtrip */
    const char*probe="Hello, Noema! Cells + IPC = 42.";
    int probe_tokens[256];
    int probe_n=encode_text(probe,s_len(probe),probe_tokens,256);
    char probe_out[256]; int probe_pos=0; probe_out[0]=0;
    for(int i=0;i<probe_n;i++)
        decode_token_append(probe_tokens[i],probe_out,&probe_pos,
                            (int)sizeof probe_out);
    printf("tokenizer (%s, %d tokens): %s\n",
           M.tokenizer?"bpe":"char",probe_n,probe_out);
    int max_tokens=argc>3?atoi(argv[3]):120;
    float temp=argc>4?atoi(argv[4])/100.0f:0.7f;
    ST.rng_state=0x9E3779B9u^(u32)time(NULL);
    const char*prompt=argv[2];
    int prompt_tokens[256];
    int plen=encode_text(prompt,s_len(prompt),prompt_tokens,256);
    int pos=0;
    clock_t t0=clock();
    for(int i=0;i<plen&&pos<M.ctx;i++) forward_token(prompt_tokens[i],pos++);
    printf("%s",prompt);
    int generated=0;
    ST.gen_len=0; ST.gen_buf[0]=0;
    for(int step=0;step<max_tokens&&pos<M.ctx;step++){
        int token=sample_token(temp);
        {
            char decoded[64]; int dpos=0; decoded[0]=0;
            decode_token_append(token,decoded,&dpos,(int)sizeof decoded);
            fputs(decoded,stdout);
            decode_token_append(token,ST.gen_buf,&ST.gen_len,
                                (int)sizeof ST.gen_buf);
        }
        generated++;
        if(stop_sequence_hit()) break;
        if(step+1<max_tokens&&pos<M.ctx) forward_token(token,pos++);
    }
    double secs=(double)(clock()-t0)/CLOCKS_PER_SEC;
    printf("\n[%d tokens in %.2fs = %.0f tok/s host]\n",
           generated,secs,secs>0?generated/secs:0);
    return 0;
}
#endif
