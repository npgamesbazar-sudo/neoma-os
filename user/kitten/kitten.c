/* Kitten native driver: pack verify/dequant + chunked synth.
 * See kitten.h. Freestanding: shim headers only, caller memory. */
#include "kitten.h"
#include "albert.h"
#include "textenc.h"
#include "predictor.h"
#include "f0n.h"
#include "decoder.h"
#include "generator.h"
#include "g2p_port.h"
#include <string.h>
#include <math.h>

/* ---------- SHA-256 (own, FIPS 180-4) ---------- */
typedef unsigned int u32;
typedef unsigned char u8;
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

/* ---------- helpers ---------- */
static u32 rd32(const u8 *p){
    return p[0]|((u32)p[1]<<8)|((u32)p[2]<<16)|((u32)p[3]<<24);
}
static float fp16f(unsigned h){
    int sign=(h>>15)&1, exp=(h>>10)&31, frac=h&1023;
    float v;
    if(exp==0) v=frac*5.96046448e-8f;
    else if(exp==31) v=frac?0.0f:3.4028235e38f;
    else { union{u32 u;float f;}c;
           c.u=((u32)(exp-15+127)<<23)|((u32)frac<<13); v=c.f; }
    return sign?-v:v;
}
int kitten_cpu_vnni(void){
#if defined(__i386__) || defined(__x86_64__)
    unsigned a,b,c,d;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(0));
    if(a<7) return 0;
    __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d)
                     :"a"(7),"c"(0));
    /* AVX512VNNI = leaf7 ECX bit 11; also need AVX512F (EBX16) +
     * BW (EBX30) for the dpbusd path in gen_int8.c, which is
     * x86_64-only today, so the i686 cell always takes fp32. */
    return (c&(1u<<11)) && (b&(1u<<16)) && (b&(1u<<30)) ? 1 : 0;
#else
    return 0;
#endif
}

/* Module weight float counts (pack manifest, prep-measured). */
static const char *mod_names[6] = {
    "albert","textenc","predictor","f0n","decoder","generator"};
static const unsigned mod_floats[6] = {
    5800320u, 286720u, 567090u, 802434u, 3149944u, 3401232u};

#define SCRATCH_FLOATS (33000*KITTEN_MAX_T2+8192)
unsigned kitten_demand_needed(void){
    unsigned w=0;
    for(int i=0;i<6;i++) w+=mod_floats[i]*4u;
    return w + 130000u*4u                 /* g2p index */
         + (unsigned)SCRATCH_FLOATS*4u
         + 512*128*4u*2 + 512*256*4u     /* bert/text/enc */
         + 8192*4u*2                     /* f0/en */
         + KITTEN_MAX_T2*256*4u          /* dec */
         + (300*KITTEN_MAX_T2+64)*4u     /* pcm24 */
         + (200*KITTEN_MAX_T2+64)*2u     /* pcm16 */
         + KITTEN_MAX_IDS*4u + 512*4u + 4096u;
}

/* NKTP1 dequantize one module into dst (bounds-checked). */
static int dequant_module(const u8 *pack, unsigned len,
                          const char *want, float *dst,
                          unsigned dst_floats){
    if(len<12||memcmp(pack,"NKTP1",5)) return -1;
    u32 nmod=rd32(pack+8);
    if(nmod>16) return -1;
    unsigned off=12;
    for(u32 m=0;m<nmod;m++){
        if(off+1>len) return -1;
        unsigned nlen=pack[off++];
        if(nlen>=64||off+nlen+8>len) return -1;
        unsigned wlen=0; while(want[wlen]) wlen++;
        int match = nlen==wlen;
        for(unsigned i=0;match&&i<nlen;i++)
            if(pack[off+i]!=(u8)want[i]) match=0;
        off+=nlen;
        u32 total=rd32(pack+off), ntens=rd32(pack+off+4); off+=8;
        if(ntens>4096) return -1;
        if(match && total!=dst_floats) return -1;
        for(u32 t=0;t<ntens;t++){
            if(off+13>len) return -1;
            u32 toff=rd32(pack+off), cnt=rd32(pack+off+4);
            unsigned dtype=pack[off+8];
            union{u32 u;float f;} sc; sc.u=rd32(pack+off+9);
            off+=13;
            unsigned bytes = dtype==2?cnt : dtype==1?cnt*2u : 0;
            if(!bytes||off+bytes>len) return -1;
            if(match){
                if(toff>total||cnt>total-toff) return -1;
                if(dtype==2)
                    for(u32 i=0;i<cnt;i++)
                        dst[toff+i]=(signed char)pack[off+i]*sc.f;
                else
                    for(u32 i=0;i<cnt;i++)
                        dst[toff+i]=fp16f(pack[off+i*2]|
                                          (pack[off+i*2+1]<<8));
            }
            off+=bytes;
        }
        if(match) return 0;
    }
    return -1;
}

int kitten_init(struct kitten_state *st, const unsigned char *pack,
                unsigned pack_len, void *demand, unsigned demand_cap){
    memset(st,0,sizeof *st);
    if(kitten_demand_needed()>demand_cap) return KITTEN_ERR_MEM;
    /* header: "NKIT1\0\0\0" u32 nsec, then per section:
     * char name[16], u32 off, u32 len, u8 sha256[32] */
    if(pack_len<12||memcmp(pack,"NKIT1",5)) return KITTEN_ERR_PACK;
    u32 nsec=rd32(pack+8);
    if(nsec!=3||pack_len<12+nsec*56u) return KITTEN_ERR_PACK;
    st->pack=pack; st->pack_len=pack_len;
    for(u32 i=0;i<nsec;i++){
        const u8 *e=pack+12+i*56u;
        u32 off=rd32(e+16), slen=rd32(e+20);
        if(off>pack_len||slen>pack_len-off) return KITTEN_ERR_PACK;
        u8 digest[32];
        sha256(pack+off,slen,digest);
        if(memcmp(digest,e+24,32)) return KITTEN_ERR_PACK;
        if(!memcmp(e,"model",6)){ st->model=pack+off; st->model_len=slen; }
        else if(!memcmp(e,"voices",7)){ st->voices=pack+off; st->voices_len=slen; }
        else if(!memcmp(e,"g2p",4)){ st->g2p=pack+off; st->g2p_len=slen; }
        else return KITTEN_ERR_PACK;
    }
    if(!st->model||!st->voices||!st->g2p) return KITTEN_ERR_PACK;
    if(memcmp(st->model,"NKTP1",5)||memcmp(st->voices,"NKTV1",5)||
       memcmp(st->g2p,"NKTG1",5)) return KITTEN_ERR_PACK;
    /* carve demand region */
    u8 *p=(u8*)demand;
    for(int i=0;i<6;i++){
        st->w[i]=(float*)p; p+=mod_floats[i]*4u;
        if(dequant_module(st->model,st->model_len,mod_names[i],
                          st->w[i],mod_floats[i]))
            return KITTEN_ERR_PACK;
    }
    unsigned *gidx=(unsigned*)p; p+=130000u*4u;
    if(g2p_index(st->g2p,st->g2p_len,gidx,130000,&st->g2p_state)<=0)
        return KITTEN_ERR_PACK;
    st->scratch=(float*)p; p+=(unsigned)SCRATCH_FLOATS*4u;
    st->bert=(float*)p; p+=512*128*4u;
    st->text=(float*)p; p+=512*128*4u;
    st->enc=(float*)p; p+=512*256*4u;
    st->f0=(float*)p; p+=8192*4u;
    st->en=(float*)p; p+=8192*4u;
    st->dec=(float*)p; p+=KITTEN_MAX_T2*256*4u;
    st->pcm24=(float*)p; p+=(300*KITTEN_MAX_T2+64)*4u;
    st->pcm16=(short*)p; p+=(200*KITTEN_MAX_T2+64)*2u;
    st->ids=(int*)p; p+=KITTEN_MAX_IDS*4u;
    st->dur=(int*)p;
    st->vnni=kitten_cpu_vnni();
    return KITTEN_OK;
}

static const char *voice_alias[8] = {
    "bella","jasper","luna","bruno","rosie","hugo","kiki","leo"};
static const char *voice_names[8] = {
    "expr-voice-2-f","expr-voice-2-m","expr-voice-3-f","expr-voice-3-m",
    "expr-voice-4-f","expr-voice-4-m","expr-voice-5-f","expr-voice-5-m"};
static int name_eq(const char *a,const char *b){
    while(*a&&*b){
        char ca=*a, cb=*b;
        if(ca>='A'&&ca<='Z') ca+=32;
        if(cb>='A'&&cb<='Z') cb+=32;
        if(ca!=cb) return 0;
        a++; b++;
    }
    return *a==*b;
}
int kitten_voice_index(const char *name){
    if(!name||!*name) return 0; /* default Bella */
    for(int i=0;i<8;i++)
        if(name_eq(name,voice_alias[i])||name_eq(name,voice_names[i]))
            return i;
    return -1;
}
/* Locate voice style table in NKTV1 section. */
static const u8 *voice_table(struct kitten_state *st,int idx,
                             unsigned *rows,unsigned *cols){
    const u8 *vp=st->voices;
    if(st->voices_len<12||rd32(vp+8)!=8) return 0;
    unsigned off=12;
    for(int i=0;i<8;i++){
        if(off+1>st->voices_len) return 0;
        unsigned nlen=vp[off++];
        if(off+nlen+8>st->voices_len) return 0;
        off+=nlen;
        unsigned r=rd32(vp+off), c=rd32(vp+off+4); off+=8;
        if(r!=400||c!=256) return 0;
        if(off+r*c*2u>st->voices_len) return 0;
        if(i==idx){ *rows=r; *cols=c; return vp+off; }
        off+=r*c*2u;
    }
    return 0;
}

/* Emit one chunk's 24k float PCM: trim pause, peak-limit,
 * decimate to 16k, crossfade with held tail, stream via cb. */
static int emit_chunk(struct kitten_state *st,const float *pcm,int n,
                      kitten_pcm_cb cb,void *ctx,int last){
    /* trim leading/trailing near-silence, keep 30 ms context */
    int lo=0, hi=n;
    while(lo<n && fabsf(pcm[lo])<0.004f) lo++;
    while(hi>lo && fabsf(pcm[hi-1])<0.004f) hi--;
    lo-=720; if(lo<0) lo=0;
    hi+=720; if(hi>n) hi=n;
    if(hi<=lo){ lo=0; hi=n; }
    float peak=0;
    for(int i=lo;i<hi;i++) if(fabsf(pcm[i])>peak) peak=fabsf(pcm[i]);
    float gain = peak>0.92f ? 0.92f/peak : 1.0f; /* peak normalize */
    int out_n=(hi-lo)*2/3;
    if(out_n>200*KITTEN_MAX_T2) out_n=200*KITTEN_MAX_T2;
    for(int i=0;i<out_n;i++){
        float pos=lo + i*1.5f;
        int j=(int)pos; float fr=pos-j;
        float v=pcm[j]*(1-fr)+(j+1<hi?pcm[j+1]:pcm[j])*fr;
        v*=gain;
        /* 3 ms fade at chunk edges: no click at joins */
        if(i<48) v*=i/48.0f;
        if(out_n-i<48) v*=(out_n-i)/48.0f;
        st->pcm16[i]=(short)(v>1?32767:v<-1?-32767:v*32767.0f);
    }
    /* crossfade held tail (80 samples @16k = 5 ms) into head */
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
    if(!last && out_n>80){ /* hold tail for crossfade */
        for(int i=0;i<80;i++)
            st->tail[i]=st->pcm16[out_n-80+i]/32767.0f;
        st->tail_n=80;
        send_n=out_n-80;
    }
    if(send_n>0 && cb(ctx,st->pcm16,send_n)) return KITTEN_ERR_STOP;
    return KITTEN_OK;
}

/* Synthesize ids[start..end) (excl BOS/EOS) as one chunk; splits
 * recursively when predicted frames exceed the T2 target. */
static int synth_range(struct kitten_state *st,int voice_idx,float speed,
                       int start,int end,int last,unsigned seed,
                       kitten_pcm_cb cb,void *ctx){
    if(kitten_stop_poll()) return KITTEN_ERR_STOP;
    int ct=end-start+2;
    if(ct>512) return KITTEN_ERR_TEXT;
    int cids[512];
    cids[0]=0;
    for(int i=0;i<end-start;i++) cids[i+1]=st->ids[start+i];
    cids[ct-1]=0;
    unsigned rows,cols;
    const u8 *table=voice_table(st,voice_idx,&rows,&cols);
    if(!table) return KITTEN_ERR_PACK;
    int row=ct<399?ct:399;
    const u8 *sp=table+(unsigned)row*cols*2u;
    for(int i=0;i<256;i++)
        st->style[i]=fp16f(sp[i*2]|(sp[i*2+1]<<8));
    int rc;
    rc=albert_encode(st->w[0],cids,ct,st->scratch,st->bert);
    if(rc) return rc==-2?KITTEN_ERR_STOP:KITTEN_ERR_PACK;
    rc=text_encode(st->w[1],cids,ct,st->scratch,st->text);
    if(rc) return KITTEN_ERR_PACK;
    if(kitten_stop_poll()) return KITTEN_ERR_STOP;
    rc=predictor_durations(st->w[2],st->bert,st->style,ct,speed,
                           st->scratch,st->dur,0,st->enc);
    if(rc) return KITTEN_ERR_PACK;
    if(kitten_stop_poll()) return KITTEN_ERR_STOP;
    int frames=0;
    for(int i=0;i<ct;i++) frames+=st->dur[i];
    if(frames*2>KITTEN_TARGET_T2 && end-start>12){
        int mid=start+(end-start)/2;
        /* split at a word boundary (space id 16), never mid-word:
         * mid-word chunks garble both halves (measured WER) */
        for(int i=mid;i>start+6;i--)
            if(st->ids[i-1]==16){ mid=i; break; }
        rc=synth_range(st,voice_idx,speed,start,mid,0,seed,cb,ctx);
        if(rc) return rc;
        return synth_range(st,voice_idx,speed,mid,end,last,seed+1,cb,ctx);
    }
    if(frames<=0||frames*2>KITTEN_MAX_T2) return KITTEN_ERR_TEXT;
    rc=f0n_predict(st->w[3],st->enc,st->style,st->dur,ct,
                   st->scratch,st->f0,st->en);
    if(rc) return KITTEN_ERR_PACK;
    if(kitten_stop_poll()) return KITTEN_ERR_STOP;
    rc=decoder_front(st->w[4],st->text,st->dur,ct,st->f0,st->en,
                     st->style,st->scratch,st->dec);
    if(rc) return rc==-2?KITTEN_ERR_STOP:KITTEN_ERR_PACK;
    rc=generator_synth(st->w[5],st->dec,st->f0,st->style,frames*2,
                       seed,st->scratch,st->pcm24);
    if(rc) return rc==-2?KITTEN_ERR_STOP:KITTEN_ERR_PACK;
    return emit_chunk(st,st->pcm24,300*frames*2,cb,ctx,last);
}

int kitten_speak(struct kitten_state *st,const char *voice,float speed,
                 const char *text,kitten_pcm_cb cb,void *ctx){
    int vi=kitten_voice_index(voice);
    if(vi<0) return KITTEN_ERR_VOICE;
    if(speed<0.5f) speed=0.5f;
    if(speed>2.0f) speed=2.0f;
    int T=g2p_tokenize(st->g2p,st->g2p_len,text,st->ids,
                       KITTEN_MAX_IDS,&st->g2p_state);
    if(T<3) return KITTEN_ERR_TEXT;
    st->tail_n=0;
    int start=1, chunk=0;
    while(start<T-1){
        int end=start;
        while(end<T-1 && end-start<KITTEN_CHUNK_IDS){
            end++;
            int id=st->ids[end-1];
            if((id==4||id==3||id==5||id==6) && end-start>=16) break;
        }
        if(end<T-1){ /* forced split: backtrack to word boundary */
            for(int i=end;i>start+12;i--)
                if(st->ids[i-1]==16){ end=i; break; }
        }
        int rc=synth_range(st,vi,speed,start,end,end>=T-1,
                           1234u+chunk*7919u,cb,ctx);
        if(rc) return rc;
        start=end; chunk++;
    }
    return KITTEN_OK;
}
