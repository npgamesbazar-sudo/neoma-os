/* Shared freestanding runtime for pack service cells (llm_service,
 * embed_service). Ported from the verified host prototypes
 * (noema-openmind-prep runtime/llm_host.c + embed_host.c): same pack
 * format, same CRC32 validation (matvec sums in SSE lanes).
 *
 * Ring-3 rules: code pages are read-only, so ALL mutable state lives
 * in the arena state struct or the demand region (bump allocator).
 * Weights are read-only shared pages at USER_SHARED_VA; this code
 * never writes through pack pointers. No libc, no libm: math below.
 * SSE2 via GCC vector types (no intrinsics headers under -nostdinc). */
#ifndef PACKRT_H
#define PACKRT_H
#include "syscall.h"
#include "libnoema.h"

typedef unsigned long long u64;
typedef signed char i8;
typedef long long i64;
typedef unsigned int size_t;

/* ---- memory/string (compiler may emit calls to these names) ---- */
void *memcpy(void*d,const void*s,size_t n){
    u8*dd=d; const u8*ss=s;
    for(size_t i=0;i<n;i++) dd[i]=ss[i];
    return d;
}
void *memset(void*d,int v,size_t n){
    u8*dd=d; for(size_t i=0;i<n;i++) dd[i]=(u8)v; return d;
}
void *memmove(void*d,const void*s,size_t n){
    u8*dd=d; const u8*ss=s;
    if(dd<ss){ for(size_t i=0;i<n;i++) dd[i]=ss[i]; }
    else { for(size_t i=n;i>0;i--) dd[i-1]=ss[i-1]; }
    return d;
}
int memcmp(const void*a,const void*b,size_t n){
    const u8*x=a,*y=b;
    for(size_t i=0;i<n;i++) if(x[i]!=y[i]) return x[i]-y[i];
    return 0;
}
size_t strlen(const char*s){ size_t n=0; while(s[n]) n++; return n; }
int strcmp(const char*a,const char*b){
    while(*a&&*a==*b){ a++; b++; } return (u8)*a-(u8)*b;
}
int strncmp(const char*a,const char*b,size_t n){
    for(size_t i=0;i<n;i++){
        if(a[i]!=b[i]||!a[i]) return (u8)a[i]-(u8)b[i];
    }
    return 0;
}
static int s_starts(const char*s,const char*p){
    int i=0; while(p[i]){ if(s[i]!=p[i]) return 0; i++; } return 1;
}
static void s_copy(char*dst,const char*src,int max){
    int i=0; while(src[i]&&i<max-1){ dst[i]=src[i]; i++; } dst[i]=0;
}
static int parse_int(const char**pp){
    const char*p=*pp; int sign=1,v=0;
    while(*p==' ') p++;
    if(*p=='-'){ sign=-1; p++; }
    while(*p>='0'&&*p<='9'){ v=v*10+(*p-'0'); p++; }
    *pp=p; return sign*v;
}
static void append_str(char*buf,int*pos,const char*s){
    while(*s) buf[(*pos)++]=*s++;
    buf[*pos]=0;
}
static void append_int(char*buf,int*pos,int v){
    char tmp[16]; int n=0;
    if(v<0){ buf[(*pos)++]='-'; v=-v; }
    if(v==0) tmp[n++]='0';
    while(v){ tmp[n++]=(char)('0'+v%10); v/=10; }
    while(n) buf[(*pos)++]=tmp[--n];
    buf[*pos]=0;
}

/* ---- IPC helpers ---- */
static int svc_send(int dst,const char*buf,int len){
    return sys3(SYS_IPC_SEND,dst,(int)buf,len);
}
static int svc_recv(char*buf,int len,int timeout){
    return sys3(SYS_IPC_RECV,(int)buf,len,timeout);
}
static int svc_sender(void){ return sys0(SYS_IPC_SENDER); }

/* ---- math (no libm in ring 3) ---- */
static __attribute__((unused)) float f_sqrt(float x){
    float r; __asm__("sqrtss %1,%0":"=x"(r):"x"(x)); return r;
}
static __attribute__((unused)) float f_fabs(float x){ return x<0?-x:x; }
static __attribute__((unused)) float f_exp(float x){
    if(x<-30.0f) return 0.0f;
    if(x>30.0f) x=30.0f;
    float kf=x*1.4426950408889634f;
    int k=(int)(kf+(kf>=0?0.5f:-0.5f));
    float r=x-(float)k*0.6931471805599453f;
    float p=1.0f+r*(1.0f+r*(0.5f+r*(0.16666667f+r*(0.041666668f+
            r*(0.008333334f+r*(0.0013888889f+r*0.0001984127f))))));
    union { u32 u; float f; } v;
    v.u=(u32)(k+127)<<23;
    return p*v.f;
}
static __attribute__((unused)) float f_log(float x){          /* x>0 */
    union { u32 u; float f; } v; v.f=x;
    int e=(int)((v.u>>23)&0xFF)-127;
    v.u=(v.u&0x7FFFFFu)|0x3F800000u;  /* mantissa in [1,2) */
    float m=v.f;
    float t=(m-1.0f)/(m+1.0f), t2=t*t;
    float s=t*(1.0f+t2*(0.33333333f+t2*(0.2f+t2*(0.14285714f+
            t2*0.11111111f))));
    return (float)e*0.6931471805599453f+2.0f*s;
}
static __attribute__((unused)) float f_sin(float x){
    /* range-reduce to [-pi,pi], Taylor to x^9 (err < 1e-6 there) */
    float kf=x*0.15915494309189535f;   /* x/(2pi) */
    int k=(int)(kf+(kf>=0?0.5f:-0.5f));
    float r=x-(float)k*6.283185307179586f;
    float r2=r*r;
    return r*(1.0f+r2*(-0.16666667f+r2*(0.008333334f+
           r2*(-0.0001984127f+r2*0.0000027557f))));
}
static __attribute__((unused)) float f_cos(float x){ return f_sin(x+1.5707963267948966f); }
static __attribute__((unused)) float f_erf(float x){
    /* Abramowitz-Stegun 7.1.26, |err| <= 1.5e-7 */
    float sign=x<0?-1.0f:1.0f;
    float ax=f_fabs(x);
    float t=1.0f/(1.0f+0.3275911f*ax);
    float y=1.0f-((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t
            -0.284496736f)*t+0.254829592f;
    y*=t;
    return sign*(1.0f-y*f_exp(-ax*ax));
}

/* ---- little-endian readers ---- */
static u32 rd32(const u8*p){ u32 v; memcpy(&v,p,4); return v; }
static u64 rd64(const u8*p){ u64 v; memcpy(&v,p,8); return v; }
static float rdf32(const u8*p){ float v; memcpy(&v,p,4); return v; }
static float f16_to_f32(u16 h){
    u32 sign=(u32)(h&0x8000)<<16;
    int exp=(h>>10)&0x1F;
    if(exp!=0&&exp!=31){
        u32 bits=sign|((u32)(exp+112)<<23)|((u32)(h&0x3FF)<<13);
        float f; memcpy(&f,&bits,4); return f;
    }
    u32 frac=h&0x3FF,bits;
    if(exp==0){
        if(frac==0) bits=sign;
        else{
            exp=1;
            while(!(frac&0x400)){ frac<<=1; exp--; }
            frac&=0x3FF;
            bits=sign|((u32)(exp+112)<<23)|(frac<<13);
        }
    }else bits=sign|0x7F800000u|(frac<<13);
    float f; memcpy(&f,&bits,4); return f;
}

/* ---- CRC32 (table lives in caller state) ---- */
static void crc_init(u32*table){
    for(u32 i=0;i<256;i++){
        u32 c=i;
        for(int k=0;k<8;k++) c=(c&1)?0xEDB88320u^(c>>1):c>>1;
        table[i]=c;
    }
}
static u32 crc32_of(const u32*table,const u8*p,size_t n){
    u32 c=0xFFFFFFFFu;
    for(size_t i=0;i<n;i++) c=table[(c^p[i])&0xFF]^(c>>8);
    return c^0xFFFFFFFFu;
}

/* f32 -> f16 (round-to-nearest-even; KV cache storage, v1.6).
 * NaN/Inf saturate to Inf; subnormal results flush via the
 * exponent path below (KV magnitudes are far from subnormal). */
static __attribute__((unused)) u16 f32_to_f16(float f){
    u32 x; memcpy(&x,&f,4);
    u32 sign=(x>>16)&0x8000u;
    int exp=(int)((x>>23)&0xFF)-112;
    u32 frac=x&0x7FFFFFu;
    if(exp>=31) return (u16)(sign|0x7C00u);       /* Inf/overflow */
    if(exp<=0){
        if(exp<-10) return (u16)sign;             /* underflow -> 0 */
        frac|=0x800000u;
        u32 shift=(u32)(14-exp);
        u32 half=1u<<(shift-1);
        u32 mask=(1u<<shift)-1;
        if((frac&mask)>half||((frac&mask)==half&&(frac>>shift)&1))
            frac+=1u<<shift;
        return (u16)(sign|(frac>>shift));
    }
    if(frac&0x1000u||((frac&0x1FFFu)==0x1000u&&(frac&0x2000u))){
        frac+=0x2000u;
        if(frac&0x800000u){ frac=0; exp++; if(exp>=31)
            return (u16)(sign|0x7C00u); }
    }
    return (u16)(sign|((u32)exp<<10)|(frac>>13));
}

/* ---- pack format v1/v2 (tools/convert_pack.py, gguf_to_pack.py) ----
 * v2 (v1.6 Many Minds): u32 flags at offset 92 (reserved=0 in v1):
 * 1=attention q/k/v biases (qwen2, arch 3), 2=per-head QK RMSNorm
 * (qwen3, arch 4), 4=CLS pooling (bge, arch 2; absent=mean).
 * Arch: 1=llama, 2=bert, 3=qwen2, 4=qwen3. v1 packs parse
 * identically (flags=0). */
typedef struct {
    char name[32];
    u32 dims[4];
    int ndims,dtype;              /* 0=Q8_0 1=F32 2=Q4_0 */
    const u8*data;
    u64 len;
} Tensor;
typedef struct {
    const u8*base;
    u32 size;
    int version,flags;
    int arch,n_layers,hidden,ffn,n_heads,kv_heads,head_dim,vocab,max_ctx;
    float rope_theta,norm_eps;
    int tied,bos_id,eos_id,im_start_id,im_end_id;
    Tensor*tensors;
    int n_tensors;
    const u8*tok;
    u32 tok_len;
    u32 n_merges;
    const u32*byte_token_id;
    const u32*tok_offsets;
    const u8*special_bitmap;
    const u8*tok_blob;
    const u8*merges;
} Pack;
static const Tensor*find_tensor(const Pack*p,const char*name){
    for(int i=0;i<p->n_tensors;i++)
        if(strcmp(p->tensors[i].name,name)==0) return &p->tensors[i];
    return NULL;
}
/* Exact token-bytes lookup (special tokens like <think>); -1 absent.
 * Only valid after pack_parse filled the tokenizer pointers. */
static __attribute__((unused)) int pack_find_token(const Pack*p,
                                                   const char*text){
    u32 want=(u32)strlen(text);
    for(int id=0;id<p->vocab;id++){
        u32 a=p->tok_offsets[id],b=p->tok_offsets[id+1];
        if(b-a==want&&memcmp(p->tok_blob+a,text,want)==0) return id;
    }
    return -1;
}
/* ---- pack validation (fuzz-hardened, v1.6; ported from prep
 * runtime/llm_host.c + embed_host.c pack_load_mem, see
 * noema-manyminds-prep/fuzz/README.md: pre-fix loaders crashed
 * every few hundred mutated execs on u64 offset+length
 * wraparound, unchecked tokenizer offsets/id spaces, and tensor
 * dims/length never checked vs config). Packs may come from
 * `ai pull`: SHA-256 proves provenance, self-consistent CRC32s
 * prove nothing about sanity, so every header/dir/tokenizer
 * field is range-checked as u32 with overflow-safe arithmetic
 * before any pointer is formed from it, sections/tensors must
 * not overlap header/dir/tokenizer/manifest, and exact tensor
 * shapes are enforced in model_init/bert_init via expect1/2
 * before matvec/dequant reads them. Cell caps are tighter than
 * the host limits where fixed state arrays demand it (tensors
 * <=320 via tensor_cap, hidden <=8192, vocab <=262144,
 * head_dim <=256); catalogue max is hidden 1024, vocab 151936,
 * 311 tensors. Arena/bump failures reject, never exit. */
#define PACK_MAX_LAYERS    128
#define PACK_MAX_LAYERS_BERT 64
#define PACK_MAX_HIDDEN    8192
#define PACK_MAX_FFN       65536
#define PACK_MAX_HEADS     256
#define PACK_MAX_HEAD_DIM  256
#define PACK_MAX_VOCAB     262144
#define PACK_MAX_CTX       131072
#define PACK_MAX_CTX_BERT  8192
#define PACK_MAX_MERGES    1048576
#define PACK_MAX_TOKEN_LEN 1024
static int range_ok(u64 off,u64 len,u64 size){
    return off<=size&&len<=size-off;   /* no off+len wraparound */
}
static int ranges_overlap(u64 a_off,u64 a_len,u64 b_off,u64 b_len){
    if(!a_len||!b_len) return 0;
    return a_off<b_off+b_len&&b_off<a_off+a_len;
}
/* Exact byte length a tensor must have for its dims/dtype. */
static int tensor_len_ok(const Tensor*t){
    if(t->ndims<1||t->ndims>2) return 0;
    for(int d=0;d<t->ndims;d++)
        if(t->dims[d]<1||t->dims[d]>PACK_MAX_VOCAB) return 0;
    u64 expect;
    if(t->dtype==1){                    /* F32 */
        u64 elems=t->dims[0];
        if(t->ndims==2) elems*=t->dims[1];
        expect=elems*4;
    }else if(t->dtype==0||t->dtype==2){ /* Q8_0 / Q4_0 */
        if(t->ndims!=2||t->dims[1]%32!=0) return 0;
        expect=(u64)t->dims[0]*(t->dims[1]/32)*(t->dtype==0?34:18);
    }else return 0;
    return t->len==expect;
}
/* Shape/dtype gates for model_init/bert_init: weights quantized,
 * norms/biases F32, dims exactly as config requires. */
static __attribute__((unused)) int expect2(const Tensor*t,int rows,
                                           int cols,int quant){
    int dtype_ok=quant?(t->dtype==0||t->dtype==2):t->dtype==1;
    return dtype_ok&&t->ndims==2&&(int)t->dims[0]==rows&&
           (int)t->dims[1]==cols;
}
static __attribute__((unused)) int expect1(const Tensor*t,int n){
    return t->dtype==1&&t->ndims==1&&(int)t->dims[0]==n;
}
/* Parse + verify every tensor CRC32. Returns 0 ok, negative code;
 * err_name (32B) receives the offending tensor on failure.
 * arch_mask: bit (1<<arch) per accepted arch (llm: llama|qwen2|
 * qwen3, embed: bert). Unknown/misplaced v2 flag bits and any
 * nonzero flags field in a v1 pack are refused: a pack needing
 * semantics this runtime lacks must not load silently. */
static int pack_parse(Pack*p,const u8*base,u32 size,int arch_mask,
                      Tensor*tensor_buf,int tensor_cap,u32*crc_table,
                      char*err_name){
    memset(p,0,sizeof *p);
    p->base=base; p->size=size;
    if(size<128||memcmp(base,"NOEMPACK",8)!=0) return -1;
    p->version=(int)rd32(base+8);
    if((p->version!=1&&p->version!=2)||rd32(base+12)!=128) return -2;
    /* config read as u32, range-checked before narrowing to int,
     * so 0x80000000-style values cannot become negative dims */
    u32 arch=rd32(base+16),layers=rd32(base+20),hidden=rd32(base+24),
        ffn=rd32(base+28),heads=rd32(base+32),kv_heads=rd32(base+36),
        head_dim=rd32(base+40),vocab=rd32(base+44),max_ctx=rd32(base+48);
    p->rope_theta=rdf32(base+52); p->norm_eps=rdf32(base+56);
    u32 tied=rd32(base+60),bos=rd32(base+64),eos=rd32(base+68),
        im_start=rd32(base+72),im_end=rd32(base+76);
    u64 dir_off=rd64(base+80);
    u32 n_tensors=rd32(base+88),flags=rd32(base+92);
    u64 tok_off=rd64(base+96),tok_len=rd64(base+104);
    u64 man_off=rd64(base+112),man_len=rd64(base+120);
    if(arch<1||arch>4||!(arch_mask&(1u<<arch))) return -3;
    int bert=arch==2;
    /* NaN fails every ordered comparison below, so !(x>0) also
     * rejects NaN/Inf rope/eps (fuzz class 4) */
    if(layers<1||layers>(bert?PACK_MAX_LAYERS_BERT:PACK_MAX_LAYERS)||
       hidden<32||hidden>PACK_MAX_HIDDEN||hidden%32!=0||
       ffn<32||ffn>PACK_MAX_FFN||ffn%32!=0||
       heads<1||heads>PACK_MAX_HEADS||
       head_dim<2||head_dim>PACK_MAX_HEAD_DIM||
       vocab<1||vocab>PACK_MAX_VOCAB||
       max_ctx<1||max_ctx>(bert?PACK_MAX_CTX_BERT:PACK_MAX_CTX)||
       n_tensors<1||n_tensors>(u32)tensor_cap||
       bos>=vocab||eos>=vocab||
       !(p->norm_eps>0)||p->norm_eps>=1) return -6;
    if(bert){
        if(kv_heads!=heads||(u64)heads*head_dim!=hidden) return -6;
    }else{
        if(kv_heads<1||kv_heads>heads||heads%kv_heads!=0||
           head_dim%2!=0||(u64)heads*head_dim>32768||
           ((u64)heads*head_dim)%32!=0||
           (u64)kv_heads*head_dim>32768||tied>1||
           im_start>=vocab||im_end>=vocab||
           !(p->rope_theta>0)||p->rope_theta>1e9f) return -6;
    }
    /* flag/arch consistency: biases only qwen2, QK-norm only
     * qwen3, CLS pooling only bert; v1 flags field must be 0 */
    u32 flags_allowed=arch==3?1u:arch==4?2u:arch==2?4u:0u;
    if((p->version==1&&flags!=0)||(flags&~flags_allowed)) return -3;
    p->arch=(int)arch; p->n_layers=(int)layers;
    p->hidden=(int)hidden; p->ffn=(int)ffn;
    p->n_heads=(int)heads; p->kv_heads=(int)kv_heads;
    p->head_dim=(int)head_dim; p->vocab=(int)vocab;
    p->max_ctx=(int)max_ctx; p->tied=(int)tied;
    p->bos_id=(int)bos; p->eos_id=(int)eos;
    p->im_start_id=(int)im_start; p->im_end_id=(int)im_end;
    p->n_tensors=(int)n_tensors;
    p->flags=p->version>=2?(int)flags:0;
    u64 dir_len=(u64)n_tensors*80;
    if(dir_off<128||tok_off<128||tok_off%4!=0||
       !range_ok(dir_off,dir_len,size)||
       !range_ok(tok_off,tok_len,size)||
       !range_ok(man_off,man_len,size)||
       (man_len&&man_off<128)||
       ranges_overlap(dir_off,dir_len,tok_off,tok_len)||
       ranges_overlap(dir_off,dir_len,man_off,man_len)||
       ranges_overlap(tok_off,tok_len,man_off,man_len)) return -5;
    p->tensors=tensor_buf;
    crc_init(crc_table);
    for(u32 i=0;i<n_tensors;i++){
        const u8*e=base+dir_off+(size_t)i*80;
        Tensor*t=&p->tensors[i];
        memcpy(t->name,e,32); t->name[31]=0;
        size_t name_len=strlen(t->name);
        int name_ok=name_len>0&&name_len<32;
        for(size_t k=0;k<name_len&&name_ok;k++)
            if(t->name[k]<0x21||t->name[k]>0x7E) name_ok=0;
        for(int d=0;d<4;d++) t->dims[d]=rd32(e+32+4*d);
        t->ndims=e[48]; t->dtype=e[49];
        u64 off=rd64(e+52),len=rd64(e+60);
        u32 crc=rd32(e+68);
        if(!name_ok||!range_ok(off,len,size)||off<128||
           (t->dtype==1&&off%4!=0)||
           ranges_overlap(off,len,dir_off,dir_len)||
           ranges_overlap(off,len,tok_off,tok_len)||
           ranges_overlap(off,len,man_off,man_len)){
            if(err_name&&name_ok) s_copy(err_name,t->name,32);
            return -7;
        }
        t->data=base+off; t->len=len;
        if(!tensor_len_ok(t)){
            if(err_name) s_copy(err_name,t->name,32);
            return -7;
        }
        for(u32 j=0;j<i;j++)
            if(strcmp(p->tensors[j].name,t->name)==0){
                if(err_name) s_copy(err_name,t->name,32);
                return -7;              /* duplicate tensor name */
            }
        if(crc32_of(crc_table,t->data,(size_t)len)!=crc){
            if(err_name) s_copy(err_name,t->name,32);
            return -8;                  /* corrupt pack: refuse */
        }
    }
    /* tokenizer section */
    p->tok=base+tok_off; p->tok_len=(u32)tok_len;
    u64 tok_min=16+256*4+(u64)(vocab+1)*4+(vocab+7)/8;
    if(tok_len<tok_min||rd32(p->tok)!=vocab) return -9;
    p->n_merges=rd32(p->tok+4);
    if(!bert&&p->n_merges>PACK_MAX_MERGES) return -9;
    p->byte_token_id=(const u32*)(p->tok+16);
    p->tok_offsets=(const u32*)(p->tok+16+256*4);
    p->special_bitmap=p->tok+16+256*4+(size_t)(vocab+1)*4;
    p->tok_blob=p->special_bitmap+(vocab+7)/8;
    if(p->tok_offsets[0]!=0) return -9;
    for(u32 i=0;i<vocab;i++){
        u32 a=p->tok_offsets[i],c=p->tok_offsets[i+1];
        if(c<a||c-a>PACK_MAX_TOKEN_LEN) return -9;
    }
    if(!range_ok((u64)(p->tok_blob-p->tok),p->tok_offsets[vocab],
                 tok_len)) return -9;
    if(bert){
        /* WordPiece encode pushes [CLS]/[SEP]/[UNK] ids; a pack
         * without them would push -1 as an id (fuzz class 5) */
        int have_cls=0,have_sep=0,have_unk=0;
        for(u32 i=0;i<vocab;i++){
            u32 a=p->tok_offsets[i],c=p->tok_offsets[i+1];
            if(c-a!=5) continue;
            const u8*s=p->tok_blob+a;
            if(memcmp(s,"[CLS]",5)==0) have_cls=1;
            else if(memcmp(s,"[SEP]",5)==0) have_sep=1;
            else if(memcmp(s,"[UNK]",5)==0) have_unk=1;
        }
        if(!have_cls||!have_sep||!have_unk) return -9;
        p->merges=p->tok_blob+p->tok_offsets[vocab];
        return 0;
    }
    for(int i=0;i<256;i++)
        if(p->byte_token_id[i]!=0xFFFFFFFFu&&
           p->byte_token_id[i]>=vocab) return -9;
    /* bpe_chunk expands missing bytes to U+FFFD; its bytes must
     * exist or the expansion emits 0xFFFFFFFF ids */
    if(p->byte_token_id[0xEF]==0xFFFFFFFFu||
       p->byte_token_id[0xBF]==0xFFFFFFFFu||
       p->byte_token_id[0xBD]==0xFFFFFFFFu) return -9;
    p->merges=p->tok_blob+p->tok_offsets[vocab];
    if(!range_ok((u64)(p->merges-p->tok),(u64)p->n_merges*12,
                 tok_len)) return -9;
    for(u32 r=0;r<p->n_merges;r++){
        const u8*mm=p->merges+(size_t)r*12;
        if(rd32(mm)>=vocab||rd32(mm+4)>=vocab||rd32(mm+8)>=vocab)
            return -9;
    }
    return 0;
}

/* ---- matvec: Q8_0/Q4_0 dequant on the fly, SSE2 vector path ----
 * Summation order identical to the host prototype: per 32-weight
 * block, four partial sums s_j accumulate elements i=j (mod 4) in
 * ascending i; block total scale*((s0+s1)+(s2+s3)); blocks ascending. */
typedef float v4sf __attribute__((vector_size(16),aligned(16)));
typedef int v4si __attribute__((vector_size(16),aligned(16)));
static void matvec_q8(float*out,const Tensor*w,const float*x,
                      int rows,int cols){
    int blocks=cols/32;
    const u8*rowp=w->data;
    for(int r=0;r<rows;r++){
        v4sf total={0,0,0,0};
        const u8*bp=rowp;
        for(int b=0;b<blocks;b++,bp+=34){
            u16 hb; memcpy(&hb,bp,2);
            float scale=f16_to_f32(hb);
            const float*xb=x+b*32;
            const i8*q=(const i8*)(bp+2);
            v4sf acc={0,0,0,0};
            for(int off=0;off<32;off+=8){
                v4si qi0={q[off],q[off+1],q[off+2],q[off+3]};
                v4si qi1={q[off+4],q[off+5],q[off+6],q[off+7]};
                v4sf xv0,xv1;
                memcpy(&xv0,xb+off,16);
                memcpy(&xv1,xb+off+4,16);
                acc+=__builtin_convertvector(qi0,v4sf)*xv0
                    +__builtin_convertvector(qi1,v4sf)*xv1;
            }
            v4sf sv={scale,scale,scale,scale};
            total+=sv*acc;
        }
        float s4[4]; memcpy(s4,&total,16);
        out[r]=(s4[0]+s4[1])+(s4[2]+s4[3]);
        rowp+=(size_t)blocks*34;
    }
}
static void matvec_q4(float*out,const Tensor*w,const float*x,
                      int rows,int cols){
    int blocks=cols/32;
    const u8*rowp=w->data;
    for(int r=0;r<rows;r++){
        v4sf total={0,0,0,0};
        const u8*bp=rowp;
        for(int b=0;b<blocks;b++,bp+=18){
            u16 hb; memcpy(&hb,bp,2);
            float scale=f16_to_f32(hb);
            const float*xb=x+b*32;
            const u8*qs=bp+2;
            v4sf acc={0,0,0,0};
            for(int off=0;off<16;off+=4){
                v4si lo={(qs[off]&0x0F)-8,(qs[off+1]&0x0F)-8,
                         (qs[off+2]&0x0F)-8,(qs[off+3]&0x0F)-8};
                v4si hi={(qs[off]>>4)-8,(qs[off+1]>>4)-8,
                         (qs[off+2]>>4)-8,(qs[off+3]>>4)-8};
                v4sf xv0,xv1;
                memcpy(&xv0,xb+off,16);
                memcpy(&xv1,xb+off+16,16);
                acc+=__builtin_convertvector(lo,v4sf)*xv0
                    +__builtin_convertvector(hi,v4sf)*xv1;
            }
            v4sf sv={scale,scale,scale,scale};
            total+=sv*acc;
        }
        float s4[4]; memcpy(s4,&total,16);
        out[r]=(s4[0]+s4[1])+(s4[2]+s4[3]);
        rowp+=(size_t)blocks*18;
    }
}
static void matvec(float*out,const Tensor*w,const float*x,int rows,int cols){
    if(w->dtype==2) matvec_q4(out,w,x,rows,cols);
    else matvec_q8(out,w,x,rows,cols);
}
/* out = dequantized embedding row (add=1 accumulates, BERT style) */
static void dequant_row(float*out,const Tensor*w,int row,int cols,int add){
    if(w->dtype==2){
        const u8*bp=w->data+(size_t)row*(cols/32)*18;
        for(int b=0;b<cols/32;b++,bp+=18){
            u16 hb; memcpy(&hb,bp,2);
            float scale=f16_to_f32(hb);
            const u8*qs=bp+2;
            for(int i=0;i<16;i++){
                float a=((qs[i]&0x0F)-8)*scale;
                float c=((qs[i]>>4)-8)*scale;
                if(add){ out[b*32+i]+=a; out[b*32+i+16]+=c; }
                else { out[b*32+i]=a; out[b*32+i+16]=c; }
            }
        }
        return;
    }
    if(w->dtype==1){                    /* F32 row */
        const float*src=(const float*)(w->data+(size_t)row*cols*4);
        for(int i=0;i<cols;i++){ if(add) out[i]+=src[i]; else out[i]=src[i]; }
        return;
    }
    const u8*bp=w->data+(size_t)row*(cols/32)*34;
    for(int b=0;b<cols/32;b++,bp+=34){
        u16 hb; memcpy(&hb,bp,2);
        float scale=f16_to_f32(hb);
        const i8*q=(const i8*)(bp+2);
        for(int i=0;i<32;i++){
            float v=q[i]*scale;
            if(add) out[b*32+i]+=v; else out[b*32+i]=v;
        }
    }
}
static int utf8_decode(const u8*s,size_t n,u32*cp){
    if(n==0){ *cp=0; return 0; }
    u8 c=s[0];
    if(c<0x80){ *cp=c; return 1; }
    int len=(c>=0xF0)?4:(c>=0xE0)?3:(c>=0xC0)?2:1;
    if(len==1||(size_t)len>n){ *cp=0xFFFD; return 1; }
    u32 v=c&(0x7F>>len);
    for(int i=1;i<len;i++){
        if((s[i]&0xC0)!=0x80){ *cp=0xFFFD; return 1; }
        v=(v<<6)|(s[i]&0x3F);
    }
    *cp=v;
    return len;
}
#endif
