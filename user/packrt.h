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

/* ---- pack format v1 (tools/convert_pack.py) ---- */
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
/* Parse + verify every tensor CRC32. Returns 0 ok, negative code;
 * err_name (32B) receives the offending tensor on CRC failure. */
static int pack_parse(Pack*p,const u8*base,u32 size,int want_arch,
                      Tensor*tensor_buf,int tensor_cap,u32*crc_table,
                      char*err_name){
    memset(p,0,sizeof *p);
    p->base=base; p->size=size;
    if(size<128||memcmp(base,"NOEMPACK",8)!=0) return -1;
    if(rd32(base+8)!=1||rd32(base+12)!=128) return -2;
    p->arch=(int)rd32(base+16);
    p->n_layers=(int)rd32(base+20); p->hidden=(int)rd32(base+24);
    p->ffn=(int)rd32(base+28); p->n_heads=(int)rd32(base+32);
    p->kv_heads=(int)rd32(base+36); p->head_dim=(int)rd32(base+40);
    p->vocab=(int)rd32(base+44); p->max_ctx=(int)rd32(base+48);
    p->rope_theta=rdf32(base+52); p->norm_eps=rdf32(base+56);
    p->tied=(int)rd32(base+60); p->bos_id=(int)rd32(base+64);
    p->eos_id=(int)rd32(base+68); p->im_start_id=(int)rd32(base+72);
    p->im_end_id=(int)rd32(base+76);
    u64 dir_off=rd64(base+80);
    p->n_tensors=(int)rd32(base+88);
    u64 tok_off=rd64(base+96),tok_len=rd64(base+104);
    if(p->arch!=want_arch) return -3;
    if(p->n_tensors<1||p->n_tensors>tensor_cap) return -4;
    if(dir_off+(u64)p->n_tensors*80>size||tok_off+tok_len>size) return -5;
    if(p->n_layers<1||p->n_layers>128||p->hidden<1||p->vocab<1) return -6;
    p->tensors=tensor_buf;
    crc_init(crc_table);
    for(int i=0;i<p->n_tensors;i++){
        const u8*e=base+dir_off+(size_t)i*80;
        Tensor*t=&p->tensors[i];
        memcpy(t->name,e,32); t->name[31]=0;
        for(int d=0;d<4;d++) t->dims[d]=rd32(e+32+4*d);
        t->ndims=e[48]; t->dtype=e[49];
        u64 off=rd64(e+52),len=rd64(e+60);
        u32 crc=rd32(e+68);
        if(t->dtype>2||off+len>size){
            if(err_name) s_copy(err_name,t->name,32);
            return -7;
        }
        t->data=base+off; t->len=len;
        if(crc32_of(crc_table,t->data,(size_t)len)!=crc){
            if(err_name) s_copy(err_name,t->name,32);
            return -8;              /* corrupt pack: refuse */
        }
    }
    p->tok=base+tok_off; p->tok_len=(u32)tok_len;
    if(tok_len<16+256*4+(u64)(p->vocab+1)*4) return -9;
    if((int)rd32(p->tok)!=p->vocab) return -9;
    p->n_merges=rd32(p->tok+4);
    p->byte_token_id=(const u32*)(p->tok+16);
    p->tok_offsets=(const u32*)(p->tok+16+256*4);
    p->special_bitmap=p->tok+16+256*4+(size_t)(p->vocab+1)*4;
    p->tok_blob=p->special_bitmap+(p->vocab+7)/8;
    u32 blob_len=p->tok_offsets[p->vocab];
    p->merges=p->tok_blob+blob_len;
    if((u64)(p->merges-p->tok)+(u64)p->n_merges*12>tok_len) return -9;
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
