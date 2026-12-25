/* Noema TLS 1.3 + TLS 1.2 client and cryptographic primitives,
 * implemented from scratch: SHA-256/384/512, HMAC/HKDF, ChaCha20-
 * Poly1305, AES-128/256-GCM, X25519, ECDHE P-256, RSA PKCS#1 v1.5 +
 * RSA-PSS verification, ECDSA P-256 verification, X.509 chain
 * validation against a small built-in root store plus explicit user
 * fingerprint pinning. TLS 1.3 suite: TLS_CHACHA20_POLY1305_SHA256,
 * group X25519. TLS 1.2 suites (forward-secret AEAD only, nothing
 * below 1.2, no CBC/RC4/3DES/RSA key exchange):
 * ECDHE-{RSA,ECDSA}-AES128-GCM-SHA256 and
 * ECDHE-{RSA,ECDSA}-AES256-GCM-SHA384, groups secp256r1 and
 * x25519 (listed first for the 1.3 key share, so 1.2 servers often
 * pick it for ECDHE), SKE signature
 * rsa_pkcs1_sha256 / ecdsa_secp256r1_sha256. Signature algorithms:
 * rsa_pss_rsae_sha256, ecdsa_secp256r1_sha256 (CertificateVerify);
 * RSA/ECDSA with SHA-256 for certificate chain signatures.
 *
 * Honest limits: one connection at a time (static state), no client
 * certificates (empty Certificate sent if requested in 1.2), no
 * session resumption/tickets, no renegotiation, no HelloRetryRequest,
 * root store is small (unknown roots require explicit user pinning,
 * never silent bypass). P-256 scalar multiplication is variable-time
 * (as is the existing ECDSA verify path); X25519 uses a ladder. */
#include "tls.h"
#ifndef TLS_HOST_TEST
#include "kernel.h"
typedef unsigned long long u64;
#else
#include <string.h>
#include <stdlib.h>
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
#endif

#define NOINLINE __attribute__((noinline))
static void mem_set(void*d,int v,int n){ u8*p=d; while(n--)*p++=(u8)v; }
static void mem_copy(void*d,const void*s,int n){
    u8*dp=d; const u8*sp=s; while(n--)*dp++=*sp++;
}
static int mem_cmp(const void*a,const void*b,int n){
    const u8*x=a,*y=b;
    for(int i=0;i<n;i++) if(x[i]!=y[i]) return x[i]-y[i];
    return 0;
}
static int str_len(const char*s){ int n=0; while(s[n])n++; return n; }
static u32 rd32be(const u8*p){
    return ((u32)p[0]<<24)|((u32)p[1]<<16)|((u32)p[2]<<8)|p[3];
}
static u32 rd32le(const u8*p){
    return (u32)p[0]|((u32)p[1]<<8)|((u32)p[2]<<16)|((u32)p[3]<<24);
}
static void wr32le(u8*p,u32 v){
    p[0]=v; p[1]=v>>8; p[2]=v>>16; p[3]=v>>24;
}
static u32 rotr(u32 x,int n){ return (x>>n)|(x<<(32-n)); }
static u32 rotl(u32 x,int n){ return (x<<n)|(x>>(32-n)); }

/* ---------------- SHA-256 ---------------- */
struct sha256 { u32 h[8]; u64 len; u8 buf[64]; int buflen; };
static const u32 sha_k[64]={
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static void sha256_block(struct sha256*s,const u8*p){
    u32 w[64];
    for(int i=0;i<16;i++) w[i]=rd32be(p+i*4);
    for(int i=16;i<64;i++){
        u32 s0=rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
        u32 s1=rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    u32 a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3];
    u32 e=s->h[4],f=s->h[5],g=s->h[6],h=s->h[7];
    for(int i=0;i<64;i++){
        u32 S1=rotr(e,6)^rotr(e,11)^rotr(e,25);
        u32 ch=(e&f)^(~e&g);
        u32 t1=h+S1+ch+sha_k[i]+w[i];
        u32 S0=rotr(a,2)^rotr(a,13)^rotr(a,22);
        u32 mj=(a&b)^(a&c)^(b&c);
        u32 t2=S0+mj;
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;
    s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;
}
static NOINLINE void sha256_init(struct sha256*s){
    static const u32 h0[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                            0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    for(int i=0;i<8;i++) s->h[i]=h0[i];
    s->len=0; s->buflen=0;
}
static NOINLINE void sha256_update(struct sha256*s,const u8*data,int len){
    s->len+=(u64)len;
    while(len>0){
        int take=64-s->buflen;
        if(take>len) take=len;
        mem_copy(s->buf+s->buflen,data,take);
        s->buflen+=take; data+=take; len-=take;
        if(s->buflen==64){ sha256_block(s,s->buf); s->buflen=0; }
    }
}
static NOINLINE void sha256_final(struct sha256*s,u8 out[32]){
    u64 bits=s->len*8;
    u8 pad=0x80;
    sha256_update(s,&pad,1);
    pad=0;
    while(s->buflen!=56) sha256_update(s,&pad,1);
    u8 lenb[8];
    for(int i=0;i<8;i++) lenb[i]=(u8)(bits>>(56-8*i));
    /* bypass len accounting for the length block */
    for(int i=0;i<8;i++){
        s->buf[s->buflen++]=lenb[i];
        if(s->buflen==64){ sha256_block(s,s->buf); s->buflen=0; }
    }
    for(int i=0;i<8;i++){
        out[i*4]=(u8)(s->h[i]>>24); out[i*4+1]=(u8)(s->h[i]>>16);
        out[i*4+2]=(u8)(s->h[i]>>8); out[i*4+3]=(u8)s->h[i];
    }
}
static void sha256_hash(const u8*data,int len,u8 out[32]){
    struct sha256 s; sha256_init(&s);
    sha256_update(&s,data,len); sha256_final(&s,out);
}
/* public streaming wrappers (same layout as struct sha256) */
void noema_sha256_init(struct sha256_ctx*s){ sha256_init((struct sha256*)s); }
void noema_sha256_update(struct sha256_ctx*s,const tls_u8*data,int len){
    sha256_update((struct sha256*)s,data,len);
}
void noema_sha256_final(struct sha256_ctx*s,tls_u8 out[32]){
    sha256_final((struct sha256*)s,out);
}
static void hmac_sha256(const u8*key,int keylen,const u8*data,int len,
                        u8 out[32]){
    u8 k[64],ipad[64],opad[64],inner[32];
    mem_set(k,0,64);
    if(keylen>64) sha256_hash(key,keylen,k);
    else mem_copy(k,key,keylen);
    for(int i=0;i<64;i++){ ipad[i]=k[i]^0x36; opad[i]=k[i]^0x5c; }
    struct sha256 s;
    sha256_init(&s); sha256_update(&s,ipad,64);
    sha256_update(&s,data,len); sha256_final(&s,inner);
    sha256_init(&s); sha256_update(&s,opad,64);
    sha256_update(&s,inner,32); sha256_final(&s,out);
}
static void hkdf_extract(const u8*salt,int saltlen,const u8*ikm,int ikmlen,
                         u8 out[32]){
    static const u8 zeros[32]={0};
    if(!salt){ salt=zeros; saltlen=32; }
    hmac_sha256(salt,saltlen,ikm,ikmlen,out);
}
static void hkdf_expand(const u8*prk,const u8*info,int infolen,
                        u8*out,int outlen){
    u8 t[32]; int done=0; u8 counter=1;
    while(done<outlen){
        u8 msg[512];
        int pos=0;
        if(done>0){ mem_copy(msg,t,32); pos=32; }
        mem_copy(msg+pos,info,infolen); pos+=infolen;
        msg[pos++]=counter++;
        hmac_sha256(prk,32,msg,pos,t);
        int take=outlen-done; if(take>32) take=32;
        mem_copy(out+done,t,take);
        done+=take;
    }
}
/* HKDF-Expand-Label (TLS 1.3): label prefixed with "tls13 " */
static void hkdf_expand_label(const u8*secret,const char*label,
                              const u8*context,int contextlen,
                              u8*out,int outlen){
    u8 info[256]; int pos=0;
    info[pos++]=(u8)(outlen>>8); info[pos++]=(u8)outlen;
    int llen=str_len(label)+6;
    info[pos++]=(u8)llen;
    mem_copy(info+pos,"tls13 ",6); pos+=6;
    mem_copy(info+pos,label,str_len(label)); pos+=str_len(label);
    info[pos++]=(u8)contextlen;
    if(contextlen){ mem_copy(info+pos,context,contextlen); pos+=contextlen; }
    hkdf_expand(secret,info,pos,out,outlen);
}
static void derive_secret(const u8*secret,const char*label,
                          const u8*transcript_hash,u8 out[32]){
    hkdf_expand_label(secret,label,transcript_hash,32,out,32);
}

/* ---------------- ChaCha20-Poly1305 ---------------- */
#define QR(a,b,c,d) do{ \
    a+=b; d^=a; d=rotl(d,16); c+=d; b^=c; b=rotl(b,12); \
    a+=b; d^=a; d=rotl(d,8);  c+=d; b^=c; b=rotl(b,7); }while(0)
static void chacha20_block(const u8 key[32],const u8 nonce[12],u32 counter,
                           u8 out[64]){
    u32 st[16],orig[16];
    st[0]=0x61707865; st[1]=0x3320646e; st[2]=0x79622d32; st[3]=0x6b206574;
    for(int i=0;i<8;i++) st[4+i]=rd32le(key+i*4);
    st[12]=counter;
    for(int i=0;i<3;i++) st[13+i]=rd32le(nonce+i*4);
    for(int i=0;i<16;i++) orig[i]=st[i];
    for(int i=0;i<10;i++){
        QR(st[0],st[4],st[8],st[12]); QR(st[1],st[5],st[9],st[13]);
        QR(st[2],st[6],st[10],st[14]); QR(st[3],st[7],st[11],st[15]);
        QR(st[0],st[5],st[10],st[15]); QR(st[1],st[6],st[11],st[12]);
        QR(st[2],st[7],st[8],st[13]); QR(st[3],st[4],st[9],st[14]);
    }
    for(int i=0;i<16;i++) wr32le(out+i*4,st[i]+orig[i]);
}
static void chacha20_xor(const u8 key[32],const u8 nonce[12],u32 counter,
                         const u8*in,u8*out,int len){
    u8 block[64];
    while(len>0){
        chacha20_block(key,nonce,counter++,block);
        int take=len>64?64:len;
        for(int i=0;i<take;i++) out[i]=in[i]^block[i];
        in+=take; out+=take; len-=take;
    }
}
/* Poly1305 with 26-bit limbs */
struct poly1305 { u32 r[5],h[5],pad[4]; };
static void poly1305_init(struct poly1305*p,const u8 key[32]){
    u32 t0=rd32le(key),t1=rd32le(key+4),t2=rd32le(key+8),t3=rd32le(key+12);
    p->r[0]=t0&0x3ffffff;
    p->r[1]=((t0>>26)|(t1<<6))&0x3ffff03;
    p->r[2]=((t1>>20)|(t2<<12))&0x3ffc0ff;
    p->r[3]=((t2>>14)|(t3<<18))&0x3f03fff;
    p->r[4]=(t3>>8)&0x00fffff;
    for(int i=0;i<5;i++) p->h[i]=0;
    for(int i=0;i<4;i++) p->pad[i]=rd32le(key+16+i*4);
}
static void poly1305_block(struct poly1305*p,const u8*data,int len,int final){
    u8 buf[16]; mem_set(buf,0,16); mem_copy(buf,data,len);
    if(final&&len<16) buf[len]=1;
    u32 t0=rd32le(buf),t1=rd32le(buf+4),t2=rd32le(buf+8),t3=rd32le(buf+12);
    p->h[0]+=t0&0x3ffffff;
    p->h[1]+=((t0>>26)|(t1<<6))&0x3ffffff;
    p->h[2]+=((t1>>20)|(t2<<12))&0x3ffffff;
    p->h[3]+=((t2>>14)|(t3<<18))&0x3ffffff;
    p->h[4]+=(t3>>8);
    if(len==16) p->h[4]+=(1u<<24);   /* 2^128 term for full blocks */
    u32 s1=p->r[1]*5,s2=p->r[2]*5,s3=p->r[3]*5,s4=p->r[4]*5;
    u64 d0=(u64)p->h[0]*p->r[0]+(u64)p->h[1]*s4+(u64)p->h[2]*s3+(u64)p->h[3]*s2+(u64)p->h[4]*s1;
    u64 d1=(u64)p->h[0]*p->r[1]+(u64)p->h[1]*p->r[0]+(u64)p->h[2]*s4+(u64)p->h[3]*s3+(u64)p->h[4]*s2;
    u64 d2=(u64)p->h[0]*p->r[2]+(u64)p->h[1]*p->r[1]+(u64)p->h[2]*p->r[0]+(u64)p->h[3]*s4+(u64)p->h[4]*s3;
    u64 d3=(u64)p->h[0]*p->r[3]+(u64)p->h[1]*p->r[2]+(u64)p->h[2]*p->r[1]+(u64)p->h[3]*p->r[0]+(u64)p->h[4]*s4;
    u64 d4=(u64)p->h[0]*p->r[4]+(u64)p->h[1]*p->r[3]+(u64)p->h[2]*p->r[2]+(u64)p->h[3]*p->r[1]+(u64)p->h[4]*p->r[0];
    u32 c;
    c=(u32)(d0>>26); p->h[0]=(u32)d0&0x3ffffff; d1+=c;
    c=(u32)(d1>>26); p->h[1]=(u32)d1&0x3ffffff; d2+=c;
    c=(u32)(d2>>26); p->h[2]=(u32)d2&0x3ffffff; d3+=c;
    c=(u32)(d3>>26); p->h[3]=(u32)d3&0x3ffffff; d4+=c;
    c=(u32)(d4>>26); p->h[4]=(u32)d4&0x3ffffff;
    p->h[0]+=c*5;
    c=p->h[0]>>26; p->h[0]&=0x3ffffff; p->h[1]+=c;
}
static void poly1305_mac(const u8 key[32],const u8*data,int len,u8 tag[16]){
    struct poly1305 p;
    poly1305_init(&p,key);
    while(len>=16){ poly1305_block(&p,data,16,0); data+=16; len-=16; }
    if(len>0) poly1305_block(&p,data,len,1);
    /* full carry */
    u32 c;
    c=p.h[1]>>26; p.h[1]&=0x3ffffff; p.h[2]+=c;
    c=p.h[2]>>26; p.h[2]&=0x3ffffff; p.h[3]+=c;
    c=p.h[3]>>26; p.h[3]&=0x3ffffff; p.h[4]+=c;
    c=p.h[4]>>26; p.h[4]&=0x3ffffff; p.h[0]+=c*5;
    c=p.h[0]>>26; p.h[0]&=0x3ffffff; p.h[1]+=c;
    /* compute h + -p, select */
    u32 g0=p.h[0]+5; c=g0>>26; g0&=0x3ffffff;
    u32 g1=p.h[1]+c; c=g1>>26; g1&=0x3ffffff;
    u32 g2=p.h[2]+c; c=g2>>26; g2&=0x3ffffff;
    u32 g3=p.h[3]+c; c=g3>>26; g3&=0x3ffffff;
    u32 g4=p.h[4]+c-(1u<<26);
    /* if h >= p then g4 does not borrow (top bit clear) */
    u32 mask=(g4>>31)-1;        /* h>=p: mask=0xffffffff, else 0 */
    u32 nmask=~mask;
    p.h[0]=(p.h[0]&nmask)|(g0&mask);
    p.h[1]=(p.h[1]&nmask)|(g1&mask);
    p.h[2]=(p.h[2]&nmask)|(g2&mask);
    p.h[3]=(p.h[3]&nmask)|(g3&mask);
    p.h[4]=(p.h[4]&nmask)|(g4&mask);
    /* serialize h mod 2^128 + pad */
    u64 f;
    u32 h0=p.h[0]|(p.h[1]<<26);
    u32 h1=(p.h[1]>>6)|(p.h[2]<<20);
    u32 h2=(p.h[2]>>12)|(p.h[3]<<14);
    u32 h3=(p.h[3]>>18)|(p.h[4]<<8);
    f=(u64)h0+p.pad[0]; wr32le(tag,(u32)f);
    f=(u64)h1+p.pad[1]+(f>>32); wr32le(tag+4,(u32)f);
    f=(u64)h2+p.pad[2]+(f>>32); wr32le(tag+8,(u32)f);
    f=(u64)h3+p.pad[3]+(f>>32); wr32le(tag+12,(u32)f);
}
static void poly1305_aead_tag(const u8 key[32],const u8 nonce[12],
                              const u8*aad,int aadlen,
                              const u8*cipher,int cipherlen,u8 tag[16]){
    u8 polykey[32],block[64];
    chacha20_block(key,nonce,0,block);
    mem_copy(polykey,block,32);
    /* mac over aad|pad|cipher|pad|len(aad)|len(cipher) */
    static u8 macbuf[20000];
    int pos=0;
    mem_copy(macbuf+pos,aad,aadlen); pos+=aadlen;
    while(pos%16){ macbuf[pos++]=0; }
    mem_copy(macbuf+pos,cipher,cipherlen); pos+=cipherlen;
    while(pos%16){ macbuf[pos++]=0; }
    for(int i=0;i<8;i++) macbuf[pos++]=(u8)((u64)aadlen>>(8*i));
    for(int i=0;i<8;i++) macbuf[pos++]=(u8)((u64)cipherlen>>(8*i));
    poly1305_mac(polykey,macbuf,pos,tag);
}
static void aead_encrypt(const u8 key[32],const u8 nonce[12],
                         const u8*aad,int aadlen,
                         const u8*plain,u8*cipher,int len,u8 tag[16]){
    chacha20_xor(key,nonce,1,plain,cipher,len);
    poly1305_aead_tag(key,nonce,aad,aadlen,cipher,len,tag);
}
static int aead_decrypt(const u8 key[32],const u8 nonce[12],
                        const u8*aad,int aadlen,
                        const u8*cipher,u8*plain,int len,const u8 tag[16]){
    u8 expect[16];
    poly1305_aead_tag(key,nonce,aad,aadlen,cipher,len,expect);
    u8 diff=0;
    for(int i=0;i<16;i++) diff|=expect[i]^tag[i];
    if(diff) return -1;
    chacha20_xor(key,nonce,1,cipher,plain,len);
    return 0;
}

/* ---------------- AES-128/256 + GHASH/GCM (TLS 1.2) ----------------
 * Encrypt-only AES (GCM never needs the inverse cipher). Table S-box;
 * not constant-time w.r.t. cache, same class as the rest of this file. */
static const u8 aes_sbox[256]={
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16};
static u8 aes_xtime(u8 x){
    return (u8)((x<<1)^((x&0x80)?0x1b:0));
}
/* Expand key (16 or 32 bytes) into rk[240]; returns round count. */
static NOINLINE int aes_expand(const u8*key,int keylen,u8*rk){
    int nk=keylen/4,rounds=nk+6;
    mem_copy(rk,key,keylen);
    u8 rcon=1;
    for(int i=nk;i<4*(rounds+1);i++){
        u8 t[4];
        mem_copy(t,rk+(i-1)*4,4);
        if(i%nk==0){
            u8 u=t[0];
            t[0]=(u8)(aes_sbox[t[1]]^rcon);
            t[1]=aes_sbox[t[2]]; t[2]=aes_sbox[t[3]]; t[3]=aes_sbox[u];
            rcon=aes_xtime(rcon);
        } else if(nk>6&&i%nk==4){
            for(int j=0;j<4;j++) t[j]=aes_sbox[t[j]];
        }
        for(int j=0;j<4;j++) rk[i*4+j]=(u8)(rk[(i-nk)*4+j]^t[j]);
    }
    return rounds;
}
static void aes_encrypt_block(const u8*rk,int rounds,const u8 in[16],
                              u8 out[16]){
    u8 s[16];
    for(int i=0;i<16;i++) s[i]=(u8)(in[i]^rk[i]);
    for(int round=1;round<=rounds;round++){
        u8 t[16];
        for(int i=0;i<16;i++) t[i]=aes_sbox[s[i]];
        /* ShiftRows: state index is row + 4*col, row r shifts left r */
        for(int r=0;r<4;r++)
            for(int c=0;c<4;c++) s[r+4*c]=t[r+4*((c+r)&3)];
        if(round<rounds){               /* MixColumns */
            for(int c=0;c<4;c++){
                u8*a=s+4*c;
                u8 a0=a[0],a1=a[1],a2=a[2],a3=a[3];
                a[0]=(u8)(aes_xtime(a0)^(aes_xtime(a1)^a1)^a2^a3);
                a[1]=(u8)(a0^aes_xtime(a1)^(aes_xtime(a2)^a2)^a3);
                a[2]=(u8)(a0^a1^aes_xtime(a2)^(aes_xtime(a3)^a3));
                a[3]=(u8)((aes_xtime(a0)^a0)^a1^a2^aes_xtime(a3));
            }
        }
        for(int i=0;i<16;i++) s[i]^=rk[round*16+i];
    }
    mem_copy(out,s,16);
}
static u64 rd64be(const u8*p){
    u64 v=0;
    for(int i=0;i<8;i++) v=(v<<8)|p[i];
    return v;
}
static void wr64be(u8*p,u64 v){
    for(int i=0;i<8;i++) p[i]=(u8)(v>>(56-8*i));
}
/* GHASH multiply in GF(2^128), SP 800-38D Algorithm 1 (bit-serial;
 * lean, and fast enough for record-sized inputs). */
static NOINLINE void ghash_mul(u64 xh,u64 xl,u64 hh,u64 hl,u64*zh,u64*zl){
    u64 rh=0,rl=0,vh=hh,vl=hl;
    for(int i=0;i<128;i++){
        u64 bit=i<64?(xh>>(63-i))&1:(xl>>(127-i))&1;
        if(bit){ rh^=vh; rl^=vl; }
        u64 lsb=vl&1;
        vl=(vl>>1)|((vh&1)<<63);
        vh>>=1;
        if(lsb) vh^=0xe100000000000000ULL;
    }
    *zh=rh; *zl=rl;
}
struct aes_gcm { u8 rk[240]; int rounds; u8 h[16]; u8 j0[16]; };
static void aes_gcm_setup(struct aes_gcm*g,const u8*key,int keylen,
                          const u8 nonce[12]){
    static const u8 zeros[16]={0};
    g->rounds=aes_expand(key,keylen,g->rk);
    aes_encrypt_block(g->rk,g->rounds,zeros,g->h);
    mem_copy(g->j0,nonce,12);
    g->j0[12]=0; g->j0[13]=0; g->j0[14]=0; g->j0[15]=1;
}
static NOINLINE void ghash_blocks(u64*yh,u64*yl,u64 hh,u64 hl,
                                  const u8*p,int len){
    while(len>0){
        u8 block[16];
        int take=len>16?16:len;
        mem_set(block,0,16);
        mem_copy(block,p,take);
        *yh^=rd64be(block); *yl^=rd64be(block+8);
        ghash_mul(*yh,*yl,hh,hl,yh,yl);
        p+=take; len-=take;
    }
}
static NOINLINE void aes_gcm_tag(struct aes_gcm*g,const u8*aad,int aadlen,
                        const u8*cipher,int cipherlen,u8 tag[16]){
    u64 hh=rd64be(g->h),hl=rd64be(g->h+8),yh=0,yl=0;
    ghash_blocks(&yh,&yl,hh,hl,aad,aadlen);
    ghash_blocks(&yh,&yl,hh,hl,cipher,cipherlen);
    /* length block: BE64(aad_bits) || BE64(cipher_bits) */
    yh^=(u64)aadlen*8;
    yl^=(u64)cipherlen*8;
    ghash_mul(yh,yl,hh,hl,&yh,&yl);
    u8 s[16],ej0[16];
    wr64be(s,yh); wr64be(s+8,yl);
    aes_encrypt_block(g->rk,g->rounds,g->j0,ej0);
    for(int i=0;i<16;i++) tag[i]=(u8)(s[i]^ej0[i]);
}
static void aes_gcm_crypt(struct aes_gcm*g,const u8*in,u8*out,int len){
    u8 counter[16],stream[16];
    mem_copy(counter,g->j0,16);
    u32 ctr=1;
    while(len>0){
        ctr++;                          /* data starts at inc32(J0)=2 */
        counter[12]=(u8)(ctr>>24); counter[13]=(u8)(ctr>>16);
        counter[14]=(u8)(ctr>>8); counter[15]=(u8)ctr;
        aes_encrypt_block(g->rk,g->rounds,counter,stream);
        int take=len>16?16:len;
        for(int i=0;i<take;i++) out[i]=(u8)(in[i]^stream[i]);
        in+=take; out+=take; len-=take;
    }
}
static NOINLINE void aes_gcm_encrypt(const u8*key,int keylen,const u8 nonce[12],
                            const u8*aad,int aadlen,const u8*plain,
                            u8*cipher,int len,u8 tag[16]){
    struct aes_gcm g;
    aes_gcm_setup(&g,key,keylen,nonce);
    aes_gcm_crypt(&g,plain,cipher,len);
    aes_gcm_tag(&g,aad,aadlen,cipher,len,tag);
}
static NOINLINE int aes_gcm_decrypt(const u8*key,int keylen,const u8 nonce[12],
                           const u8*aad,int aadlen,const u8*cipher,
                           u8*plain,int len,const u8 tag[16]){
    struct aes_gcm g;
    u8 expect[16];
    aes_gcm_setup(&g,key,keylen,nonce);
    aes_gcm_tag(&g,aad,aadlen,cipher,len,expect);
    u8 diff=0;
    for(int i=0;i<16;i++) diff|=(u8)(expect[i]^tag[i]);
    if(diff) return -1;
    aes_gcm_crypt(&g,cipher,plain,len);
    return 0;
}

/* ---------------- generic bignum (little-endian limbs) ---------------- */
#define BN_MAX 128
static int bn_cmp(const u32*a,const u32*b,int n){
    for(int i=n-1;i>=0;i--){
        if(a[i]!=b[i]) return a[i]>b[i]?1:-1;
    }
    return 0;
}
static void bn_sub(u32*out,const u32*a,const u32*b,int n){
    u64 borrow=0;
    for(int i=0;i<n;i++){
        u64 cur=(u64)a[i]-b[i]-borrow;
        out[i]=(u32)cur;
        borrow=(cur>>63)&1;
    }
}
static void bn_add(u32*out,const u32*a,const u32*b,int n){
    u64 carry=0;
    for(int i=0;i<n;i++){
        u64 cur=(u64)a[i]+b[i]+carry;
        out[i]=(u32)cur; carry=cur>>32;
    }
}
/* out = a*b mod mod, n limbs. Bitwise long-division reduction:
 * simple and auditable; fast enough for verify-only workloads. */
static void bn_modmul(const u32*a,const u32*b,const u32*mod,int n,u32*out){
    static u32 prod[2*BN_MAX];
    for(int i=0;i<2*n;i++) prod[i]=0;
    for(int i=0;i<n;i++){
        u64 carry=0;
        for(int j=0;j<n;j++){
            u64 cur=(u64)prod[i+j]+(u64)a[i]*b[j]+carry;
            prod[i+j]=(u32)cur; carry=cur>>32;
        }
        prod[i+n]=(u32)carry;
    }
    static u32 rem[BN_MAX+1];
    for(int i=0;i<=n;i++) rem[i]=0;
    for(int bit=2*n*32-1;bit>=0;bit--){
        u32 carry=(prod[bit/32]>>(bit%32))&1;
        for(int i=0;i<=n;i++){
            u32 next=rem[i]>>31;
            rem[i]=(rem[i]<<1)|carry;
            carry=next;
        }
        /* if rem >= mod, subtract */
        int ge=rem[n]!=0;
        if(!ge){
            ge=1;
            for(int i=n-1;i>=0;i--){
                if(rem[i]!=mod[i]){ ge=rem[i]>mod[i]; break; }
            }
        }
        if(ge){
            u64 borrow=0;
            for(int i=0;i<n;i++){
                u64 cur=(u64)rem[i]-mod[i]-borrow;
                rem[i]=(u32)cur; borrow=(cur>>63)&1;
            }
            rem[n]-=(u32)borrow;
        }
    }
    for(int i=0;i<n;i++) out[i]=rem[i];
}
static void bn_modexp_bytes(const u32*base,const u8*exp,int explen,
                            const u32*mod,int n,u32*out){
    static u32 result[BN_MAX],b[BN_MAX],tmp[BN_MAX];
    for(int i=0;i<n;i++){ result[i]=0; b[i]=base[i]; }
    result[0]=1;
    for(int i=0;i<explen;i++){
        for(int bit=7;bit>=0;bit--){
            bn_modmul(result,result,mod,n,tmp);
            for(int j=0;j<n;j++) result[j]=tmp[j];
            if((exp[i]>>bit)&1){
                bn_modmul(result,b,mod,n,tmp);
                for(int j=0;j<n;j++) result[j]=tmp[j];
            }
        }
    }
    for(int i=0;i<n;i++) out[i]=result[i];
}
static NOINLINE void bn_from_bytes(const u8*bytes,int len,u32*out,int n){
    for(int i=0;i<n;i++) out[i]=0;
    for(int i=0;i<len;i++){
        int pos=len-1-i;
        if(pos/4<n) out[pos/4]|=(u32)bytes[i]<<((pos%4)*8);
    }
}
static NOINLINE void bn_to_bytes(const u32*a,int n,u8*out,int len){
    for(int i=0;i<len;i++){
        int pos=len-1-i;
        out[i]=pos/4<n?(u8)(a[pos/4]>>((pos%4)*8)):0;
    }
}

/* RSA PKCS#1 v1.5 SHA-256 verify. modulus/exponent/signature big-endian. */
static int rsa_pkcs1_sha256_verify(const u8*mod,int modlen,
                                   const u8*exp,int explen,
                                   const u8*sig,int siglen,
                                   const u8*hash32){
    if(siglen!=modlen||modlen>512||explen>8) return -1;
    int n=(modlen+3)/4;
    static u32 m[BN_MAX],s[BN_MAX],r[BN_MAX];
    bn_from_bytes(mod,modlen,m,n);
    bn_from_bytes(sig,siglen,s,n);
    if(bn_cmp(s,m,n)>=0) return -1;
    bn_modexp_bytes(s,exp,explen,m,n,r);
    static u8 em[512];
    bn_to_bytes(r,n,em,modlen);
    static const u8 prefix[19]={
        0x30,0x31,0x30,0x0d,0x06,0x09,0x60,0x86,0x48,0x01,0x65,0x03,
        0x04,0x02,0x01,0x05,0x00,0x04,0x20};
    int tlen=19+32;
    if(modlen<tlen+11) return -1;
    if(em[0]!=0x00||em[1]!=0x01) return -1;
    int i=2;
    while(i<modlen-tlen-1){
        if(em[i]!=0xff) return -1;
        i++;
    }
    if(em[i]!=0x00) return -1;
    i++;
    if(mem_cmp(em+i,prefix,19)!=0) return -1;
    if(mem_cmp(em+i+19,hash32,32)!=0) return -1;
    return 0;
}
/* RSA-PSS SHA-256, MGF1-SHA256, salt length 32 (TLS 1.3 profile). */
static void mgf1_sha256(const u8*seed,int seedlen,u8*out,int outlen){
    int done=0; u32 counter=0;
    while(done<outlen){
        struct sha256 s; sha256_init(&s);
        sha256_update(&s,seed,seedlen);
        u8 cb[4]={(u8)(counter>>24),(u8)(counter>>16),
                  (u8)(counter>>8),(u8)counter};
        sha256_update(&s,cb,4);
        u8 h[32]; sha256_final(&s,h);
        int take=outlen-done; if(take>32) take=32;
        mem_copy(out+done,h,take);
        done+=take; counter++;
    }
}
static int rsa_pss_sha256_verify(const u8*mod,int modlen,
                                 const u8*exp,int explen,
                                 const u8*sig,int siglen,
                                 const u8*hash32){
    if(siglen!=modlen||modlen>512||explen>8) return -1;
    int n=(modlen+3)/4;
    static u32 m[BN_MAX],s[BN_MAX],r[BN_MAX];
    bn_from_bytes(mod,modlen,m,n);
    bn_from_bytes(sig,siglen,s,n);
    if(bn_cmp(s,m,n)>=0) return -1;
    bn_modexp_bytes(s,exp,explen,m,n,r);
    static u8 em[512];
    bn_to_bytes(r,n,em,modlen);
    int emlen=modlen;
    if(em[emlen-1]!=0xbc) return -1;
    int dblen=emlen-32-1;
    if(dblen<32+2) return -1;
    static u8 mask[512];
    mgf1_sha256(em+dblen,32,mask,dblen);
    static u8 db[512];
    for(int i=0;i<dblen;i++) db[i]=em[i]^mask[i];
    /* top bits of first byte must be zero (modulus bit length) */
    int modbits=modlen*8;
    while(modbits>0&&((mod[0]>>((modbits-1)%8))&1)==0) modbits--;
    int excess=emlen*8-(modbits-1);
    if(excess>0&&(em[0]>>(8-excess))!=0) return -1;
    if(excess>0) db[0]&=(u8)(0xff>>excess);
    int i=0;
    while(i<dblen-33){
        if(db[i]!=0) return -1;
        i++;
    }
    if(db[i]!=0x01) return -1;
    const u8*salt=db+dblen-32;
    struct sha256 hs; sha256_init(&hs);
    u8 zeros[8]={0};
    sha256_update(&hs,zeros,8);
    sha256_update(&hs,hash32,32);
    sha256_update(&hs,salt,32);
    u8 h[32]; sha256_final(&hs,h);
    if(mem_cmp(h,em+dblen,32)!=0) return -1;
    return 0;
}

/* ---------------- X25519 ---------------- */
typedef u32 fe25519[8];
static const u32 p25519[8]={0xffffffed,0xffffffff,0xffffffff,0xffffffff,
                            0xffffffff,0xffffffff,0xffffffff,0x7fffffff};
static void fe_copy(fe25519 out,const fe25519 a){
    for(int i=0;i<8;i++) out[i]=a[i];
}
static void fe_add(fe25519 out,const fe25519 a,const fe25519 b){
    u64 carry=0;
    for(int i=0;i<8;i++){
        u64 cur=(u64)a[i]+b[i]+carry;
        out[i]=(u32)cur; carry=cur>>32;
    }
    /* subtract p if >= p (carry out means definitely) */
    if(carry||bn_cmp(out,p25519,8)>=0){
        u32 tmp[8]; bn_sub(tmp,out,p25519,8);
        fe_copy(out,tmp);
    }
}
static void fe_sub(fe25519 out,const fe25519 a,const fe25519 b){
    u32 tmp[8];
    if(bn_cmp(a,b,8)>=0){
        bn_sub(out,a,b,8);
    } else {
        bn_add(tmp,a,p25519,8);
        bn_sub(out,tmp,b,8);
    }
}
static void fe_mul(fe25519 out,const fe25519 a,const fe25519 b){
    u64 prod[16];
    for(int i=0;i<16;i++) prod[i]=0;
    for(int i=0;i<8;i++){
        u64 carry=0;
        for(int j=0;j<8;j++){
            u64 cur=prod[i+j]+(u64)a[i]*b[j]+carry;
            prod[i+j]=cur&0xffffffffu; carry=cur>>32;
        }
        prod[i+8]+=carry;
    }
    /* fold high half: 2^256 = 38 (mod p) */
    for(int i=15;i>=8;i--){
        prod[i-8]+=prod[i]*38;
        prod[i]=0;
    }
    for(int round=0;round<3;round++){
        u64 carry=0;
        for(int i=0;i<8;i++){
            u64 cur=prod[i]+carry;
            prod[i]=cur&0xffffffffu; carry=cur>>32;
        }
        if(!carry) break;
        prod[0]+=carry*38;
    }
    for(int i=0;i<8;i++) out[i]=(u32)prod[i];
    if(bn_cmp(out,p25519,8)>=0){
        u32 tmp[8]; bn_sub(tmp,out,p25519,8); fe_copy(out,tmp);
    }
}
static void fe_cswap(fe25519 a,fe25519 b,int swap){
    u32 mask=(u32)-swap;
    for(int i=0;i<8;i++){
        u32 t=mask&(a[i]^b[i]);
        a[i]^=t; b[i]^=t;
    }
}
static void x25519(u8 out[32],const u8 scalar[32],const u8 ucoord[32]){
    u8 k[32]; mem_copy(k,scalar,32);
    k[0]&=248; k[31]&=127; k[31]|=64;
    fe25519 x1,x2,z2,x3,z3;
    for(int i=0;i<8;i++){
        x1[i]=rd32le(ucoord+i*4);
        x2[i]=0; z2[i]=0; x3[i]=0; z3[i]=0;
    }
    x1[7]&=0x7fffffff;
    x2[0]=1; fe_copy(x3,x1); z3[0]=1;
    int swap=0;
    fe25519 a,b,c,d,e,aa,bb,cb,da,t1,t2;
    for(int bit=254;bit>=0;bit--){
        int kbit=(k[bit/8]>>(bit%8))&1;
        swap^=kbit;
        fe_cswap(x2,x3,swap);
        fe_cswap(z2,z3,swap);
        swap=kbit;
        fe_add(a,x2,z2); fe_sub(b,x2,z2);
        fe_add(c,x3,z3); fe_sub(d,x3,z3);
        fe_mul(aa,a,a); fe_mul(bb,b,b);
        fe_mul(cb,c,b); fe_mul(da,d,a);
        fe_add(t1,da,cb); fe_sub(t2,da,cb);
        fe_mul(x3,t1,t1);
        fe_mul(t2,t2,t2);
        fe_mul(z3,x1,t2);
        fe_mul(x2,aa,bb);
        fe_sub(e,aa,bb);
        /* z2 = e * (aa + a24*e), a24=121665 */
        fe25519 a24e; u64 carry=0;
        for(int i=0;i<8;i++){
            u64 cur=(u64)e[i]*121665+carry;
            a24e[i]=(u32)cur; carry=cur>>32;
        }
        if(carry){ u32 cf[8]={0}; cf[0]=(u32)(carry*38);
                   fe25519 tmp; fe_copy(tmp,a24e); fe_add(a24e,tmp,cf); }
        fe_add(t1,aa,a24e);
        fe_mul(z2,e,t1);
    }
    fe_cswap(x2,x3,swap);
    fe_cswap(z2,z3,swap);
    /* invert z2: z2^(p-2) */
    static const u8 p_minus_2[32]={
        0x7f,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
        0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
        0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xeb};
    fe25519 inv,result;
    for(int i=0;i<8;i++){ result[i]=0; }
    result[0]=1;
    fe_copy(inv,z2);
    for(int i=0;i<32;i++){
        for(int bit=7;bit>=0;bit--){
            fe25519 tmp; fe_mul(tmp,result,result); fe_copy(result,tmp);
            if((p_minus_2[i]>>bit)&1){
                fe_mul(tmp,result,inv); fe_copy(result,tmp);
            }
        }
    }
    fe25519 shared;
    fe_mul(shared,x2,result);
    for(int i=0;i<8;i++) wr32le(out+i*4,shared[i]);
}

/* ---------------- SHA-512 + Ed25519 verify (signed updates) ---------------- */
struct sha512 { u64 h[8]; u64 len; u8 buf[128]; int buflen; };
static const u64 sha512_k[80]={
    0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
    0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
    0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
    0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL};
#define ROR64(x,n) (((x)>>(n))|((x)<<(64-(n))))
static void sha512_block(struct sha512*s,const u8*p){
    u64 w[80];
    for(int i=0;i<16;i++){
        u64 v=0;
        for(int j=0;j<8;j++) v=(v<<8)|p[i*8+j];
        w[i]=v;
    }
    for(int i=16;i<80;i++){
        u64 s0=ROR64(w[i-15],1)^ROR64(w[i-15],8)^(w[i-15]>>7);
        u64 s1=ROR64(w[i-2],19)^ROR64(w[i-2],61)^(w[i-2]>>6);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    u64 a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3];
    u64 e=s->h[4],f=s->h[5],g=s->h[6],h=s->h[7];
    for(int i=0;i<80;i++){
        u64 S1=ROR64(e,14)^ROR64(e,18)^ROR64(e,41);
        u64 ch=(e&f)^(~e&g);
        u64 t1=h+S1+ch+sha512_k[i]+w[i];
        u64 S0=ROR64(a,28)^ROR64(a,34)^ROR64(a,39);
        u64 maj=(a&b)^(a&c)^(b&c);
        u64 t2=S0+maj;
        h=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
    }
    s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;
    s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;
}
static void sha512_init(struct sha512*s){
    static const u64 h0[8]={0x6a09e667f3bcc908ULL,0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL,0xa54ff53a5f1d36f1ULL,0x510e527fade682d1ULL,
        0x9b05688c2b3e6c1fULL,0x1f83d9abfb41bd6bULL,0x5be0cd19137e2179ULL};
    for(int i=0;i<8;i++) s->h[i]=h0[i];
    s->len=0; s->buflen=0;
}
static NOINLINE void sha512_update(struct sha512*s,const u8*data,int len){
    s->len+=(u64)len;
    while(len>0){
        int take=128-s->buflen;
        if(take>len) take=len;
        mem_copy(s->buf+s->buflen,data,take);
        s->buflen+=take; data+=take; len-=take;
        if(s->buflen==128){ sha512_block(s,s->buf); s->buflen=0; }
    }
}
static void sha512_final(struct sha512*s,u8 out[64]){
    u64 bits=s->len*8;
    u8 pad=0x80;
    sha512_update(s,&pad,1);
    pad=0;
    while(s->buflen!=112) sha512_update(s,&pad,1);
    u8 lenbuf[16]={0};
    for(int i=0;i<8;i++) lenbuf[15-i]=(u8)(bits>>(8*i));
    /* feed length without counting it */
    for(int i=0;i<16;i++){
        s->buf[s->buflen++]=lenbuf[i];
        if(s->buflen==128){ sha512_block(s,s->buf); s->buflen=0; }
    }
    for(int i=0;i<8;i++)
        for(int j=0;j<8;j++) out[i*8+j]=(u8)(s->h[i]>>(56-8*j));
}
/* SHA-384: SHA-512 core, distinct IV, output truncated to 48 bytes.
 * Needed for the TLS 1.2 AES256-GCM-SHA384 suites (PRF + Finished). */
static NOINLINE void sha384_init(struct sha512*s){
    static const u64 h0[8]={0xcbbb9d5dc1059ed8ULL,0x629a292a367cd507ULL,
        0x9159015a3070dd17ULL,0x152fecd8f70e5939ULL,0x67332667ffc00b31ULL,
        0x8eb44a8768581511ULL,0xdb0c2e0d64f98fa7ULL,0x47b5481dbefa4fa4ULL};
    for(int i=0;i<8;i++) s->h[i]=h0[i];
    s->len=0; s->buflen=0;
}
static NOINLINE void sha384_final(struct sha512*s,u8 out[48]){
    u8 full[64];
    sha512_final(s,full);
    mem_copy(out,full,48);
}
static NOINLINE void hmac_sha384(const u8*key,int keylen,const u8*data,int len,
                        u8 out[48]){
    u8 k[128],pad[128],inner[48];
    mem_set(k,0,128);
    if(keylen>128){
        struct sha512 s; sha384_init(&s);
        sha512_update(&s,key,keylen); sha384_final(&s,k);
    } else mem_copy(k,key,keylen);
    struct sha512 s;
    for(int i=0;i<128;i++) pad[i]=(u8)(k[i]^0x36);
    sha384_init(&s); sha512_update(&s,pad,128);
    sha512_update(&s,data,len); sha384_final(&s,inner);
    for(int i=0;i<128;i++) pad[i]=(u8)(k[i]^0x5c);
    sha384_init(&s); sha512_update(&s,pad,128);
    sha512_update(&s,inner,48); sha384_final(&s,out);
}
/* TLS 1.2 PRF (RFC 5246 5): P_hash with SHA-256 or SHA-384. */
static NOINLINE void prf12(int use384,const u8*secret,int secretlen,
                  const char*label,const u8*seed,int seedlen,
                  u8*out,int outlen){
    u8 ls[128];
    int llen=str_len(label);
    mem_copy(ls,label,llen);
    mem_copy(ls+llen,seed,seedlen);
    int lslen=llen+seedlen;
    int hashlen=use384?48:32;
    void (*hmac)(const u8*,int,const u8*,int,u8*)=
        use384?hmac_sha384:hmac_sha256;
    u8 a[48],chunk[48],msg[48+128];
    hmac(secret,secretlen,ls,lslen,a);
    int done=0;
    while(done<outlen){
        mem_copy(msg,a,hashlen);
        mem_copy(msg+hashlen,ls,lslen);
        hmac(secret,secretlen,msg,hashlen+lslen,chunk);
        int take=outlen-done; if(take>hashlen) take=hashlen;
        mem_copy(out+done,chunk,take);
        done+=take;
        if(done<outlen) hmac(secret,secretlen,a,hashlen,a);
    }
}

static const u32 ed_d[8]={0x135978a3,0x75eb4dca,0x4141d8ab,0x00700a4d,
                          0x7779e898,0x8cc74079,0x2b6ffe73,0x52036cee};
static const u32 ed_sqrtm1[8]={0x4a0ea0b0,0xc4ee1b27,0xad2fe478,0x2f431806,
                               0x3dfbd7a7,0x2b4d0099,0x4fc1df0b,0x2b832480};
static void fe_pow(fe25519 out,const fe25519 a,const u8 exp_be[32]){
    fe25519 result,tmp;
    for(int i=0;i<8;i++) result[i]=0;
    result[0]=1;
    for(int i=0;i<32;i++)
        for(int bit=7;bit>=0;bit--){
            fe_mul(tmp,result,result); fe_copy(result,tmp);
            if((exp_be[i]>>bit)&1){
                fe_mul(tmp,result,a); fe_copy(result,tmp);
            }
        }
    fe_copy(out,result);
}
static void fe_inv(fe25519 out,const fe25519 a){
    static const u8 p_minus_2[32]={
        0x7f,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
        0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
        0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xeb};
    fe_pow(out,a,p_minus_2);
}
struct ed_point { fe25519 x,y; };
static int ed_decompress(struct ed_point*pt,const u8 enc[32]){
    fe25519 y,y2,num,den,den_inv,x2,x,xsq;
    for(int i=0;i<8;i++) y[i]=rd32le(enc+i*4);
    int x_sign=(enc[31]>>7)&1;
    y[7]&=0x7fffffffu;
    if(bn_cmp(y,p25519,8)>=0) return -1;
    fe_mul(y2,y,y);
    fe25519 one={1,0,0,0,0,0,0,0};
    fe_sub(num,y2,one);                 /* y^2-1 */
    fe_mul(den,ed_d,y2);
    fe_add(den,den,one);                /* d*y^2+1 */
    fe_inv(den_inv,den);
    fe_mul(x2,num,den_inv);
    static const u8 exp_p38[32]={       /* (p+3)/8 */
        0x0f,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
        0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
        0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xfe};
    fe_pow(x,x2,exp_p38);
    fe_mul(xsq,x,x);
    if(bn_cmp(xsq,x2,8)!=0){
        fe_mul(x,x,ed_sqrtm1);
        fe_mul(xsq,x,x);
        if(bn_cmp(xsq,x2,8)!=0) return -1;
    }
    if((int)(x[0]&1)!=x_sign){
        fe25519 zero={0,0,0,0,0,0,0,0};
        fe_sub(x,zero,x);
    }
    fe_copy(pt->x,x);
    fe_copy(pt->y,y);
    return 0;
}
static void ed_add(struct ed_point*out,const struct ed_point*a,
                   const struct ed_point*b){
    fe25519 x1x2,y1y2,x1y2,x2y1,t,dt,one={1,0,0,0,0,0,0,0};
    fe25519 num_x,num_y,den_x,den_y,inv;
    fe_mul(x1x2,a->x,b->x);
    fe_mul(y1y2,a->y,b->y);
    fe_mul(x1y2,a->x,b->y);
    fe_mul(x2y1,b->x,a->y);
    fe_mul(t,x1x2,y1y2);
    fe_mul(dt,ed_d,t);
    fe_add(num_x,x1y2,x2y1);
    fe_add(num_y,y1y2,x1x2);            /* a=-1: y1y2 - a*x1x2 = y1y2+x1x2 */
    fe_add(den_x,one,dt);
    fe_sub(den_y,one,dt);
    fe_inv(inv,den_x);
    fe_mul(out->x,num_x,inv);
    fe_inv(inv,den_y);
    fe_mul(out->y,num_y,inv);
}
static void ed_scalarmult(struct ed_point*out,const struct ed_point*pt,
                          const u8 scalar_le[32]){
    struct ed_point result,addend;
    for(int i=0;i<8;i++){ result.x[i]=0; result.y[i]=0; }
    result.y[0]=1;
    addend=*pt;
    for(int i=0;i<256;i++){
        if((scalar_le[i>>3]>>(i&7))&1){
            struct ed_point tmp;
            ed_add(&tmp,&result,&addend);
            result=tmp;
        }
        struct ed_point tmp;
        ed_add(&tmp,&addend,&addend);
        addend=tmp;
    }
    *out=result;
}
static void ed_encode(u8 enc[32],const struct ed_point*pt){
    for(int i=0;i<8;i++) wr32le(enc+i*4,pt->y[i]);
    if(pt->x[0]&1) enc[31]|=0x80;
}
/* Verify Ed25519 signature. Returns 0 valid, -1 invalid.
 * Affine arithmetic with Fermat inversions: verify-only, not
 * constant-time; acceptable for update-signature checking where the
 * inputs are public. Small-order public keys are rejected by the
 * cofactorless equation check failing for honest signatures, and
 * S must be canonical (< L). */
int ed25519_verify(const u8 pub[32],const u8*msg,int msg_len,
                   const u8 sig[64]){
    static const u8 order_l[32]={
        0xed,0xd3,0xf5,0x5c,0x1a,0x63,0x12,0x58,0xd6,0x9c,0xf7,0xa2,
        0xde,0xf9,0xde,0x14,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0x10};
    /* S canonical? compare little-endian */
    int s_ge=1;
    for(int i=31;i>=0;i--){
        if(sig[32+i]!=order_l[i]){ s_ge=sig[32+i]>order_l[i]; break; }
        if(i==0) s_ge=1;
    }
    if(s_ge) return -1;
    struct ed_point a_pt,r_pt,base;
    if(ed_decompress(&a_pt,pub)!=0) return -1;
    if(ed_decompress(&r_pt,sig)!=0) return -1;
    static const u8 base_enc[32]={0x58,0x66,0x66,0x66,0x66,0x66,0x66,0x66,
        0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,
        0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66,0x66};
    if(ed_decompress(&base,base_enc)!=0) return -1;
    /* k = SHA512(R || A || M) mod L */
    struct sha512 hs;
    sha512_init(&hs);
    sha512_update(&hs,sig,32);
    sha512_update(&hs,pub,32);
    if(msg_len>0) sha512_update(&hs,msg,msg_len);
    u8 hash[64];
    sha512_final(&hs,hash);
    u32 hash_limbs[16],l_limbs[16],one_limbs[16]={1},k_limbs[16];
    for(int i=0;i<16;i++){
        hash_limbs[i]=rd32le(hash+i*4);
        l_limbs[i]=i<8?rd32le(order_l+i*4):0;
        if(i>0) one_limbs[i]=0;
    }
    bn_modmul(hash_limbs,one_limbs,l_limbs,16,k_limbs);
    u8 k_le[32];
    for(int i=0;i<8;i++) wr32le(k_le+i*4,k_limbs[i]);
    struct ed_point lhs,ka,rhs;
    ed_scalarmult(&lhs,&base,sig+32);
    ed_scalarmult(&ka,&a_pt,k_le);
    ed_add(&rhs,&r_pt,&ka);
    u8 lhs_enc[32],rhs_enc[32];
    ed_encode(lhs_enc,&lhs);
    ed_encode(rhs_enc,&rhs);
    return mem_cmp(lhs_enc,rhs_enc,32)==0?0:-1;
}

/* ---------------- ECDSA P-256 verify ---------------- */
static const u32 p256_p[8]={0xffffffff,0xffffffff,0xffffffff,0x00000000,
                            0x00000000,0x00000000,0x00000001,0xffffffff};
static const u32 p256_n[8]={0xfc632551,0xf3b9cac2,0xa7179e84,0xbce6faad,
                            0xffffffff,0xffffffff,0x00000000,0xffffffff};
static const u32 p256_gx[8]={0xd898c296,0xf4a13945,0x2deb33a0,0x77037d81,
                             0x63a440f2,0xf8bce6e5,0xe12c4247,0x6b17d1f2};
static const u32 p256_gy[8]={0x37bf51f5,0xcbb64068,0x6b315ece,0x2bce3357,
                             0x7c0f9e16,0x8ee7eb4a,0xfe1a7f9b,0x4fe342e2};
static const u32 p256_b[8]={0x27d2604b,0x3bce3c3e,0xcc53b0f6,0x651d06b0,
                            0x769886bc,0xb3ebbd55,0xaa3a93e7,0x5ac635d8};
typedef u32 fe256[8];
static void f256_add(fe256 out,const fe256 a,const fe256 b,const u32*mod){
    u32 tmp[8]; u64 carry=0;
    for(int i=0;i<8;i++){
        u64 cur=(u64)a[i]+b[i]+carry;
        tmp[i]=(u32)cur; carry=cur>>32;
    }
    if(carry||bn_cmp(tmp,mod,8)>=0){
        u32 t2[8]; bn_sub(t2,tmp,mod,8);
        for(int i=0;i<8;i++) out[i]=t2[i];
    } else for(int i=0;i<8;i++) out[i]=tmp[i];
}
static void f256_sub(fe256 out,const fe256 a,const fe256 b,const u32*mod){
    if(bn_cmp(a,b,8)>=0) bn_sub(out,a,b,8);
    else {
        u32 tmp[8]; bn_add(tmp,a,mod,8); bn_sub(out,tmp,b,8);
    }
}
static void f256_mul(fe256 out,const fe256 a,const fe256 b,const u32*mod){
    bn_modmul(a,b,mod,8,out);
}
static void f256_inv(fe256 out,const fe256 a,const u32*mod){
    /* Fermat: a^(mod-2); mod is prime (p256 p and n both prime) */
    u8 expb[32],modb[32];
    bn_to_bytes(mod,8,modb,32);
    mem_copy(expb,modb,32);
    int i=31;
    while(i>=0){ if(expb[i]>=2){ expb[i]-=2; break; }
                 expb[i]=(u8)(expb[i]+254); i--; }
    bn_modexp_bytes(a,expb,32,mod,8,out);
}
struct p256_point { fe256 x,y,z; int infinity; };
static void p256_double(struct p256_point*r,const struct p256_point*p){
    if(p->infinity){ *r=*p; return; }
    fe256 xx,yy,yyyy,zz,s,m,t,x3,y3,z3,tmp,tmp2;
    f256_mul(xx,p->x,p->x,p256_p);
    f256_mul(yy,p->y,p->y,p256_p);
    f256_mul(yyyy,yy,yy,p256_p);
    f256_mul(zz,p->z,p->z,p256_p);
    /* S = 4*X*YY */
    f256_mul(s,p->x,yy,p256_p);
    f256_add(s,s,s,p256_p); f256_add(s,s,s,p256_p);
    /* M = 3*(X-ZZ)*(X+ZZ) */
    f256_sub(tmp,p->x,zz,p256_p);
    f256_add(tmp2,p->x,zz,p256_p);
    f256_mul(m,tmp,tmp2,p256_p);
    f256_add(tmp,m,m,p256_p); f256_add(m,tmp,m,p256_p);
    /* T = M^2 - 2S */
    f256_mul(t,m,m,p256_p);
    f256_add(tmp,s,s,p256_p);
    f256_sub(x3,t,tmp,p256_p);
    /* Y3 = M*(S-T) - 8*YYYY */
    f256_sub(tmp,s,x3,p256_p);
    f256_mul(y3,m,tmp,p256_p);
    f256_add(tmp,yyyy,yyyy,p256_p); f256_add(tmp,tmp,tmp,p256_p);
    f256_add(tmp,tmp,tmp,p256_p);
    f256_sub(y3,y3,tmp,p256_p);
    /* Z3 = 2*Y*Z */
    f256_mul(z3,p->y,p->z,p256_p);
    f256_add(z3,z3,z3,p256_p);
    for(int i=0;i<8;i++){ r->x[i]=x3[i]; r->y[i]=y3[i]; r->z[i]=z3[i]; }
    r->infinity=0;
    int zzero=1;
    for(int i=0;i<8;i++) if(z3[i]) zzero=0;
    if(zzero) r->infinity=1;
}
static void p256_add(struct p256_point*r,const struct p256_point*p,
                     const struct p256_point*q){
    if(p->infinity){ *r=*q; return; }
    if(q->infinity){ *r=*p; return; }
    fe256 z1z1,z2z2,u1,u2,s1,s2,h,i,j,rr,v,x3,y3,z3,tmp,tmp2;
    f256_mul(z1z1,p->z,p->z,p256_p);
    f256_mul(z2z2,q->z,q->z,p256_p);
    f256_mul(u1,p->x,z2z2,p256_p);
    f256_mul(u2,q->x,z1z1,p256_p);
    f256_mul(tmp,q->z,z2z2,p256_p);
    f256_mul(s1,p->y,tmp,p256_p);
    f256_mul(tmp,p->z,z1z1,p256_p);
    f256_mul(s2,q->y,tmp,p256_p);
    if(bn_cmp(u1,u2,8)==0){
        if(bn_cmp(s1,s2,8)!=0){ r->infinity=1; return; }
        p256_double(r,p);
        return;
    }
    f256_sub(h,u2,u1,p256_p);
    f256_add(tmp,h,h,p256_p);
    f256_mul(i,tmp,tmp,p256_p);          /* I = (2H)^2 */
    f256_mul(j,h,i,p256_p);
    f256_sub(tmp,s2,s1,p256_p);
    f256_add(rr,tmp,tmp,p256_p);         /* r = 2*(S2-S1) */
    f256_mul(v,u1,i,p256_p);
    f256_mul(x3,rr,rr,p256_p);
    f256_sub(x3,x3,j,p256_p);
    f256_add(tmp,v,v,p256_p);
    f256_sub(x3,x3,tmp,p256_p);
    f256_sub(tmp,v,x3,p256_p);
    f256_mul(y3,rr,tmp,p256_p);
    f256_mul(tmp,s1,j,p256_p);
    f256_add(tmp,tmp,tmp,p256_p);
    f256_sub(y3,y3,tmp,p256_p);
    f256_add(tmp,p->z,q->z,p256_p);
    f256_mul(tmp2,tmp,tmp,p256_p);
    f256_sub(tmp2,tmp2,z1z1,p256_p);
    f256_sub(tmp2,tmp2,z2z2,p256_p);
    f256_mul(z3,tmp2,h,p256_p);
    for(int k=0;k<8;k++){ r->x[k]=x3[k]; r->y[k]=y3[k]; r->z[k]=z3[k]; }
    r->infinity=0;
}
static NOINLINE void p256_scalar_mul(struct p256_point*r,const u8 scalar[32],
                            const struct p256_point*p){
    struct p256_point result,addend;
    result.infinity=1;
    for(int i=0;i<8;i++) result.x[i]=result.y[i]=result.z[i]=0;
    addend=*p;
    for(int bit=255;bit>=0;bit--){
        struct p256_point tmp;
        p256_double(&result,&result);
        if((scalar[(255-bit)/8]>>(bit%8))&1){
            p256_add(&tmp,&result,&addend);
            result=tmp;
        }
    }
    *r=result;
}
/* ECDSA verify: pubkey uncompressed point bytes x||y, r/s big-endian,
 * hash32 is SHA-256 of the signed data. */
static int ecdsa_p256_verify(const u8*pub_xy,const u8*r_bytes,int rlen,
                             const u8*s_bytes,int slen,const u8*hash32){
    fe256 qx,qy,r,s,e,w,u1,u2;
    bn_from_bytes(pub_xy,32,qx,8);
    bn_from_bytes(pub_xy+32,32,qy,8);
    bn_from_bytes(r_bytes,rlen,r,8);
    bn_from_bytes(s_bytes,slen,s,8);
    bn_from_bytes(hash32,32,e,8);
    if(bn_cmp(qx,p256_p,8)>=0||bn_cmp(qy,p256_p,8)>=0) return -1;
    int rzero=1,szero=1;
    for(int i=0;i<8;i++){ if(r[i]) rzero=0; if(s[i]) szero=0; }
    if(rzero||szero) return -1;
    if(bn_cmp(r,p256_n,8)>=0||bn_cmp(s,p256_n,8)>=0) return -1;
    /* on-curve check: y^2 = x^3 - 3x + b */
    {
        fe256 lhs,rhs,tmp;
        f256_mul(lhs,qy,qy,p256_p);
        f256_mul(tmp,qx,qx,p256_p);
        f256_mul(rhs,tmp,qx,p256_p);
        f256_add(tmp,qx,qx,p256_p); f256_add(tmp,tmp,qx,p256_p);
        f256_sub(rhs,rhs,tmp,p256_p);
        f256_add(rhs,rhs,p256_b,p256_p);
        if(bn_cmp(lhs,rhs,8)!=0) return -1;
    }
    if(bn_cmp(e,p256_n,8)>=0){
        fe256 tmp; bn_sub(tmp,e,p256_n,8);
        for(int i=0;i<8;i++) e[i]=tmp[i];
    }
    f256_inv(w,s,p256_n);
    f256_mul(u1,e,w,p256_n);
    f256_mul(u2,r,w,p256_n);
    u8 u1b[32],u2b[32];
    bn_to_bytes(u1,8,u1b,32);
    bn_to_bytes(u2,8,u2b,32);
    struct p256_point g,q,p1,p2,sum;
    for(int i=0;i<8;i++){
        g.x[i]=p256_gx[i]; g.y[i]=p256_gy[i]; g.z[i]=0;
        q.x[i]=qx[i]; q.y[i]=qy[i]; q.z[i]=0;
    }
    g.z[0]=1; q.z[0]=1; g.infinity=0; q.infinity=0;
    p256_scalar_mul(&p1,u1b,&g);
    p256_scalar_mul(&p2,u2b,&q);
    p256_add(&sum,&p1,&p2);
    if(sum.infinity) return -1;
    fe256 zinv,zinv2,x_aff;
    f256_inv(zinv,sum.z,p256_p);
    f256_mul(zinv2,zinv,zinv,p256_p);
    f256_mul(x_aff,sum.x,zinv2,p256_p);
    if(bn_cmp(x_aff,p256_n,8)>=0){
        fe256 tmp; bn_sub(tmp,x_aff,p256_n,8);
        for(int i=0;i<8;i++) x_aff[i]=tmp[i];
    }
    return bn_cmp(x_aff,r,8)==0?0:-1;
}
/* Validate an uncompressed P-256 point (x||y bytes) and load it as a
 * Jacobian point with z=1. Rejects out-of-range or off-curve points
 * (invalid-curve defense for ECDHE ServerKeyExchange). */
static NOINLINE int p256_point_from_bytes(struct p256_point*pt,const u8 xy[64]){
    fe256 x,y;
    bn_from_bytes(xy,32,x,8);
    bn_from_bytes(xy+32,32,y,8);
    if(bn_cmp(x,p256_p,8)>=0||bn_cmp(y,p256_p,8)>=0) return -1;
    fe256 lhs,rhs,tmp;
    f256_mul(lhs,y,y,p256_p);
    f256_mul(tmp,x,x,p256_p);
    f256_mul(rhs,tmp,x,p256_p);
    f256_add(tmp,x,x,p256_p); f256_add(tmp,tmp,x,p256_p);
    f256_sub(rhs,rhs,tmp,p256_p);
    f256_add(rhs,rhs,p256_b,p256_p);
    if(bn_cmp(lhs,rhs,8)!=0) return -1;
    for(int i=0;i<8;i++){ pt->x[i]=x[i]; pt->y[i]=y[i]; pt->z[i]=0; }
    pt->z[0]=1; pt->infinity=0;
    return 0;
}
/* Affine-encode a Jacobian point as x||y bytes. -1 if infinity. */
static NOINLINE int p256_affine_encode(const struct p256_point*pt,u8 xy[64]){
    if(pt->infinity) return -1;
    int zzero=1;
    for(int i=0;i<8;i++) if(pt->z[i]) zzero=0;
    if(zzero) return -1;
    fe256 zinv,zinv2,zinv3,x,y;
    f256_inv(zinv,pt->z,p256_p);
    f256_mul(zinv2,zinv,zinv,p256_p);
    f256_mul(zinv3,zinv2,zinv,p256_p);
    f256_mul(x,pt->x,zinv2,p256_p);
    f256_mul(y,pt->y,zinv3,p256_p);
    bn_to_bytes(x,8,xy,32);
    bn_to_bytes(y,8,xy+32,32);
    return 0;
}

/* ---------------- RNG ---------------- */
static u32 rng_state[4]={0x9e3779b9,0x243f6a88,0xb7e15162,0xdeadbeef};
static int rng_seeded;
void tls_seed(const tls_u8*data,int len){
    u8 h[32];
    struct sha256 s; sha256_init(&s);
    sha256_update(&s,data,len);
    sha256_update(&s,(const u8*)rng_state,16);
    sha256_final(&s,h);
    for(int i=0;i<4;i++) rng_state[i]=rd32le(h+i*4);
    rng_seeded=1;
}
static u32 rng_next(void){
    /* xoshiro-style mix; seeded from RDRAND/timing by the caller.
     * Not a substitute for entropy: see tls_seed callers. */
    u32 x=rng_state[0],y=rng_state[1],z=rng_state[2],w=rng_state[3];
    u32 t=x^(x<<11);
    rng_state[0]=y; rng_state[1]=z; rng_state[2]=w;
    rng_state[3]=w^(w>>19)^t^(t>>8);
    return rng_state[3];
}
static void rng_bytes(u8*out,int len){
    for(int i=0;i<len;i+=4){
        u32 v=rng_next();
        for(int j=0;j<4&&i+j<len;j++) out[i+j]=(u8)(v>>(8*j));
    }
}

/* ---------------- known-answer self tests ---------------- */
static NOINLINE int hex_eq(const u8*data,const char*hex,int len){
    for(int i=0;i<len;i++){
        int hi,lo;
        char a=hex[i*2],b=hex[i*2+1];
        hi=a<='9'?a-'0':a-'a'+10;
        lo=b<='9'?b-'0':b-'a'+10;
        if(data[i]!=((hi<<4)|lo)) return 0;
    }
    return 1;
}
static NOINLINE void hex_decode(const char*hex,u8*out,int len){
    for(int i=0;i<len;i++){
        char a=hex[i*2],b=hex[i*2+1];
        int hi=a<='9'?a-'0':a-'a'+10;
        int lo=b<='9'?b-'0':b-'a'+10;
        out[i]=(u8)((hi<<4)|lo);
    }
}
static void selftest_line(char*out,int out_max,int*pos,const char*name,int ok){
    const char*pre=ok?"  [PASS] ":"  [FAIL] ";
    for(int i=0;pre[i]&&*pos<out_max-1;i++) out[(*pos)++]=pre[i];
    for(int i=0;name[i]&&*pos<out_max-1;i++) out[(*pos)++]=name[i];
    if(*pos<out_max-1) out[(*pos)++]='\n';
    out[*pos]=0;
}
int tls_crypto_selftest(char*out,int out_max){
    int pos=0,fails=0;
    if(out_max>0) out[0]=0;
    u8 h[32];
    sha256_hash((const u8*)"abc",3,h);
    int ok=hex_eq(h,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",32);
    selftest_line(out,out_max,&pos,"SHA-256 known answer",ok); fails+=!ok;
    u8 key[20]; mem_set(key,0x0b,20);
    hmac_sha256(key,20,(const u8*)"Hi There",8,h);
    ok=hex_eq(h,"b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",32);
    selftest_line(out,out_max,&pos,"HMAC-SHA256 RFC4231",ok); fails+=!ok;
    /* ChaCha20-Poly1305 AEAD RFC8439 */
    {
        u8 k[32],nonce[12],aad[12],cipher[128],plain[128],tag[16];
        hex_decode("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",k,32);
        hex_decode("070000004041424344454647",nonce,12);
        hex_decode("50515253c0c1c2c3c4c5c6c7",aad,12);
        const char*pt="Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        int ptlen=str_len(pt);
        aead_encrypt(k,nonce,aad,12,(const u8*)pt,cipher,ptlen,tag);
        ok=hex_eq(tag,"1ae10b594f09e26a7e902ecbd0600691",16)&&
           cipher[0]==0xd3&&cipher[1]==0x1a&&cipher[2]==0x8d;
        int rc=aead_decrypt(k,nonce,aad,12,cipher,plain,ptlen,tag);
        ok=ok&&rc==0&&mem_cmp(plain,pt,ptlen)==0;
        tag[0]^=1;
        ok=ok&&aead_decrypt(k,nonce,aad,12,cipher,plain,ptlen,tag)!=0;
        selftest_line(out,out_max,&pos,"ChaCha20-Poly1305 RFC8439 + tamper reject",ok);
        fails+=!ok;
    }
    /* X25519 RFC7748 */
    {
        u8 scalar[32],base[32]={9},pub[32],bobpub[32],shared[32];
        hex_decode("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a",scalar,32);
        x25519(pub,scalar,base);
        ok=hex_eq(pub,"8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a",32);
        hex_decode("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f",bobpub,32);
        x25519(shared,scalar,bobpub);
        ok=ok&&hex_eq(shared,"4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742",32);
        selftest_line(out,out_max,&pos,"X25519 RFC7748",ok); fails+=!ok;
    }
    /* Ed25519 RFC8032 test vector 1 (empty message) + tamper reject */
    {
        u8 pub[32],sig[64];
        hex_decode("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",pub,32);
        hex_decode("e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                   "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",sig,64);
        ok=ed25519_verify(pub,(const u8*)"",0,sig)==0;
        sig[10]^=1;
        ok=ok&&ed25519_verify(pub,(const u8*)"",0,sig)!=0;
        selftest_line(out,out_max,&pos,"Ed25519 RFC8032 + tamper reject",ok);
        fails+=!ok;
    }
    /* SHA-384 known answer (FIPS 180-4 example) */
    {
        struct sha512 s; u8 h48[48];
        sha384_init(&s);
        sha512_update(&s,(const u8*)"abc",3);
        sha384_final(&s,h48);
        ok=hex_eq(h48,"cb00753f45a35e8bb5a03d699ac65007272c32ab0eded163"
                      "1a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7",48);
        selftest_line(out,out_max,&pos,"SHA-384 known answer",ok);
        fails+=!ok;
    }
    /* AES-GCM NIST SP 800-38D / McGrew-Viega test cases */
    {
        u8 k[32],nonce[12],cipher[64],plain[64],tag[16];
        mem_set(k,0,32); mem_set(nonce,0,12);
        /* case 2: AES-128, one zero block */
        mem_set(plain,0,16);
        aes_gcm_encrypt(k,16,nonce,NULL,0,plain,cipher,16,tag);
        ok=hex_eq(cipher,"0388dace60b6a392f328c2b971b2fe78",16)&&
           hex_eq(tag,"ab6e47d42cec13bdf53a67b21257bddf",16);
        /* AES-256 zero key/IV, one zero block */
        aes_gcm_encrypt(k,32,nonce,NULL,0,plain,cipher,16,tag);
        ok=ok&&hex_eq(cipher,"cea7403d4d606b6e074ec5d3baf39d18",16)&&
           hex_eq(tag,"d0d1c8a799996bf0265b98b5d48ab919",16);
        selftest_line(out,out_max,&pos,"AES-128/256-GCM NIST zero vectors",ok);
        fails+=!ok;
    }
    {
        /* case 4: AES-128, 60-byte plaintext, 20-byte AAD, plus
         * decrypt round-trip and tamper rejection */
        u8 k[16],nonce[12],aad[20],pt[60],cipher[60],plain[60],tag[16];
        hex_decode("feffe9928665731c6d6a8f9467308308",k,16);
        hex_decode("cafebabefacedbaddecaf888",nonce,12);
        hex_decode("feedfacedeadbeeffeedfacedeadbeefabaddad2",aad,20);
        hex_decode("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da"
                   "2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525"
                   "b16aedf5aa0de657ba637b39",pt,60);
        /* NIST case 4 (with AAD), tag cross-checked vs OpenSSL. */
        aes_gcm_encrypt(k,16,nonce,aad,20,pt,cipher,60,tag);
        ok=hex_eq(cipher,"42831ec2217774244b7221b784d0d49ce3aa212f2c02"
                         "a4e035c17e2329aca12e21d514b25466931c7d8f6a5aa"
                         "c84aa051ba30b396a0aac973d58e091",60)&&
           hex_eq(tag,"5bc94fbc3221a5db94fae95ae7121a47",16);
        int rc=aes_gcm_decrypt(k,16,nonce,aad,20,cipher,plain,60,tag);
        ok=ok&&rc==0&&mem_cmp(plain,pt,60)==0;
        cipher[0]^=1;
        ok=ok&&aes_gcm_decrypt(k,16,nonce,aad,20,cipher,plain,60,tag)!=0;
        selftest_line(out,out_max,&pos,
                      "AES-GCM NIST AAD + tamper reject",ok);
        fails+=!ok;
    }
    return fails;
}

/* ---------------- X.509 ---------------- */
#ifndef TLS_NO_ROOTS
#include "roots.h"
#else
struct tls_root { const char*name; const u8*der; int derlen; };
static const struct tls_root tls_roots[1];
static const int tls_root_count=0;
#endif
static int tls_date[3]={2026,1,1};
void tls_set_date(int year,int month,int day){
    tls_date[0]=year; tls_date[1]=month; tls_date[2]=day;
}
struct der { const u8*content; int len; int tag; int total; };
static int der_read(const u8*buf,int len,struct der*out){
    if(len<2) return -1;
    out->tag=buf[0];
    int pos=1;
    int lb=buf[pos++];
    int clen;
    if(lb<0x80){
        clen=lb;
    } else {
        int n=lb&0x7f;
        if(n==0||n>3||pos+n>len) return -1;
        clen=0;
        for(int i=0;i<n;i++) clen=(clen<<8)|buf[pos++];
    }
    if(pos+clen>len) return -1;
    out->content=buf+pos;
    out->len=clen;
    out->total=pos+clen;
    return 0;
}
static int oid_eq(const u8*oid,int oidlen,const u8*expect,int expectlen){
    return oidlen==expectlen&&mem_cmp(oid,expect,oidlen)==0;
}
static const u8 oid_rsa_enc[]={0x2a,0x86,0x48,0x86,0xf7,0x0d,0x01,0x01,0x01};
static const u8 oid_ec_key[]={0x2a,0x86,0x48,0xce,0x3d,0x02,0x01};
static const u8 oid_p256[]={0x2a,0x86,0x48,0xce,0x3d,0x03,0x01,0x07};
static const u8 oid_sha256_rsa[]={0x2a,0x86,0x48,0x86,0xf7,0x0d,0x01,0x01,0x0b};
static const u8 oid_ecdsa_sha256[]={0x2a,0x86,0x48,0xce,0x3d,0x04,0x03,0x02};
static const u8 oid_rsa_pss[]={0x2a,0x86,0x48,0x86,0xf7,0x0d,0x01,0x01,0x0a};
static const u8 oid_san[]={0x55,0x1d,0x11};
static const u8 oid_cn[]={0x55,0x04,0x03};

struct cert_info {
    const u8*der; int derlen;
    const u8*tbs; int tbslen;
    const u8*issuer; int issuerlen;
    const u8*subject; int subjectlen;
    int not_before[3],not_after[3];
    int key_type;               /* 1 RSA, 2 EC P-256 */
    const u8*rsa_mod; int rsa_modlen;
    const u8*rsa_exp; int rsa_explen;
    const u8*ec_point; int ec_pointlen;
    const u8*san; int sanlen;   /* GeneralNames sequence content */
    int sig_alg;                /* 1 RSA, 2 ECDSA, 3 RSA-PSS */
    const u8*sig; int siglen;
};
static int parse_time(const u8*s,int len,int tag,int out[3]){
    /* UTCTime YYMMDDHHMMSSZ or GeneralizedTime YYYYMMDDHHMMSSZ */
    if(tag==0x17){
        if(len<11) return -1;
        int yy=(s[0]-'0')*10+(s[1]-'0');
        out[0]=yy<50?2000+yy:1900+yy;
        out[1]=(s[2]-'0')*10+(s[3]-'0');
        out[2]=(s[4]-'0')*10+(s[5]-'0');
    } else if(tag==0x18){
        if(len<13) return -1;
        out[0]=(s[0]-'0')*1000+(s[1]-'0')*100+(s[2]-'0')*10+(s[3]-'0');
        out[1]=(s[4]-'0')*10+(s[5]-'0');
        out[2]=(s[6]-'0')*10+(s[7]-'0');
    } else return -1;
    if(out[1]<1||out[1]>12||out[2]<1||out[2]>31) return -1;
    return 0;
}
static int date_cmp(const int a[3],const int b[3]){
    for(int i=0;i<3;i++) if(a[i]!=b[i]) return a[i]>b[i]?1:-1;
    return 0;
}
static int cert_parse(const u8*der,int derlen,struct cert_info*ci){
    mem_set(ci,0,sizeof *ci);
    ci->der=der; ci->derlen=derlen;
    struct der cert,tbs,alg,sigv;
    if(der_read(der,derlen,&cert)!=0||cert.tag!=0x30) return -1;
    const u8*p=cert.content;
    int remain=cert.len;
    if(der_read(p,remain,&tbs)!=0||tbs.tag!=0x30) return -1;
    ci->tbs=p; ci->tbslen=tbs.total;
    p+=tbs.total; remain-=tbs.total;
    if(der_read(p,remain,&alg)!=0||alg.tag!=0x30) return -1;
    struct der algoid;
    if(der_read(alg.content,alg.len,&algoid)!=0||algoid.tag!=0x06)
        return -1;
    if(oid_eq(algoid.content,algoid.len,oid_sha256_rsa,sizeof oid_sha256_rsa))
        ci->sig_alg=1;
    else if(oid_eq(algoid.content,algoid.len,oid_ecdsa_sha256,
                   sizeof oid_ecdsa_sha256))
        ci->sig_alg=2;
    else if(oid_eq(algoid.content,algoid.len,oid_rsa_pss,sizeof oid_rsa_pss))
        ci->sig_alg=3;
    else ci->sig_alg=0;
    p+=alg.total; remain-=alg.total;
    if(der_read(p,remain,&sigv)!=0||sigv.tag!=0x03||sigv.len<1) return -1;
    ci->sig=sigv.content+1; ci->siglen=sigv.len-1;
    /* TBS fields */
    p=tbs.content; remain=tbs.len;
    struct der f;
    if(der_read(p,remain,&f)!=0) return -1;
    if(f.tag==0xa0){ p+=f.total; remain-=f.total;
                     if(der_read(p,remain,&f)!=0) return -1; }
    if(f.tag!=0x02) return -1;              /* serial */
    p+=f.total; remain-=f.total;
    if(der_read(p,remain,&f)!=0||f.tag!=0x30) return -1;  /* sig alg */
    p+=f.total; remain-=f.total;
    if(der_read(p,remain,&f)!=0||f.tag!=0x30) return -1;  /* issuer */
    ci->issuer=p; ci->issuerlen=f.total;
    p+=f.total; remain-=f.total;
    if(der_read(p,remain,&f)!=0||f.tag!=0x30) return -1;  /* validity */
    {
        struct der t1,t2;
        if(der_read(f.content,f.len,&t1)!=0) return -1;
        if(parse_time(t1.content,t1.len,t1.tag,ci->not_before)!=0)
            return -1;
        if(der_read(f.content+t1.total,f.len-t1.total,&t2)!=0) return -1;
        if(parse_time(t2.content,t2.len,t2.tag,ci->not_after)!=0)
            return -1;
    }
    p+=f.total; remain-=f.total;
    if(der_read(p,remain,&f)!=0||f.tag!=0x30) return -1;  /* subject */
    ci->subject=p; ci->subjectlen=f.total;
    p+=f.total; remain-=f.total;
    if(der_read(p,remain,&f)!=0||f.tag!=0x30) return -1;  /* SPKI */
    {
        struct der spki_alg,spki_bits,keyoid;
        if(der_read(f.content,f.len,&spki_alg)!=0) return -1;
        if(der_read(spki_alg.content,spki_alg.len,&keyoid)!=0) return -1;
        if(der_read(f.content+spki_alg.total,f.len-spki_alg.total,
                    &spki_bits)!=0||spki_bits.tag!=0x03||spki_bits.len<1)
            return -1;
        const u8*key=spki_bits.content+1;
        int keylen=spki_bits.len-1;
        if(oid_eq(keyoid.content,keyoid.len,oid_rsa_enc,sizeof oid_rsa_enc)){
            ci->key_type=1;
            struct der rsaseq,mod,exp;
            if(der_read(key,keylen,&rsaseq)!=0||rsaseq.tag!=0x30)
                return -1;
            if(der_read(rsaseq.content,rsaseq.len,&mod)!=0||mod.tag!=0x02)
                return -1;
            ci->rsa_mod=mod.content; ci->rsa_modlen=mod.len;
            while(ci->rsa_modlen>1&&ci->rsa_mod[0]==0){
                ci->rsa_mod++; ci->rsa_modlen--;
            }
            if(der_read(rsaseq.content+mod.total,rsaseq.len-mod.total,
                        &exp)!=0||exp.tag!=0x02)
                return -1;
            ci->rsa_exp=exp.content; ci->rsa_explen=exp.len;
            while(ci->rsa_explen>1&&ci->rsa_exp[0]==0){
                ci->rsa_exp++; ci->rsa_explen--;
            }
        } else if(oid_eq(keyoid.content,keyoid.len,oid_ec_key,
                         sizeof oid_ec_key)){
            struct der curve;
            if(der_read(spki_alg.content+keyoid.total,
                        spki_alg.len-keyoid.total,&curve)!=0||
               curve.tag!=0x06||
               !oid_eq(curve.content,curve.len,oid_p256,sizeof oid_p256))
                return -1;      /* only P-256 supported */
            if(keylen!=65||key[0]!=0x04) return -1;
            ci->key_type=2;
            ci->ec_point=key; ci->ec_pointlen=keylen;
        } else return -1;
    }
    p+=f.total; remain-=f.total;
    /* optional [1]/[2] unique ids, [3] extensions */
    while(remain>0){
        if(der_read(p,remain,&f)!=0) break;
        if(f.tag==0xa3){
            struct der extseq;
            if(der_read(f.content,f.len,&extseq)==0&&extseq.tag==0x30){
                const u8*ep=extseq.content;
                int eremain=extseq.len;
                while(eremain>0){
                    struct der ext,extoid,extval;
                    if(der_read(ep,eremain,&ext)!=0) break;
                    if(der_read(ext.content,ext.len,&extoid)==0&&
                       extoid.tag==0x06&&
                       oid_eq(extoid.content,extoid.len,oid_san,
                              sizeof oid_san)){
                        const u8*vp=ext.content+extoid.total;
                        int vremain=ext.len-extoid.total;
                        struct der maybe_bool;
                        if(der_read(vp,vremain,&maybe_bool)==0&&
                           maybe_bool.tag==0x01){
                            vp+=maybe_bool.total;
                            vremain-=maybe_bool.total;
                        }
                        if(der_read(vp,vremain,&extval)==0&&
                           extval.tag==0x04){
                            struct der names;
                            if(der_read(extval.content,extval.len,
                                        &names)==0&&names.tag==0x30){
                                ci->san=names.content;
                                ci->sanlen=names.len;
                            }
                        }
                    }
                    ep+=ext.total; eremain-=ext.total;
                }
            }
        }
        p+=f.total; remain-=f.total;
    }
    return 0;
}
static int hostname_match_one(const char*pattern,int patlen,const char*host){
    int hostlen=str_len(host);
    if(patlen>2&&pattern[0]=='*'&&pattern[1]=='.'){
        /* wildcard matches exactly one label */
        const char*suffix=pattern+1;
        int suffixlen=patlen-1;
        if(hostlen<=suffixlen) return 0;
        const char*host_suffix=host+(hostlen-suffixlen);
        for(int i=0;i<suffixlen;i++){
            char a=host_suffix[i],b=suffix[i];
            if(a>='A'&&a<='Z') a+=32;
            if(b>='A'&&b<='Z') b+=32;
            if(a!=b) return 0;
        }
        for(int i=0;i<hostlen-suffixlen;i++)
            if(host[i]=='.') return 0;
        return 1;
    }
    if(patlen!=hostlen) return 0;
    for(int i=0;i<patlen;i++){
        char a=host[i],b=pattern[i];
        if(a>='A'&&a<='Z') a+=32;
        if(b>='A'&&b<='Z') b+=32;
        if(a!=b) return 0;
    }
    return 1;
}
static int cert_hostname_ok(const struct cert_info*ci,const char*host){
    if(ci->san){
        const u8*p=ci->san;
        int remain=ci->sanlen;
        while(remain>0){
            struct der name;
            if(der_read(p,remain,&name)!=0) break;
            if(name.tag==0x82){         /* dNSName */
                if(hostname_match_one((const char*)name.content,name.len,
                                      host))
                    return 1;
            }
            if(name.tag==0x87){         /* iPAddress: 4-byte IPv4 */
                if(name.len==4){
                    char ip[16]; int pos=0;
                    for(int i=0;i<4;i++){
                        int v=name.content[i];
                        if(v>=100) ip[pos++]='0'+v/100;
                        if(v>=10) ip[pos++]='0'+(v/10)%10;
                        ip[pos++]='0'+v%10;
                        if(i<3) ip[pos++]='.';
                    }
                    ip[pos]=0;
                    if(str_len(host)==pos&&mem_cmp(host,ip,pos)==0)
                        return 1;
                }
            }
            p+=name.total; remain-=name.total;
        }
        return 0;
    }
    /* CN fallback: scan subject RDNs */
    const u8*p=ci->subject;
    struct der subj;
    if(der_read(p,ci->subjectlen,&subj)!=0) return 0;
    p=subj.content;
    int remain=subj.len;
    while(remain>0){
        struct der rdn,atv,oid,val;
        if(der_read(p,remain,&rdn)!=0) break;
        if(der_read(rdn.content,rdn.len,&atv)==0&&
           der_read(atv.content,atv.len,&oid)==0&&
           oid_eq(oid.content,oid.len,oid_cn,sizeof oid_cn)&&
           der_read(atv.content+oid.total,atv.len-oid.total,&val)==0){
            return hostname_match_one((const char*)val.content,val.len,host);
        }
        p+=rdn.total; remain-=rdn.total;
    }
    return 0;
}
static int cert_signature_verify(const struct cert_info*cert,
                                 const struct cert_info*issuer){
    u8 hash[32];
    sha256_hash(cert->tbs,cert->tbslen,hash);
    if(cert->sig_alg==1&&issuer->key_type==1){
        return rsa_pkcs1_sha256_verify(issuer->rsa_mod,issuer->rsa_modlen,
                                       issuer->rsa_exp,issuer->rsa_explen,
                                       cert->sig,cert->siglen,hash);
    }
    if(cert->sig_alg==3&&issuer->key_type==1){
        return rsa_pss_sha256_verify(issuer->rsa_mod,issuer->rsa_modlen,
                                     issuer->rsa_exp,issuer->rsa_explen,
                                     cert->sig,cert->siglen,hash);
    }
    if(cert->sig_alg==2&&issuer->key_type==2){
        struct der seq,r,s;
        if(der_read(cert->sig,cert->siglen,&seq)!=0||seq.tag!=0x30)
            return -1;
        if(der_read(seq.content,seq.len,&r)!=0||r.tag!=0x02) return -1;
        if(der_read(seq.content+r.total,seq.len-r.total,&s)!=0||
           s.tag!=0x02)
            return -1;
        return ecdsa_p256_verify(issuer->ec_point+1,
                                 r.content,r.len,s.content,s.len,hash);
    }
    return -1;
}
static void set_err(char*err,int err_max,const char*msg){
    if(!err||err_max<1) return;
    int i=0;
    while(msg[i]&&i<err_max-1){ err[i]=msg[i]; i++; }
    err[i]=0;
}
/* Validate chain: certs[0] leaf, rest intermediates.
 * Returns TLS_OK trusted, TLS_ERR_UNTRUSTED unknown root,
 * TLS_ERR_CERT invalid. */
static int cert_chain_validate(struct cert_info*certs,int count,
                               const char*host,char*err,int err_max){
    if(count<1){ set_err(err,err_max,"no certificate"); return TLS_ERR_CERT; }
    for(int i=0;i<count;i++){
        if(date_cmp(tls_date,certs[i].not_before)<0){
            set_err(err,err_max,"certificate not yet valid");
            return TLS_ERR_CERT;
        }
        if(date_cmp(tls_date,certs[i].not_after)>0){
            set_err(err,err_max,"certificate expired");
            return TLS_ERR_CERT;
        }
    }
    if(!cert_hostname_ok(&certs[0],host)){
        set_err(err,err_max,"certificate hostname mismatch");
        return TLS_ERR_CERT;
    }
    for(int i=0;i<count;i++){
        /* find issuer among provided certs */
        int issuer_idx=-1;
        for(int j=0;j<count;j++){
            if(certs[i].issuerlen==certs[j].subjectlen&&
               mem_cmp(certs[i].issuer,certs[j].subject,
                       certs[i].issuerlen)==0){
                issuer_idx=j; break;
            }
        }
        if(issuer_idx>=0&&issuer_idx!=i){
            if(cert_signature_verify(&certs[i],&certs[issuer_idx])!=0){
                set_err(err,err_max,"certificate signature invalid");
                return TLS_ERR_CERT;
            }
            continue;
        }
        /* issuer is a root (or self-signed): check built-in store */
        int trusted=0;
        for(int r=0;r<tls_root_count;r++){
            struct cert_info root;
            if(cert_parse(tls_roots[r].der,tls_roots[r].derlen,&root)!=0)
                continue;
            if(certs[i].issuerlen==root.subjectlen&&
               mem_cmp(certs[i].issuer,root.subject,
                       certs[i].issuerlen)==0){
                if(cert_signature_verify(&certs[i],&root)==0)
                    trusted=1;
                break;
            }
        }
        if(trusted){
            if(i==count-1||issuer_idx==i) return TLS_OK;
            continue;
        }
        if(issuer_idx==i){
            /* self-signed: verify own signature, then untrusted */
            if(cert_signature_verify(&certs[i],&certs[i])!=0){
                set_err(err,err_max,"self-signed certificate signature invalid");
                return TLS_ERR_CERT;
            }
        }
        set_err(err,err_max,"certificate chain root not in trust store");
        return TLS_ERR_UNTRUSTED;
    }
    return TLS_OK;
}

/* ---------------- TLS client (1.3 + 1.2) ---------------- */
#define TLS_MAX_RECORD 18432
#define TLS_MAX_FLIGHT 49152
static struct {
    struct tls_transport*t;
    u8 client_key[32],client_iv[12];
    u8 server_key[32],server_iv[12];
    u64 client_seq,server_seq;
    u8 plain[TLS_MAX_RECORD];
    int plain_len,plain_pos;
    int established,eof;
    int version;                /* 0x0304, 0x0303, or 0 = none yet */
    int key_len;                /* TLS 1.2 AES key length: 16 or 32;
                                 * client_iv/server_iv then hold the
                                 * 4-byte implicit GCM IV in [0..4) */
} tls_state;
int tls_negotiated_version(void){ return tls_state.version; }
static u8 tls_record_buf[TLS_MAX_RECORD];
static u8 tls_flight[TLS_MAX_FLIGHT];
static struct cert_info tls_certs[4];   /* shared by 1.2/1.3 paths */

static int transport_read_exact(struct tls_transport*t,u8*buf,int len,
                                int timeout_ticks){
    int done=0;
    while(done<len){
        int n=t->recv(t->ctx,buf+done,len-done,timeout_ticks);
        if(n<=0) return -1;
        done+=n;
    }
    return 0;
}
static int transport_write_all(struct tls_transport*t,const u8*buf,int len){
    int done=0;
    while(done<len){
        int n=t->send(t->ctx,buf+done,len-done);
        if(n<=0) return -1;
        done+=n;
    }
    return 0;
}
static void record_nonce(const u8 iv[12],u64 seq,u8 nonce[12]){
    mem_copy(nonce,iv,12);
    for(int i=0;i<8;i++) nonce[11-i]^=(u8)(seq>>(8*i));
}
static NOINLINE int send_record_plain(struct tls_transport*t,int type,
                             const u8*data,int len){
    u8 header[5];
    header[0]=(u8)type; header[1]=0x03; header[2]=0x03;
    header[3]=(u8)(len>>8); header[4]=(u8)len;
    if(transport_write_all(t,header,5)!=0) return -1;
    return transport_write_all(t,data,len);
}
static int send_record_encrypted(int inner_type,const u8*data,int len){
    static u8 inner[TLS_MAX_RECORD];
    static u8 cipher[TLS_MAX_RECORD];
    if(tls_state.version==0x0303){
        /* TLS 1.2 AES-GCM record (RFC 5288): explicit nonce is the
         * 64-bit sequence number; AAD = seq || type || version ||
         * plaintext length. inner_type is the real record type. */
        if(len+8+16>TLS_MAX_RECORD) return -1;
        int total=8+len+16;
        u8 header[5]={(u8)inner_type,0x03,0x03,
                      (u8)(total>>8),(u8)total};
        u8 nonce[12],aad[13],tag[16];
        mem_copy(nonce,tls_state.client_iv,4);
        wr64be(nonce+4,tls_state.client_seq);
        mem_copy(cipher,nonce+4,8);     /* explicit nonce */
        wr64be(aad,tls_state.client_seq);
        aad[8]=(u8)inner_type; aad[9]=0x03; aad[10]=0x03;
        aad[11]=(u8)(len>>8); aad[12]=(u8)len;
        aes_gcm_encrypt(tls_state.client_key,tls_state.key_len,nonce,
                        aad,13,data,cipher+8,len,tag);
        mem_copy(cipher+8+len,tag,16);
        tls_state.client_seq++;
        if(transport_write_all(tls_state.t,header,5)!=0) return -1;
        return transport_write_all(tls_state.t,cipher,total);
    }
    if(len+1+16>TLS_MAX_RECORD) return -1;
    mem_copy(inner,data,len);
    inner[len]=(u8)inner_type;
    int total=len+1+16;
    u8 header[5]={23,0x03,0x03,(u8)(total>>8),(u8)total};
    u8 nonce[12],tag[16];
    record_nonce(tls_state.client_iv,tls_state.client_seq,nonce);
    aead_encrypt(tls_state.client_key,nonce,header,5,inner,cipher,len+1,tag);
    mem_copy(cipher+len+1,tag,16);
    tls_state.client_seq++;
    if(transport_write_all(tls_state.t,header,5)!=0) return -1;
    return transport_write_all(tls_state.t,cipher,total);
}
/* Read one record. For encrypted records returns inner type and fills
 * tls_state.plain. For plaintext returns record type, data in plain. */
static int read_record(struct tls_transport*t,int encrypted,
                       const u8 key[32],const u8 iv[12],u64*seq,
                       int timeout_ticks){
    u8 header[5];
    if(transport_read_exact(t,header,5,timeout_ticks)!=0) return -1;
    int len=(header[3]<<8)|header[4];
    if(len<0||len>TLS_MAX_RECORD-5) return -2;
    if(transport_read_exact(t,tls_record_buf,len,timeout_ticks)!=0)
        return -1;
    if(!encrypted||header[0]==20){
        mem_copy(tls_state.plain,tls_record_buf,len);
        tls_state.plain_len=len;
        tls_state.plain_pos=0;
        return header[0];
    }
    if(header[0]!=23||len<17) return -2;
    u8 nonce[12];
    record_nonce(iv,*seq,nonce);
    int plainlen=len-16;
    if(aead_decrypt(key,nonce,header,5,tls_record_buf,tls_state.plain,
                    plainlen,tls_record_buf+plainlen)!=0)
        return -3;
    (*seq)++;
    /* strip padding zeros, last nonzero byte is inner type */
    while(plainlen>0&&tls_state.plain[plainlen-1]==0) plainlen--;
    if(plainlen<1) return -2;
    int inner_type=tls_state.plain[plainlen-1];
    tls_state.plain_len=plainlen-1;
    tls_state.plain_pos=0;
    return inner_type;
}
/* Read one TLS 1.2 record using tls_state server keys. Encrypted
 * records (alert/handshake/appdata) are AES-GCM decrypted into
 * tls_state.plain and the record type returned. Plaintext
 * ChangeCipherSpec and 2-byte plaintext alerts are returned as-is
 * without consuming a sequence number (handshake phase / peer
 * close_notify). Returns type, -1 transport, -2 protocol, -3 AEAD. */
static int read_record_gcm(int timeout_ticks){
    u8 header[5];
    if(transport_read_exact(tls_state.t,header,5,timeout_ticks)!=0)
        return -1;
    int len=(header[3]<<8)|header[4];
    if(len>TLS_MAX_RECORD-5) return -2;
    if(header[1]!=0x03||header[2]<0x01||header[2]>0x03) return -2;
    if(transport_read_exact(tls_state.t,tls_record_buf,len,
                            timeout_ticks)!=0)
        return -1;
    if(header[0]==20||(header[0]==21&&len==2)){
        mem_copy(tls_state.plain,tls_record_buf,len);
        tls_state.plain_len=len;
        tls_state.plain_pos=0;
        return header[0];
    }
    if(header[0]!=21&&header[0]!=22&&header[0]!=23) return -2;
    if(len<8+16) return -2;
    int plainlen=len-8-16;
    u8 nonce[12],aad[13];
    mem_copy(nonce,tls_state.server_iv,4);
    mem_copy(nonce+4,tls_record_buf,8); /* explicit nonce */
    wr64be(aad,tls_state.server_seq);
    mem_copy(aad+8,header,5);
    aad[11]=(u8)(plainlen>>8); aad[12]=(u8)plainlen;
    if(aes_gcm_decrypt(tls_state.server_key,tls_state.key_len,nonce,
                       aad,13,tls_record_buf+8,tls_state.plain,plainlen,
                       tls_record_buf+8+plainlen)!=0)
        return -3;
    tls_state.server_seq++;
    tls_state.plain_len=plainlen;
    tls_state.plain_pos=0;
    return header[0];
}
static void transcript_hash(struct sha256*ctx,u8 out[32]){
    struct sha256 copy=*ctx;
    sha256_final(&copy,out);
}
static void traffic_keys(const u8*secret,u8 key[32],u8 iv[12]){
    hkdf_expand_label(secret,"key",NULL,0,key,32);
    hkdf_expand_label(secret,"iv",NULL,0,iv,12);
}
static NOINLINE int build_client_hello(const char*host,
                                       const u8 random32[32],
                                       const u8 session_id[32],
                                       const u8 pubkey[32],u8*out){
    /* Static templates keep this lean; only randoms, SNI host and the
     * x25519 key share vary. Suites: TLS1.3 ChaCha, then TLS 1.2
     * ECDHE-{RSA,ECDSA}-AES{128-GCM-SHA256,256-GCM-SHA384}. */
    static const u8 after_sid[]={
        0,10, 0x13,0x03, 0xc0,0x2f, 0xc0,0x2b, 0xc0,0x30, 0xc0,0x2c,
        1,0};                           /* suites + null compression */
    static const u8 ext_tail[]={
        0,43,0,5, 4, 3,4, 3,3,         /* supported_versions 1.3,1.2 */
        0,10,0,6, 0,4, 0,29, 0,23,     /* groups x25519,secp256r1 */
        0,11,0,2, 1,0,                  /* ec_point_formats uncompressed */
        0,13,0,8, 0,6, 8,4, 4,3, 4,1,  /* sigalgs: pss256,ecdsa256,rsa256 */
        0,51,0,38, 0,36, 0,29, 0,32};  /* key_share header, x25519 */
    static const u8 alpn[]={0,16,0,11, 0,9,8,
                            'h','t','t','p','/','1','.','1'};
    int hostlen=str_len(host);
    if(hostlen<1||hostlen>512) return -1;
    int pos=0;
    out[pos++]=1;                       /* ClientHello */
    int len_pos=pos; pos+=3;
    out[pos++]=0x03; out[pos++]=0x03;
    mem_copy(out+pos,random32,32); pos+=32;
    out[pos++]=32;
    mem_copy(out+pos,session_id,32); pos+=32;
    mem_copy(out+pos,after_sid,sizeof after_sid);
    pos+=sizeof after_sid;
    int ext_len_pos=pos; pos+=2;
    int ext_start=pos;
    /* server_name */
    int sn_len=2+1+2+hostlen;
    out[pos++]=0; out[pos++]=0;
    out[pos++]=(u8)(sn_len>>8); out[pos++]=(u8)sn_len;
    out[pos++]=(u8)((sn_len-2)>>8); out[pos++]=(u8)(sn_len-2);
    out[pos++]=0;
    out[pos++]=(u8)(hostlen>>8); out[pos++]=(u8)hostlen;
    mem_copy(out+pos,host,hostlen); pos+=hostlen;
    mem_copy(out+pos,ext_tail,sizeof ext_tail);
    pos+=sizeof ext_tail;
    mem_copy(out+pos,pubkey,32); pos+=32;
    mem_copy(out+pos,alpn,sizeof alpn); pos+=sizeof alpn;
    int ext_len=pos-ext_start;
    out[ext_len_pos]=(u8)(ext_len>>8); out[ext_len_pos+1]=(u8)ext_len;
    int body_len=pos-4;
    out[len_pos]=(u8)(body_len>>16);
    out[len_pos+1]=(u8)(body_len>>8);
    out[len_pos+2]=(u8)body_len;
    return pos;
}
static NOINLINE void fingerprint_hex(const u8*der,int derlen,char out[65]){
    u8 h[32];
    sha256_hash(der,derlen,h);
    static const char*hexd="0123456789abcdef";
    for(int i=0;i<32;i++){
        out[i*2]=hexd[h[i]>>4];
        out[i*2+1]=hexd[h[i]&15];
    }
    out[64]=0;
}
static void transcript384_hash(struct sha512*ctx,u8 out[48]){
    struct sha512 copy=*ctx;
    sha384_final(&copy,out);
}
/* Leaf fingerprint + chain validation + explicit pin rescue, shared
 * by TLS 1.3 and 1.2 so semantics stay identical. */
static NOINLINE int cert_validate_pinned(struct cert_info*certs,int count,
                                         const char*host,
                                         const char*pin_hex,
                                         char*fingerprint_out,
                                         char*err,int err_max){
    char fp[65];
    fingerprint_hex(certs[0].der,certs[0].derlen,fp);
    if(fingerprint_out) mem_copy(fingerprint_out,fp,65);
    int vrc=cert_chain_validate(certs,count,host,err,err_max);
    if(vrc==TLS_ERR_UNTRUSTED&&pin_hex&&str_len(pin_hex)==64&&
       mem_cmp(pin_hex,fp,64)==0){
        vrc=TLS_OK;                     /* explicit user pin */
        set_err(err,err_max,"");
    }
    return vrc;
}
static NOINLINE void transcript12_update(struct sha256*tr256,
                                         struct sha512*tr384,
                                         const u8*msg,int len){
    sha256_update(tr256,msg,len);
    sha512_update(tr384,msg,len);
}
static NOINLINE void finished12_vd(int use384,const u8 master[48],
                                   const char*label,
                                   struct sha256*tr256,
                                   struct sha512*tr384,u8 out[12]){
    u8 th[48];
    if(use384) transcript384_hash(tr384,th);
    else transcript_hash(tr256,th);
    prf12(use384,master,48,label,th,use384?48:32,out,12);
}
/* TLS 1.2 handshake continuation. ClientHello+ServerHello are already
 * in both transcripts (cipher decides which hash the Finished PRF
 * uses); init_flight_len bytes of already-read server flight (e.g.
 * Certificate coalesced into the ServerHello record) sit in
 * tls_flight. Certificate validation/pin/fingerprint semantics are
 * identical to the TLS 1.3 path. ECDHE secp256r1/x25519 +
 * AES-GCM only. */
static NOINLINE int tls12_handshake(struct tls_transport*t,const char*host,
                           const char*pin_hex,char*fingerprint_out,
                           char*err,int err_max,
                           const u8 client_random[32],
                           const u8 server_random[32],int cipher,
                           struct sha256*tr256,struct sha512*tr384,
                           int init_flight_len){
    int use384=(cipher==0xc030||cipher==0xc02c);
    int key_len=use384?32:16;
    int want_rsa=(cipher==0xc02f||cipher==0xc030);
    struct cert_info*certs=tls_certs;
    int cert_count=0,saw_cert=0,saw_ske=0,saw_cert_req=0,ske_group=0;
    struct p256_point server_pt;
    u8 server_x_pub[32];                /* x25519 ECDHE (group 29) */
    int flight_len=init_flight_len,flight_pos=0,done=0;
    while(!done){
        if(flight_len-flight_pos>=4){
            const u8*msg=tls_flight+flight_pos;
            int bodylen=(msg[1]<<16)|(msg[2]<<8)|msg[3];
            if(bodylen>TLS_MAX_FLIGHT-4){
                set_err(err,err_max,"handshake message too large");
                return TLS_ERR_PROTOCOL;
            }
            if(flight_len-flight_pos>=4+bodylen){
                const u8*body=msg+4;
                if(msg[0]==11){         /* Certificate */
                    if(saw_cert||bodylen<3) return TLS_ERR_PROTOCOL;
                    int listlen=(body[0]<<16)|(body[1]<<8)|body[2];
                    if(3+listlen>bodylen) return TLS_ERR_PROTOCOL;
                    int pos=3,list_end=3+listlen;
                    while(pos+3<=list_end&&cert_count<4){
                        int certlen=(body[pos]<<16)|(body[pos+1]<<8)|
                                    body[pos+2];
                        pos+=3;
                        if(pos+certlen>list_end) return TLS_ERR_PROTOCOL;
                        if(cert_parse(body+pos,certlen,
                                      &certs[cert_count])!=0){
                            set_err(err,err_max,
                                    "certificate parse failed");
                            return TLS_ERR_CERT;
                        }
                        cert_count++;
                        pos+=certlen;
                    }
                    if(cert_count<1){
                        set_err(err,err_max,"server sent no certificate");
                        return TLS_ERR_CERT;
                    }
                    saw_cert=1;
                    int vrc=cert_validate_pinned(certs,cert_count,host,
                                                 pin_hex,fingerprint_out,
                                                 err,err_max);
                    if(vrc!=TLS_OK) return vrc;
                    if(want_rsa&&certs[0].key_type!=1){
                        set_err(err,err_max,
                                "cipher/cert key mismatch");
                        return TLS_ERR_CERT;
                    }
                    if(!want_rsa&&certs[0].key_type!=2){
                        set_err(err,err_max,
                                "cipher/cert key mismatch");
                        return TLS_ERR_CERT;
                    }
                } else if(msg[0]==12){  /* ServerKeyExchange */
                    if(!saw_cert||saw_ske||bodylen<4)
                        return TLS_ERR_PROTOCOL;
                    int group=(body[1]<<8)|body[2];
                    if(body[0]!=3||(group!=23&&group!=29)){
                        set_err(err,err_max,
                                "unsupported ECDHE group");
                        return TLS_ERR_PROTOCOL;
                    }
                    int pointlen=body[3];
                    int want_pointlen=group==23?65:32;
                    if(pointlen!=want_pointlen||
                       bodylen<4+pointlen+4||
                       (group==23&&body[4]!=0x04)){
                        set_err(err,err_max,"bad ECDHE public point");
                        return TLS_ERR_PROTOCOL;
                    }
                    int params_len=4+pointlen;
                    int sigalg=(body[params_len]<<8)|body[params_len+1];
                    int siglen=(body[params_len+2]<<8)|body[params_len+3];
                    if(params_len+4+siglen!=bodylen)
                        return TLS_ERR_PROTOCOL;
                    const u8*sig=body+params_len+4;
                    if(group==23){
                        if(p256_point_from_bytes(&server_pt,body+5)!=0){
                            set_err(err,err_max,
                                    "ECDHE point off curve");
                            return TLS_ERR_CRYPTO;
                        }
                    } else {
                        mem_copy(server_x_pub,body+4,32);
                    }
                    ske_group=group;
                    /* signed: client_random||server_random||params */
                    struct sha256 hs; u8 hash[32];
                    sha256_init(&hs);
                    sha256_update(&hs,client_random,32);
                    sha256_update(&hs,server_random,32);
                    sha256_update(&hs,body,params_len);
                    sha256_final(&hs,hash);
                    int vrc=-1;
                    if(sigalg==0x0401&&certs[0].key_type==1){
                        vrc=rsa_pkcs1_sha256_verify(
                            certs[0].rsa_mod,certs[0].rsa_modlen,
                            certs[0].rsa_exp,certs[0].rsa_explen,
                            sig,siglen,hash);
                    } else if(sigalg==0x0804&&certs[0].key_type==1){
                        /* OpenSSL selects RSA-PSS for TLS 1.2 SKE
                         * when offered (it is, for TLS 1.3). */
                        vrc=rsa_pss_sha256_verify(
                            certs[0].rsa_mod,certs[0].rsa_modlen,
                            certs[0].rsa_exp,certs[0].rsa_explen,
                            sig,siglen,hash);
                    } else if(sigalg==0x0403&&certs[0].key_type==2){
                        struct der seq,r,s;
                        if(der_read(sig,siglen,&seq)==0&&seq.tag==0x30&&
                           der_read(seq.content,seq.len,&r)==0&&
                           r.tag==0x02&&
                           der_read(seq.content+r.total,seq.len-r.total,
                                    &s)==0&&s.tag==0x02)
                            vrc=ecdsa_p256_verify(certs[0].ec_point+1,
                                                  r.content,r.len,
                                                  s.content,s.len,hash);
                    }
                    if(vrc!=0){
                        set_err(err,err_max,
                                "SKE signature invalid");
                        return TLS_ERR_CERT;
                    }
                    saw_ske=1;
                } else if(msg[0]==13){  /* CertificateRequest */
                    saw_cert_req=1;     /* answered with empty cert */
                } else if(msg[0]==14){  /* ServerHelloDone */
                    if(!saw_cert||!saw_ske||bodylen!=0){
                        set_err(err,err_max,
                                "early ServerHelloDone");
                        return TLS_ERR_PROTOCOL;
                    }
                    done=1;
                } else {
                    set_err(err,err_max,
                            "unexpected handshake message");
                    return TLS_ERR_PROTOCOL;
                }
                transcript12_update(tr256,tr384,msg,bodylen+4);
                flight_pos+=bodylen+4;
                continue;
            }
        }
        int type=read_record(t,0,NULL,NULL,NULL,1500);
        if(type==21){
            set_err(err,err_max,"TLS alert during handshake");
            return TLS_ERR_PROTOCOL;
        }
        if(type!=22){
            set_err(err,err_max,"expected server flight");
            return type<0?TLS_ERR_TRANSPORT:TLS_ERR_PROTOCOL;
        }
        if(tls_state.plain_len>TLS_MAX_FLIGHT-flight_len){
            set_err(err,err_max,"server flight too large");
            return TLS_ERR_PROTOCOL;
        }
        mem_copy(tls_flight+flight_len,tls_state.plain,
                 tls_state.plain_len);
        flight_len+=tls_state.plain_len;
    }
    if(flight_pos!=flight_len){
        set_err(err,err_max,"trailing handshake data");
        return TLS_ERR_PROTOCOL;
    }
    /* ephemeral ECDHE key pair + shared secret (premaster = X coord
     * for secp256r1, X25519 output for group 29) */
    u8 priv[32],pub_point[65],shared_xy[64];
    int pub_point_len;
    if(ske_group==29){
        static const u8 basepoint[32]={9};
        rng_bytes(priv,32);
        x25519(pub_point,priv,basepoint);
        x25519(shared_xy,priv,server_x_pub);
        pub_point_len=32;
    } else {
        u8 pub_xy[64];
        int have_priv=0;
        for(int attempt=0;attempt<16&&!have_priv;attempt++){
            fe256 k; int nonzero=0;
            rng_bytes(priv,32);
            bn_from_bytes(priv,32,k,8);
            for(int i=0;i<8;i++) if(k[i]) nonzero=1;
            have_priv=nonzero&&bn_cmp(k,p256_n,8)<0;
        }
        if(!have_priv) return TLS_ERR_CRYPTO;
        struct p256_point g,pub_pt,shared_pt;
        for(int i=0;i<8;i++){
            g.x[i]=p256_gx[i]; g.y[i]=p256_gy[i]; g.z[i]=0;
        }
        g.z[0]=1; g.infinity=0;
        p256_scalar_mul(&pub_pt,priv,&g);
        p256_scalar_mul(&shared_pt,priv,&server_pt);
        if(p256_affine_encode(&pub_pt,pub_xy)!=0||
           p256_affine_encode(&shared_pt,shared_xy)!=0){
            set_err(err,err_max,
                    "ECDHE shared secret invalid");
            return TLS_ERR_CRYPTO;
        }
        pub_point[0]=0x04;
        mem_copy(pub_point+1,pub_xy,64);
        pub_point_len=65;
    }
    int premaster_zero=1;
    for(int i=0;i<32;i++) if(shared_xy[i]) premaster_zero=0;
    if(premaster_zero) return TLS_ERR_CRYPTO;
    /* master secret + key block (RFC 5246 6.3, 8.1) */
    u8 seed[64],master[48],kb[72];
    mem_copy(seed,client_random,32);
    mem_copy(seed+32,server_random,32);
    prf12(use384,shared_xy,32,"master secret",seed,64,master,48);
    mem_copy(seed,server_random,32);
    mem_copy(seed+32,client_random,32);
    int kb_len=2*key_len+8;             /* keys + 4-byte implicit IVs */
    prf12(use384,master,48,"key expansion",seed,64,kb,kb_len);
    mem_set(tls_state.client_key,0,32);
    mem_set(tls_state.server_key,0,32);
    mem_set(tls_state.client_iv,0,12);
    mem_set(tls_state.server_iv,0,12);
    mem_copy(tls_state.client_key,kb,key_len);
    mem_copy(tls_state.server_key,kb+key_len,key_len);
    mem_copy(tls_state.client_iv,kb+2*key_len,4);
    mem_copy(tls_state.server_iv,kb+2*key_len+4,4);
    tls_state.key_len=key_len;
    tls_state.client_seq=0;
    tls_state.server_seq=0;
    /* client flight: [empty Certificate] ClientKeyExchange, CCS,
     * encrypted Finished */
    if(saw_cert_req){
        static const u8 empty_cert[7]={11,0,0,3,0,0,0};
        transcript12_update(tr256,tr384,empty_cert,7);
        if(send_record_plain(t,22,empty_cert,7)!=0)
            return TLS_ERR_TRANSPORT;
    }
    u8 cke[4+1+65];
    int cke_len=4+1+pub_point_len;
    cke[0]=16; cke[1]=0; cke[2]=0; cke[3]=(u8)(1+pub_point_len);
    cke[4]=(u8)pub_point_len;
    mem_copy(cke+5,pub_point,pub_point_len);
    transcript12_update(tr256,tr384,cke,cke_len);
    if(send_record_plain(t,22,cke,cke_len)!=0)
        return TLS_ERR_TRANSPORT;
    u8 verify_data[12];
    finished12_vd(use384,master,"client finished",tr256,tr384,
                  verify_data);
    u8 finished_msg[16];
    finished_msg[0]=20; finished_msg[1]=0; finished_msg[2]=0;
    finished_msg[3]=12;
    mem_copy(finished_msg+4,verify_data,12);
    transcript12_update(tr256,tr384,finished_msg,16);
    u8 ccs=1;
    if(send_record_plain(t,20,&ccs,1)!=0) return TLS_ERR_TRANSPORT;
    if(send_record_encrypted(22,finished_msg,16)!=0)
        return TLS_ERR_TRANSPORT;
    /* server ChangeCipherSpec + encrypted Finished (may be split or
     * coalesced with a session ticket, which we ignore) */
    int saw_ccs=0,fin_len=0;
    u8 fin[16];
    while(fin_len<16){
        int type=read_record_gcm(1500);
        if(type==20){
            if(saw_ccs||fin_len>0||tls_state.plain_len!=1||
               tls_state.plain[0]!=1){
                set_err(err,err_max,"bad ChangeCipherSpec");
                return TLS_ERR_PROTOCOL;
            }
            saw_ccs=1;
            continue;
        }
        if(type==21){
            set_err(err,err_max,"TLS alert during handshake");
            return TLS_ERR_PROTOCOL;
        }
        if(type<0){
            set_err(err,err_max,"failed reading server Finished");
            return TLS_ERR_PROTOCOL;
        }
        if(!saw_ccs||type!=22){
            set_err(err,err_max,"Finished before CCS");
            return TLS_ERR_PROTOCOL;
        }
        int take=16-fin_len;
        if(take>tls_state.plain_len) take=tls_state.plain_len;
        mem_copy(fin+fin_len,tls_state.plain,take);
        fin_len+=take;
    }
    if(fin[0]!=20||fin[1]!=0||fin[2]!=0||fin[3]!=12)
        return TLS_ERR_PROTOCOL;
    finished12_vd(use384,master,"server finished",tr256,tr384,
                  verify_data);
    u8 diff=0;
    for(int i=0;i<12;i++) diff|=(u8)(verify_data[i]^fin[4+i]);
    mem_set(priv,0,32);
    mem_set(shared_xy,0,64);
    mem_set(master,0,48);
    mem_set(kb,0,sizeof kb);
    if(diff){
        set_err(err,err_max,"server Finished verification failed");
        return TLS_ERR_CRYPTO;
    }
    tls_state.plain_len=0;
    tls_state.plain_pos=0;
    tls_state.established=1;
    tls_state.eof=0;
    return TLS_OK;
}
int tls_connect(struct tls_transport*t,const char*host,const char*pin_hex,
                char*fingerprint_out,char*err,int err_max){
    mem_set(&tls_state,0,sizeof tls_state);
    tls_state.t=t;
    if(fingerprint_out) fingerprint_out[0]=0;
    u8 private_key[32],pubkey[32],random32[32],session_id[32];
    static const u8 basepoint[32]={9};
    rng_bytes(private_key,32);
    rng_bytes(random32,32);
    rng_bytes(session_id,32);
    x25519(pubkey,private_key,basepoint);
    static u8 hello[1024];
    int hello_len=build_client_hello(host,random32,session_id,pubkey,hello);
    if(hello_len<0){
        set_err(err,err_max,"hostname too long");
        return TLS_ERR_PROTOCOL;
    }
    struct sha256 transcript;
    struct sha512 transcript384;        /* TLS 1.2 SHA384 suites */
    sha256_init(&transcript);
    sha384_init(&transcript384);
    sha256_update(&transcript,hello,hello_len);
    sha512_update(&transcript384,hello,hello_len);
    if(send_record_plain(t,22,hello,hello_len)!=0){
        set_err(err,err_max,"failed to send ClientHello");
        return TLS_ERR_TRANSPORT;
    }
    /* ServerHello: accumulate handshake bytes in tls_flight so a
     * ServerHello split across records, or a TLS 1.2 flight coalesced
     * into the ServerHello record, both work. Bytes after the
     * ServerHello message are handed to the TLS 1.2 branch. */
    u8 server_pub[32],server_random[32];
    int got_sh=0,sh_cipher=0,sh_flight_len=0,sh_bodylen=0;
    while(!got_sh){
        if(sh_flight_len>=4){
            if(tls_flight[0]!=2){
                set_err(err,err_max,"expected ServerHello");
                return TLS_ERR_PROTOCOL;
            }
            sh_bodylen=(tls_flight[1]<<16)|(tls_flight[2]<<8)|
                       tls_flight[3];
            if(sh_bodylen>TLS_MAX_FLIGHT-4){
                set_err(err,err_max,"ServerHello too large");
                return TLS_ERR_PROTOCOL;
            }
            if(sh_flight_len>=4+sh_bodylen) break;
        }
        int type=read_record(t,0,NULL,NULL,NULL,1500);
        if(type<0){
            set_err(err,err_max,"no ServerHello from peer");
            return TLS_ERR_TRANSPORT;
        }
        if(type==21){
            set_err(err,err_max,"TLS alert during handshake");
            return TLS_ERR_PROTOCOL;
        }
        if(type!=22) continue;          /* compat ChangeCipherSpec */
        if(tls_state.plain_len>TLS_MAX_FLIGHT-sh_flight_len){
            set_err(err,err_max,"ServerHello too large");
            return TLS_ERR_PROTOCOL;
        }
        mem_copy(tls_flight+sh_flight_len,tls_state.plain,
                 tls_state.plain_len);
        sh_flight_len+=tls_state.plain_len;
    }
    {
        const u8*msg=tls_flight;
        int bodylen=sh_bodylen;
        sha256_update(&transcript,msg,bodylen+4);
        sha512_update(&transcript384,msg,bodylen+4);
        const u8*p=msg+4;
        const u8*end=msg+4+bodylen;
        if(p+2+32+1>end) return TLS_ERR_PROTOCOL;
        int legacy_version=(p[0]<<8)|p[1]; p+=2;
        if(legacy_version!=0x0303){
            /* rejects TLS <1.2 (and anything else unexpected) */
            set_err(err,err_max,"unsupported TLS version");
            return TLS_ERR_PROTOCOL;
        }
        mem_copy(server_random,p,32); p+=32;
        int sidlen=*p++;
        if(sidlen>32||p+sidlen+2+1>end) return TLS_ERR_PROTOCOL;
        p+=sidlen;
        sh_cipher=(p[0]<<8)|p[1]; p+=2;
        if(*p++!=0){
            set_err(err,err_max,"compression not supported");
            return TLS_ERR_PROTOCOL;
        }
        int ext_version=0,found_key=0;
        if(p<end){
            if(p+2>end) return TLS_ERR_PROTOCOL;
            int extlen=(p[0]<<8)|p[1]; p+=2;
            const u8*ext_end=p+extlen;
            if(ext_end>end) return TLS_ERR_PROTOCOL;
            while(p+4<=ext_end){
                int etype=(p[0]<<8)|p[1];
                int elen=(p[2]<<8)|p[3];
                p+=4;
                if(p+elen>ext_end) return TLS_ERR_PROTOCOL;
                if(etype==43){          /* supported_versions */
                    if(elen!=2) return TLS_ERR_PROTOCOL;
                    ext_version=(p[0]<<8)|p[1];
                } else if(etype==51&&elen>=4){  /* key_share (1.3) */
                    int group=(p[0]<<8)|p[1];
                    int klen=(p[2]<<8)|p[3];
                    if(group==29&&klen==32&&elen>=4+32){
                        mem_copy(server_pub,p+4,32);
                        found_key=1;
                    } else found_key=-1;
                }
                p+=elen;
            }
            if(p!=ext_end) return TLS_ERR_PROTOCOL;
        }
        if(ext_version==0x0304){
            tls_state.version=0x0304;
            static const u8 hrr_magic[32]={
                0xcf,0x21,0xad,0x74,0xe5,0x9a,0x61,0x11,0xbe,0x1d,0x8c,
                0x02,0x1e,0x65,0xb8,0x91,0xc2,0xa2,0x11,0x16,0x7a,0xbb,
                0x8c,0x5e,0x07,0x9e,0x09,0xe2,0xc8,0xa8,0x33,0x9c};
            if(mem_cmp(server_random,hrr_magic,32)==0){
                set_err(err,err_max,"HelloRetryRequest not supported");
                return TLS_ERR_PROTOCOL;
            }
            if(sh_cipher!=0x1303){
                set_err(err,err_max,
                        "unsupported cipher suite");
                return TLS_ERR_PROTOCOL;
            }
            if(found_key!=1){
                set_err(err,err_max,
                        "bad key share");
                return TLS_ERR_PROTOCOL;
            }
        } else if(ext_version==0||ext_version==0x0303){
            /* No supported_versions (or explicit 1.2): TLS 1.2 branch.
             * Only the four ECDHE+AES-GCM suites we offered; anything
             * else (CBC, RSA key exchange, ...) is rejected. The
             * RFC 8446 downgrade sentinel is deliberately not treated
             * as fatal: negotiating 1.2 with a 1.3-capable server is
             * the supported fallback here, <1.2 is rejected above. */
            if(sh_cipher!=0xc02f&&sh_cipher!=0xc02b&&
               sh_cipher!=0xc030&&sh_cipher!=0xc02c){
                set_err(err,err_max,
                        "unsupported cipher suite");
                return TLS_ERR_PROTOCOL;
            }
            tls_state.version=0x0303;
            int leftover=sh_flight_len-(bodylen+4);
            if(leftover>0)
                mem_copy(tls_flight,tls_flight+bodylen+4,leftover);
            return tls12_handshake(t,host,pin_hex,fingerprint_out,err,
                                   err_max,random32,server_random,
                                   sh_cipher,&transcript,&transcript384,
                                   leftover);
        } else {
            set_err(err,err_max,"unsupported TLS version");
            return TLS_ERR_PROTOCOL;
        }
        got_sh=1;
    }
    if(!got_sh) return TLS_ERR_PROTOCOL;
    /* key schedule */
    u8 shared[32];
    x25519(shared,private_key,server_pub);
    int shared_zero=1;
    for(int i=0;i<32;i++) if(shared[i]) shared_zero=0;
    if(shared_zero){
        set_err(err,err_max,"X25519 shared secret is zero");
        return TLS_ERR_CRYPTO;
    }
    u8 zeros[32]={0};
    u8 early_secret[32],derived[32],handshake_secret[32];
    u8 empty_hash[32];
    sha256_hash((const u8*)"",0,empty_hash);
    hkdf_extract(NULL,0,zeros,32,early_secret);
    derive_secret(early_secret,"derived",empty_hash,derived);
    hkdf_extract(derived,32,shared,32,handshake_secret);
    u8 th[32];
    transcript_hash(&transcript,th);
    u8 client_hs_secret[32],server_hs_secret[32];
    derive_secret(handshake_secret,"c hs traffic",th,client_hs_secret);
    derive_secret(handshake_secret,"s hs traffic",th,server_hs_secret);
    u8 hs_client_key[32],hs_client_iv[12],hs_server_key[32],hs_server_iv[12];
    traffic_keys(client_hs_secret,hs_client_key,hs_client_iv);
    traffic_keys(server_hs_secret,hs_server_key,hs_server_iv);
    /* server flight */
    struct cert_info*certs=tls_certs;
    int cert_count=0;
    int saw_cert=0,saw_verify=0,saw_finished=0;
    int flight_len=0,flight_pos=0;
    u64 server_hs_seq=0;
    while(!saw_finished){
        if(flight_pos>=flight_len){
            int type=read_record(t,1,hs_server_key,hs_server_iv,
                                 &server_hs_seq,1500);
            if(type==20) continue;      /* ChangeCipherSpec compat */
            if(type<0){
                set_err(err,err_max,"failed reading server flight");
                return TLS_ERR_PROTOCOL;
            }
            if(type!=22){
                set_err(err,err_max,"unexpected record in server flight");
                return TLS_ERR_PROTOCOL;
            }
            if(tls_state.plain_len>TLS_MAX_FLIGHT-flight_len){
                set_err(err,err_max,"server flight too large");
                return TLS_ERR_PROTOCOL;
            }
            mem_copy(tls_flight+flight_len,tls_state.plain,
                     tls_state.plain_len);
            flight_len+=tls_state.plain_len;
            continue;
        }
        if(flight_len-flight_pos<4){
            /* need more bytes */
            int type=read_record(t,1,hs_server_key,hs_server_iv,
                                 &server_hs_seq,1500);
            if(type!=22||type<0){
                set_err(err,err_max,"truncated handshake message");
                return TLS_ERR_PROTOCOL;
            }
            if(tls_state.plain_len>TLS_MAX_FLIGHT-flight_len)
                return TLS_ERR_PROTOCOL;
            mem_copy(tls_flight+flight_len,tls_state.plain,
                     tls_state.plain_len);
            flight_len+=tls_state.plain_len;
            continue;
        }
        const u8*msg=tls_flight+flight_pos;
        int msg_type=msg[0];
        int bodylen=(msg[1]<<16)|(msg[2]<<8)|msg[3];
        if(bodylen+4>flight_len-flight_pos){
            int type=read_record(t,1,hs_server_key,hs_server_iv,
                                 &server_hs_seq,1500);
            if(type!=22||type<0){
                set_err(err,err_max,"truncated handshake message");
                return TLS_ERR_PROTOCOL;
            }
            if(tls_state.plain_len>TLS_MAX_FLIGHT-flight_len)
                return TLS_ERR_PROTOCOL;
            mem_copy(tls_flight+flight_len,tls_state.plain,
                     tls_state.plain_len);
            flight_len+=tls_state.plain_len;
            continue;
        }
        const u8*body=msg+4;
        if(msg_type==8){
            /* EncryptedExtensions: nothing required */
        } else if(msg_type==11){
            if(bodylen<4) return TLS_ERR_PROTOCOL;
            int pos=0;
            int ctxlen=body[pos++];
            pos+=ctxlen;
            if(pos+3>bodylen) return TLS_ERR_PROTOCOL;
            int listlen=(body[pos]<<16)|(body[pos+1]<<8)|body[pos+2];
            pos+=3;
            int list_end=pos+listlen;
            if(list_end>bodylen) return TLS_ERR_PROTOCOL;
            while(pos+3<=list_end&&cert_count<4){
                int certlen=(body[pos]<<16)|(body[pos+1]<<8)|body[pos+2];
                pos+=3;
                if(pos+certlen+2>list_end) return TLS_ERR_PROTOCOL;
                if(cert_parse(body+pos,certlen,&certs[cert_count])!=0){
                    set_err(err,err_max,"certificate parse failed");
                    return TLS_ERR_CERT;
                }
                cert_count++;
                pos+=certlen;
                int extlen=(body[pos]<<8)|body[pos+1];
                pos+=2+extlen;
            }
            if(cert_count<1){
                set_err(err,err_max,"server sent no certificate");
                return TLS_ERR_CERT;
            }
            saw_cert=1;
            int vrc=cert_validate_pinned(certs,cert_count,host,pin_hex,
                                         fingerprint_out,err,err_max);
            if(vrc!=TLS_OK) return vrc;
        } else if(msg_type==15){
            if(!saw_cert||bodylen<4) return TLS_ERR_PROTOCOL;
            int sigalg=(body[0]<<8)|body[1];
            int siglen=(body[2]<<8)|body[3];
            if(4+siglen>bodylen) return TLS_ERR_PROTOCOL;
            const u8*sig=body+4;
            /* signed content: 64 spaces + context + 0x00 + transcript */
            u8 content[64+33+1+32];
            mem_set(content,' ',64);
            const char*ctx="TLS 1.3, server CertificateVerify";
            mem_copy(content+64,ctx,33);
            content[64+33]=0;
            transcript_hash(&transcript,content+64+34);
            u8 hash[32];
            sha256_hash(content,sizeof content,hash);
            int vrc=-1;
            if(sigalg==0x0804&&certs[0].key_type==1){
                vrc=rsa_pss_sha256_verify(certs[0].rsa_mod,
                                          certs[0].rsa_modlen,
                                          certs[0].rsa_exp,
                                          certs[0].rsa_explen,
                                          sig,siglen,hash);
            } else if(sigalg==0x0403&&certs[0].key_type==2){
                struct der seq,r,s;
                if(der_read(sig,siglen,&seq)==0&&seq.tag==0x30&&
                   der_read(seq.content,seq.len,&r)==0&&
                   der_read(seq.content+r.total,seq.len-r.total,&s)==0){
                    vrc=ecdsa_p256_verify(certs[0].ec_point+1,
                                          r.content,r.len,
                                          s.content,s.len,hash);
                }
            } else if(sigalg==0x0401&&certs[0].key_type==1){
                vrc=rsa_pkcs1_sha256_verify(certs[0].rsa_mod,
                                            certs[0].rsa_modlen,
                                            certs[0].rsa_exp,
                                            certs[0].rsa_explen,
                                            sig,siglen,hash);
            }
            if(vrc!=0){
                set_err(err,err_max,"CertificateVerify signature invalid");
                return TLS_ERR_CERT;
            }
            saw_verify=1;
        } else if(msg_type==20){
            if(!saw_cert||!saw_verify){
                set_err(err,err_max,"Finished before certificate verify");
                return TLS_ERR_PROTOCOL;
            }
            if(bodylen!=32) return TLS_ERR_PROTOCOL;
            u8 finished_key[32],expect[32];
            hkdf_expand_label(server_hs_secret,"finished",NULL,0,
                              finished_key,32);
            transcript_hash(&transcript,th);
            hmac_sha256(finished_key,32,th,32,expect);
            u8 diff=0;
            for(int i=0;i<32;i++) diff|=expect[i]^body[i];
            if(diff){
                set_err(err,err_max,"server Finished verification failed");
                return TLS_ERR_CRYPTO;
            }
            saw_finished=1;
        } else {
            set_err(err,err_max,"unexpected handshake message");
            return TLS_ERR_PROTOCOL;
        }
        sha256_update(&transcript,msg,bodylen+4);
        flight_pos+=bodylen+4;
    }
    /* application keys */
    derive_secret(handshake_secret,"derived",empty_hash,derived);
    u8 master_secret[32];
    hkdf_extract(derived,32,zeros,32,master_secret);
    transcript_hash(&transcript,th);
    u8 client_app_secret[32],server_app_secret[32];
    derive_secret(master_secret,"c ap traffic",th,client_app_secret);
    derive_secret(master_secret,"s ap traffic",th,server_app_secret);
    traffic_keys(server_app_secret,tls_state.server_key,tls_state.server_iv);
    tls_state.server_seq=0;
    /* client Finished under handshake keys */
    mem_copy(tls_state.client_key,hs_client_key,32);
    mem_copy(tls_state.client_iv,hs_client_iv,12);
    tls_state.client_seq=0;
    u8 finished_key[32],verify_data[32];
    hkdf_expand_label(client_hs_secret,"finished",NULL,0,finished_key,32);
    hmac_sha256(finished_key,32,th,32,verify_data);
    u8 finished_msg[36];
    finished_msg[0]=20;
    finished_msg[1]=0; finished_msg[2]=0; finished_msg[3]=32;
    mem_copy(finished_msg+4,verify_data,32);
    if(send_record_encrypted(22,finished_msg,36)!=0){
        set_err(err,err_max,"failed to send client Finished");
        return TLS_ERR_TRANSPORT;
    }
    traffic_keys(client_app_secret,tls_state.client_key,tls_state.client_iv);
    tls_state.client_seq=0;
    tls_state.plain_len=0;
    tls_state.plain_pos=0;
    tls_state.established=1;
    tls_state.eof=0;
    return TLS_OK;
}
int tls_write(const tls_u8*data,int len){
    if(!tls_state.established) return -1;
    int done=0;
    while(done<len){
        int chunk=len-done;
        if(chunk>16384) chunk=16384;
        if(send_record_encrypted(23,data+done,chunk)!=0) return -1;
        done+=chunk;
    }
    return done;
}
int tls_read(tls_u8*buf,int max,int timeout_ticks){
    if(!tls_state.established) return -1;
    for(;;){
        if(tls_state.plain_pos<tls_state.plain_len){
            int avail=tls_state.plain_len-tls_state.plain_pos;
            int take=avail>max?max:avail;
            mem_copy(buf,tls_state.plain+tls_state.plain_pos,take);
            tls_state.plain_pos+=take;
            return take;
        }
        if(tls_state.eof) return 0;
        int type=tls_state.version==0x0303
            ?read_record_gcm(timeout_ticks)
            :read_record(tls_state.t,1,tls_state.server_key,
                         tls_state.server_iv,&tls_state.server_seq,
                         timeout_ticks);
        if(type<0){
            tls_state.eof=1;
            return tls_state.plain_len>0?0:-1;
        }
        if(type==23) continue;
        if(type==21){
            tls_state.eof=1;
            return 0;                   /* close_notify / alert */
        }
        if(type==22){
            if(tls_state.version==0x0303){
                /* Renegotiation (HelloRequest) not supported:
                 * treat as graceful EOF, never renegotiate. */
                tls_state.eof=1;
                tls_state.plain_len=0;
                tls_state.plain_pos=0;
                return 0;
            }
            /* TLS 1.3 NewSessionTicket etc. */
            tls_state.plain_len=0;
            tls_state.plain_pos=0;
            continue;
        }
        if(type==20){                   /* stray ChangeCipherSpec */
            tls_state.eof=1;
            return 0;
        }
        tls_state.eof=1;
        return -1;
    }
}
void tls_close(void){
    if(tls_state.established){
        u8 alert[2]={1,0};              /* close_notify */
        send_record_encrypted(21,alert,2);
    }
    tls_state.established=0;
}
