#ifndef NOEMA_TLS_H
#define NOEMA_TLS_H
/* TLS 1.3 + TLS 1.2 (ECDHE+AES-GCM only) client + crypto, from
 * scratch. Transport-agnostic so the same
 * code runs in the kernel (capability-gated sockets) and in a host test
 * harness (POSIX sockets) against a real TLS peer. */
typedef unsigned char tls_u8;
typedef unsigned int tls_u32;
typedef unsigned long long tls_u64;

struct tls_transport {
    int (*send)(void*ctx,const tls_u8*data,int len);   /* bytes or <0 */
    int (*recv)(void*ctx,tls_u8*buf,int max,int timeout_ticks);
    void*ctx;
};
/* result codes */
#define TLS_OK 0
#define TLS_ERR_TRANSPORT -1
#define TLS_ERR_PROTOCOL -2
#define TLS_ERR_CERT -3          /* invalid/expired/hostname/signature */
#define TLS_ERR_UNTRUSTED -4     /* chain root unknown; fingerprint set */
#define TLS_ERR_CRYPTO -5

void tls_seed(const tls_u8*data,int len);
void tls_set_date(int year,int month,int day);
/* pin_hex: expected leaf SHA-256 fingerprint (64 hex) or NULL.
 * fingerprint_out receives the leaf fingerprint hex (65 bytes). */
int tls_connect(struct tls_transport*t,const char*host,const char*pin_hex,
                char*fingerprint_out,char*err,int err_max);
int tls_write(const tls_u8*data,int len);
int tls_read(tls_u8*buf,int max,int timeout_ticks); /* >0, 0 EOF, <0 */
void tls_close(void);
/* Negotiated version of the current/last connection: 0x0304 (TLS 1.3),
 * 0x0303 (TLS 1.2), or 0 if no ServerHello has been accepted yet.
 * Retained after tls_close() until the next tls_connect(). */
int tls_negotiated_version(void);
/* known-answer self tests; returns failure count, appends lines to out */
int tls_crypto_selftest(char*out,int out_max);
/* SHA-256 streaming (model-pack download/install verification). */
struct sha256_ctx { tls_u32 h[8]; tls_u64 len; tls_u8 buf[64]; int buflen; };
void noema_sha256_init(struct sha256_ctx*s);
void noema_sha256_update(struct sha256_ctx*s,const tls_u8*data,int len);
void noema_sha256_final(struct sha256_ctx*s,tls_u8 out[32]);
/* Ed25519 signature verification (signed updates). 0 valid, -1 invalid. */
int ed25519_verify(const tls_u8 pub[32],const tls_u8*msg,int msg_len,
                   const tls_u8 sig[64]);
#endif
