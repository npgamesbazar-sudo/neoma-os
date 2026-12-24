/* Host fuzz driver: feeds mutated bytes into the TLS client parser
 * (as a hostile server flight) and mutated Ed25519 inputs into the
 * verifier. Success = process survives all iterations; parsers must
 * fail closed with error codes, never crash or hang.
 * Build: gcc -O1 -g -fsanitize=address,undefined -DTLS_HOST_TEST \
 *          -Ikernel tools/fuzz_driver.c -o /tmp/fuzz_driver
 * Run:   /tmp/fuzz_driver <iterations> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tls.c"

static unsigned long long fuzz_rng = 0x9E3779B97F4A7C15ULL;
static unsigned int rnd(void) {
    fuzz_rng ^= fuzz_rng << 13;
    fuzz_rng ^= fuzz_rng >> 7;
    fuzz_rng ^= fuzz_rng << 17;
    return (unsigned int)(fuzz_rng >> 32);
}

struct feed { const unsigned char *data; int len; int pos; };
static int feed_send(void *ctx, const unsigned char *data, int len) {
    (void)ctx; (void)data; return len;
}
static int feed_recv(void *ctx, unsigned char *buf, int max, int timeout) {
    struct feed *f = ctx;
    (void)timeout;
    if (f->pos >= f->len) return 0;
    int n = f->len - f->pos;
    if (n > max) n = max;
    /* deliver in small pieces to exercise reassembly */
    if (n > 37) n = 37;
    memcpy(buf, f->data + f->pos, n);
    f->pos += n;
    return n;
}

int main(int argc, char **argv) {
    int iterations = argc > 1 ? atoi(argv[1]) : 2000;
    unsigned char seed[32];
    for (int i = 0; i < 32; i++) seed[i] = (unsigned char)rnd();
    tls_seed(seed, 32);
    tls_set_date(2026, 12, 24);

    /* A structurally plausible ServerHello record to mutate. */
    unsigned char flight[512];
    memset(flight, 0, sizeof flight);
    flight[0] = 22; flight[1] = 3; flight[2] = 3;
    flight[3] = 0; flight[4] = 90;          /* record len */
    flight[5] = 2;                          /* ServerHello */
    flight[8] = 86;                         /* handshake len */
    flight[9] = 3; flight[10] = 3;          /* legacy version */
    int p = 9 + 2 + 32;
    flight[p++] = 32; p += 32;              /* session id echo */
    flight[p++] = 0x13; flight[p++] = 0x03; /* ChaCha suite */
    flight[p++] = 0;                        /* compression */
    flight[p++] = 0; flight[p++] = 46;      /* extensions len */
    flight[p++] = 0; flight[p++] = 43;      /* supported_versions */
    flight[p++] = 0; flight[p++] = 2;
    flight[p++] = 3; flight[p++] = 4;
    flight[p++] = 0; flight[p++] = 51;      /* key_share */
    flight[p++] = 0; flight[p++] = 36;
    flight[p++] = 0; flight[p++] = 29;      /* x25519 */
    flight[p++] = 0; flight[p++] = 32;
    for (int i = 0; i < 32; i++) flight[p++] = (unsigned char)rnd();

    int tls_rejected = 0, ed_rejected = 0;
    for (int it = 0; it < iterations; it++) {
        unsigned char mutated[512];
        memcpy(mutated, flight, sizeof flight);
        int len = 95;
        int mutations = 1 + rnd() % 24;
        for (int m = 0; m < mutations; m++) {
            int pos = rnd() % sizeof mutated;
            mutated[pos] = (unsigned char)rnd();
        }
        if (rnd() % 3 == 0) len = rnd() % sizeof mutated;
        struct feed f = { mutated, len, 0 };
        struct tls_transport t = { feed_send, feed_recv, &f };
        char fp[65], err[128];
        int rc = tls_connect(&t, "example.com", NULL, fp, err, sizeof err);
        if (rc != 0) tls_rejected++;
        else { /* a mutated flight must never complete a handshake */
            printf("FAIL: mutated flight accepted at iter %d\n", it);
            return 1;
        }
        if (it % 10 != 0) continue;  /* Ed25519 verify is affine-expensive */
        /* Ed25519: random pub/sig/msg must reject (valid forgery
         * probability is negligible; a pass here means a bug). */
        unsigned char pub[32], sig[64], msg[64];
        for (int i = 0; i < 32; i++) pub[i] = (unsigned char)rnd();
        for (int i = 0; i < 64; i++) sig[i] = (unsigned char)rnd();
        for (int i = 0; i < 64; i++) msg[i] = (unsigned char)rnd();
        sig[63] &= 0x1F;    /* keep S plausibly canonical sometimes */
        if (ed25519_verify(pub, msg, 64, sig) != 0) ed_rejected++;
        else {
            printf("FAIL: random Ed25519 signature accepted iter %d\n", it);
            return 1;
        }
    }
    printf("fuzz: %d iterations, TLS flights rejected %d, "
           "Ed25519 forgeries rejected %d, zero crashes\n",
           iterations, tls_rejected, ed_rejected);
    return 0;
}
