/* Host test harness for the Noema TLS client (1.3 + 1.2): connects
 * to a local openssl s_server over a POSIX socket, prints the
 * negotiated version + leaf fingerprint, does an HTTP GET, and
 * prints the response. Modeled on tools/fuzz_driver.c.
 *
 * Build: gcc -O1 -g -Wall -Wextra -DTLS_HOST_TEST -Ikernel \
 *          tools/test_tls12_host.c -o /tmp/test_tls12_host
 * Usage: test_tls12_host selftest
 *        test_tls12_host <port> <host> <pin_hex|-> [path]
 *          e.g. test_tls12_host 18443 localhost c88c80...2975
 *        (host is used for SNI/hostname check; TCP goes to 127.0.0.1)
 * Exit:  0 = selftest passed / TLS connected and HTTP response read
 *        1 = selftest failures / connect or HTTP failure
 *        2 = usage error
 * Server examples:
 *   openssl s_server -accept 18443 -cert tools/test_tls_cert.pem \
 *     -key tools/test_tls_key.pem -tls1_2 \
 *     -cipher ECDHE-RSA-AES128-GCM-SHA256 -www -naccept 1
 *   openssl s_server -accept 18443 -cert tools/test_tls_cert.pem \
 *     -key tools/test_tls_key.pem -tls1_3 \
 *     -ciphersuites TLS_CHACHA20_POLY1305_SHA256 -www -naccept 1 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include "tls.c"

static int sock_send(void *ctx, const unsigned char *data, int len) {
    int fd = *(int *)ctx;
    ssize_t n = send(fd, data, (size_t)len, 0);
    return n < 0 ? -1 : (int)n;
}
static int sock_recv(void *ctx, unsigned char *buf, int max, int timeout) {
    int fd = *(int *)ctx;
    (void)timeout;                      /* SO_RCVTIMEO set in main */
    ssize_t n = recv(fd, buf, (size_t)max, 0);
    return n < 0 ? -1 : (int)n;         /* 0 = peer closed */
}

static void seed_rng(void) {
    unsigned char seed[32];
    FILE *f = fopen("/dev/urandom", "rb");
    if (f) {
        if (fread(seed, 1, sizeof seed, f) != sizeof seed)
            memset(seed, 0xa5, sizeof seed);
        fclose(f);
    } else {
        memset(seed, 0xa5, sizeof seed);
    }
    /* mix in time/pid so repeated runs differ even without urandom */
    long t = (long)time(NULL) ^ ((long)getpid() << 16);
    memcpy(seed, &t, sizeof t);
    tls_seed(seed, sizeof seed);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "selftest") == 0) {
        static char out[4096];
        int fails = tls_crypto_selftest(out, sizeof out);
        printf("%s", out);
        printf("selftest: %d failure(s)\n", fails);
        return fails ? 1 : 0;
    }
    if (argc != 4 && argc != 5) {
        fprintf(stderr,
                "usage: %s selftest | <port> <host> <pin_hex|-> [path]\n",
                argv[0]);
        return 2;
    }
    const char *path = argc == 5 ? argv[4] : "/";
    int port = atoi(argv[1]);
    const char *host = argv[2];
    const char *pin = strcmp(argv[3], "-") == 0 ? NULL : argv[3];

    seed_rng();
    time_t now = time(NULL);
    struct tm *tm = gmtime(&now);
    if (tm) tls_set_date(tm->tm_year + 1900, tm->tm_mon + 1, tm->tm_mday);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return 1; }
    struct timeval tv = { 10, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof addr);
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    addr.sin_addr.s_addr = htonl(0x7f000001);   /* 127.0.0.1 */
    if (connect(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
        perror("connect");
        return 1;
    }

    struct tls_transport transport = { sock_send, sock_recv, &fd };
    char fingerprint[65] = {0}, err[256] = {0};
    int rc = tls_connect(&transport, host, pin, fingerprint, err,
                         sizeof err);
    printf("tls_connect rc=%d err=\"%s\"\n", rc, err);
    printf("negotiated_version=0x%04x\n", tls_negotiated_version());
    printf("leaf_fingerprint=%s\n", fingerprint);
    if (rc != TLS_OK) {
        close(fd);
        return 1;
    }

    char req[512];
    int reqlen = snprintf(req, sizeof req,
                          "GET %s HTTP/1.0\r\nHost: %s\r\n"
                          "Connection: close\r\n\r\n", path, host);
    if (tls_write((const tls_u8 *)req, reqlen) < 0) {
        printf("tls_write failed\n");
        tls_close();
        close(fd);
        return 1;
    }
    static char resp[262144];
    int total = 0;
    for (;;) {
        if (total >= (int)sizeof resp - 1) break;
        int n = tls_read((tls_u8 *)resp + total,
                         (int)sizeof resp - 1 - total, 1500);
        if (n <= 0) break;
        total += n;
    }
    resp[total] = 0;
    printf("http_response_bytes=%d\n", total);
    printf("--- response head ---\n%.600s\n--- end head ---\n", resp);
    tls_close();
    close(fd);
    if (total <= 0 || strncmp(resp, "HTTP/", 5) != 0) {
        printf("FAIL: no HTTP response\n");
        return 1;
    }
    printf("OK\n");
    return 0;
}
