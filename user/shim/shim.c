/* Freestanding libc shim for the Noema v1.5 renderer cell.
 *
 * Everything QuickJS core needs that is not libm (libm.c): string/memory,
 * a free-list malloc arena over the demand region, snprintf family,
 * stdio routed to SYS_WRITE, time from SYS_TICKS, errno, ctype, setjmp,
 * 64-bit division / float-conversion helpers the i386 compiler emits.
 *
 * No writable globals: code pages are read-only. Mutable state lives in
 * the first demand page (host test: a static struct). See shim.h.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <ctype.h>
#include <errno.h>
#include <time.h>
#include <sys/time.h>
#include <setjmp.h>
#include <signal.h>
#include "shim.h"
#ifndef RENDERER_HOST_TEST
#include "syscall.h" /* kernel/syscall.h via -Ikernel */
#endif

/* ---------------- platform ---------------- */
#ifdef RENDERER_HOST_TEST
/* Host smoke build: declare the few host syscalls we use directly so the
 * shim headers never have to coexist with host libc headers. */
long write(int fd, const void *buf, unsigned long n);
long read(int fd, void *buf, unsigned long n);
void _exit(int code) __attribute__((noreturn));
struct host_timespec { long tv_sec; long tv_nsec; };
/* NOTE: cannot call libc clock_gettime by name here: this file defines
   clock_gettime() itself (the shim), so the symbol resolves locally and
   would recurse through now_ms(). Use the raw syscall (x86-64 host). */
struct host_pollfd { int fd; short events; short revents; };
int poll(struct host_pollfd *fds, unsigned long nfds, int timeout_ms);

int noema_plat_ticks(void)
{
    struct host_timespec ts;
    long ret;
    __asm__ volatile("syscall" : "=a"(ret)
                     : "a"(228L) /* SYS_clock_gettime */,
                       "D"(1L) /* CLOCK_MONOTONIC */, "S"(&ts)
                     : "rcx", "r11", "memory");
    (void)ret;
    return (int)(ts.tv_sec * 100 + ts.tv_nsec / 10000000L);
}
void noema_plat_sleep(int ticks)
{
    if (ticks > 0)
        poll(NULL, 0, ticks * 10);
}
void noema_plat_write(const char *buf, size_t len)
{
    while (len) {
        long n = write(1, buf, len);
        if (n <= 0)
            return;
        buf += n;
        len -= (size_t)n;
    }
}
void noema_plat_exit(int code) { _exit(code); }
int noema_plat_ipc_send(int dst_pid, const char *buf, int len)
{
    (void)dst_pid;
    noema_plat_write("IPC> ", 5);
    /* Escape embedded newlines so one IPC message stays one host line. */
    for (int i = 0; i < len; i++) {
        if (buf[i] == '\n')
            noema_plat_write("\\n", 2);
        else
            noema_plat_write(buf + i, 1);
    }
    noema_plat_write("\n", 1);
    return 0;
}
int noema_plat_ipc_recv(char *buf, int max, int timeout_ticks)
{
    /* Line protocol on stdin; literal \n in a line becomes a newline in
     * the message (for FETCHRESP bodies). EOF yields one STOP. */
    int n = 0;
    while (n < max - 1) {
        struct host_pollfd pfd;
        pfd.fd = 0; pfd.events = 1 /*POLLIN*/; pfd.revents = 0;
        int timeout_ms = (n == 0) ? timeout_ticks * 10 : 1000;
        if (poll(&pfd, 1, timeout_ms) <= 0)
            return n ? n : 0;
        char c;
        long r = read(0, &c, 1);
        if (r <= 0) { /* EOF */
            if (n)
                break;
            const char *stop = "STOP";
            int i = 0;
            while (stop[i] && i < max - 1) { buf[i] = stop[i]; i++; }
            buf[i] = 0;
            return i;
        }
        if (c == '\n')
            break;
        if (c == '\\' && n < max - 2) {
            /* peek: only \n is an escape, anything else is literal */
            struct host_pollfd p2;
            p2.fd = 0; p2.events = 1; p2.revents = 0;
            if (poll(&p2, 1, 0) > 0) {
                char c2;
                if (read(0, &c2, 1) == 1) {
                    if (c2 == 'n') { buf[n++] = '\n'; continue; }
                    buf[n++] = c;
                    if (c2 == '\n') break;
                    buf[n++] = c2;
                    continue;
                }
            }
        }
        buf[n++] = c;
    }
    buf[n] = 0;
    return n;
}
#else /* cell */
static int sys3(int num, int a, int b, int c)
{
    int ret;
    __asm__ volatile("int $0x80" : "=a"(ret) : "a"(num), "b"(a), "c"(b), "d"(c)
                     : "memory");
    return ret;
}
int noema_plat_ticks(void) { return sys3(SYS_TICKS, 0, 0, 0); }
void noema_plat_sleep(int ticks) { sys3(SYS_SLEEP, ticks, 0, 0); }
void noema_plat_write(const char *buf, size_t len)
{
    sys3(SYS_WRITE, (int)(uintptr_t)buf, (int)len, 0);
}
void noema_plat_exit(int code)
{
    sys3(SYS_EXIT, code, 0, 0);
    for (;;) { }
}
int noema_plat_ipc_send(int dst_pid, const char *buf, int len)
{
    return sys3(SYS_IPC_SEND, dst_pid, (int)(uintptr_t)buf, len);
}
int noema_plat_ipc_recv(char *buf, int max, int timeout_ticks)
{
    return sys3(SYS_IPC_RECV, (int)(uintptr_t)buf, max, timeout_ticks);
}
#endif

/* ---------------- shim state (no writable globals in cell) -------- */
struct blk {
    size_t size; /* total incl. header; low bit set = free */
    struct blk *next_free;
    size_t req;  /* requested size (diagnostics) */
    size_t pad;
};
#define BLK_HDR sizeof(struct blk)
#define BLK_MIN 32u
struct shim_state {
    int errno_;
    unsigned rand_state;
    char *strtok_save;
    struct tm tm_buf;
    char asctime_buf[32];
    char io_buf[2048];
    unsigned char *arena_base;
    unsigned char *arena_end;
    struct blk *free_head;
    size_t heap_in_use;
    size_t heap_peak;
    int heap_ready;
};
#ifdef RENDERER_HOST_TEST
static struct shim_state host_state;
static unsigned char host_arena[NOEMA_DEMAND_QUOTA];
static struct shim_state *S(void) { return &host_state; }
#else
static struct shim_state *S(void)
{
    return (struct shim_state *)(uintptr_t)(USER_DEMAND_VA + NOEMA_SHIM_STATE_OFF);
}
#endif

int *__noema_errno_location(void) { return &S()->errno_; }

void __noema_shim_init(void *arena_base, size_t arena_size)
{
    struct shim_state *s = S();
    memset(s, 0, sizeof(*s));
    s->rand_state = 0x9e3779b9u;
#ifdef RENDERER_HOST_TEST
    if (!arena_base) {
        arena_base = host_arena;
        arena_size = sizeof(host_arena);
    }
#endif
    uintptr_t base = ((uintptr_t)arena_base + 15u) & ~(uintptr_t)15u;
    size_t size = arena_size - (size_t)(base - (uintptr_t)arena_base);
    size &= ~(size_t)15u;
    s->arena_base = (unsigned char *)base;
    s->arena_end = (unsigned char *)base + size;
    struct blk *b = (struct blk *)base;
    b->size = size | 1u;
    b->next_free = NULL;
    b->req = 0;
    s->free_head = b;
    s->heap_ready = 1;
}
size_t __noema_heap_in_use(void) { return S()->heap_in_use; }
size_t __noema_heap_peak(void) { return S()->heap_peak; }

/* ---------------- allocator: address-ordered first-fit free list -- */
static size_t blk_size(const struct blk *b) { return b->size & ~(size_t)1u; }

void *malloc(size_t size)
{
    struct shim_state *s = S();
    if (!s->heap_ready) {
#ifdef RENDERER_HOST_TEST
        __noema_shim_init(NULL, 0);
#else
        return NULL; /* renderer inits the arena before anything else */
#endif
    }
    if (size == 0)
        size = 1;
    size_t need = (size + BLK_HDR + 15u) & ~(size_t)15u;
    if (need < BLK_MIN)
        need = BLK_MIN;
    struct blk **pp = &s->free_head;
    while (*pp) {
        struct blk *b = *pp;
        size_t bs = blk_size(b);
        if (bs >= need) {
            if (bs - need >= BLK_MIN) {
                struct blk *rest = (struct blk *)((unsigned char *)b + need);
                rest->size = (bs - need) | 1u;
                rest->next_free = b->next_free;
                rest->req = 0;
                *pp = rest;
                b->size = need;
            } else {
                *pp = b->next_free;
                b->size = bs;
            }
            b->next_free = NULL;
            b->req = size;
            s->heap_in_use += blk_size(b);
            if (s->heap_in_use > s->heap_peak)
                s->heap_peak = s->heap_in_use;
            return (unsigned char *)b + BLK_HDR;
        }
        pp = &b->next_free;
    }
    errno = ENOMEM;
    return NULL;
}

void free(void *ptr)
{
    if (!ptr)
        return;
    struct shim_state *s = S();
    struct blk *b = (struct blk *)((unsigned char *)ptr - BLK_HDR);
    size_t bs = blk_size(b);
    s->heap_in_use -= bs;
    b->size = bs | 1u;
    b->req = 0;
    /* insert address-ordered, coalescing with physical neighbours */
    struct blk **pp = &s->free_head;
    struct blk *prev = NULL;
    while (*pp && *pp < b) {
        prev = *pp;
        pp = &(*pp)->next_free;
    }
    struct blk *next = *pp;
    if (next && (unsigned char *)b + bs == (unsigned char *)next) {
        bs += blk_size(next);
        b->size = bs | 1u;
        next = next->next_free;
    }
    if (prev && (unsigned char *)prev + blk_size(prev) == (unsigned char *)b) {
        prev->size = (blk_size(prev) + bs) | 1u;
        prev->next_free = next;
    } else {
        b->next_free = next;
        *pp = b;
    }
}

void *calloc(size_t nmemb, size_t size)
{
    if (size && nmemb > (size_t)-1 / size) {
        errno = ENOMEM;
        return NULL;
    }
    size_t total = nmemb * size;
    void *p = malloc(total ? total : 1);
    if (p)
        memset(p, 0, total);
    return p;
}

void *realloc(void *ptr, size_t size)
{
    if (!ptr)
        return malloc(size);
    if (size == 0) {
        free(ptr);
        return NULL;
    }
    struct blk *b = (struct blk *)((unsigned char *)ptr - BLK_HDR);
    size_t bs = blk_size(b);
    size_t need = (size + BLK_HDR + 15u) & ~(size_t)15u;
    if (need < BLK_MIN)
        need = BLK_MIN;
    if (need <= bs) {
        b->req = size;
        if (bs - need >= BLK_MIN) {
            struct shim_state *s = S();
            struct blk *rest = (struct blk *)((unsigned char *)b + need);
            rest->size = (bs - need) | 1u;
            rest->req = 0;
            rest->next_free = NULL;
            b->size = need;
            s->heap_in_use -= (bs - need);
            /* hand the tail to the free list via free() bookkeeping:
               temporarily mark in-use size so free() balances */
            s->heap_in_use += (bs - need);
            free((unsigned char *)rest + BLK_HDR);
        }
        return ptr;
    }
    /* try to grow into the physically-next block if it is free */
    struct shim_state *s = S();
    unsigned char *nextp = (unsigned char *)b + bs;
    if (nextp < s->arena_end) {
        struct blk *nb = (struct blk *)nextp;
        if ((nb->size & 1u) && bs + blk_size(nb) >= need) {
            size_t total = bs + blk_size(nb);
            /* unlink nb from free list */
            struct blk **pp = &s->free_head;
            while (*pp && *pp != nb)
                pp = &(*pp)->next_free;
            if (*pp == nb)
                *pp = nb->next_free;
            s->heap_in_use += blk_size(nb);
            if (total - need >= BLK_MIN) {
                struct blk *rest = (struct blk *)((unsigned char *)b + need);
                rest->size = (total - need) | 1u;
                rest->req = 0;
                rest->next_free = NULL;
                b->size = need;
                s->heap_in_use -= (total - need);
                s->heap_in_use += (total - need);
                free((unsigned char *)rest + BLK_HDR);
            } else {
                b->size = total;
            }
            b->req = size;
            if (s->heap_in_use > s->heap_peak)
                s->heap_peak = s->heap_in_use;
            return ptr;
        }
    }
    void *np = malloc(size);
    if (!np)
        return NULL;
    memcpy(np, ptr, b->req < size ? b->req : size);
    free(ptr);
    return np;
}

size_t malloc_usable_size(const void *ptr)
{
    if (!ptr)
        return 0;
    const struct blk *b = (const struct blk *)((const unsigned char *)ptr - BLK_HDR);
    return blk_size(b) - BLK_HDR;
}

char *strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = malloc(n);
    if (p)
        memcpy(p, s, n);
    return p;
}
char *strndup(const char *s, size_t n)
{
    size_t len = strnlen(s, n);
    char *p = malloc(len + 1);
    if (p) {
        memcpy(p, s, len);
        p[len] = 0;
    }
    return p;
}

/* ---------------- memory / string ---------------- */
void *memcpy(void *dst, const void *src, size_t n)
{
    unsigned char *d = dst;
    const unsigned char *s = src;
    if (((uintptr_t)d & 3u) == ((uintptr_t)s & 3u)) {
        while (n && ((uintptr_t)d & 3u)) { *d++ = *s++; n--; }
        while (n >= 16) {
            uint32_t a, b, c, e;
            __builtin_memcpy(&a, s, 4); __builtin_memcpy(&b, s + 4, 4);
            __builtin_memcpy(&c, s + 8, 4); __builtin_memcpy(&e, s + 12, 4);
            uint32_t *dw = (uint32_t *)d;
            dw[0] = a; dw[1] = b; dw[2] = c; dw[3] = e;
            d += 16; s += 16; n -= 16;
        }
        while (n >= 4) {
            *(uint32_t *)d = *(const uint32_t *)s;
            d += 4; s += 4; n -= 4;
        }
    }
    while (n--) *d++ = *s++;
    return dst;
}
void *memmove(void *dst, const void *src, size_t n)
{
    unsigned char *d = dst;
    const unsigned char *s = src;
    if (d == s || n == 0)
        return dst;
    if (d < s)
        return memcpy(dst, src, n);
    while (n) {
        n--;
        d[n] = s[n];
    }
    return dst;
}
void *memset(void *dst, int c, size_t n)
{
    unsigned char *d = dst;
    unsigned char v = (unsigned char)c;
    while (n && ((uintptr_t)d & 3u)) { *d++ = v; n--; }
    uint32_t w = v | ((uint32_t)v << 8) | ((uint32_t)v << 16) | ((uint32_t)v << 24);
    while (n >= 16) {
        uint32_t *dw = (uint32_t *)d;
        dw[0] = w; dw[1] = w; dw[2] = w; dw[3] = w;
        d += 16; n -= 16;
    }
    while (n >= 4) { *(uint32_t *)d = w; d += 4; n -= 4; }
    while (n--) *d++ = v;
    return dst;
}
int memcmp(const void *a, const void *b, size_t n)
{
    const unsigned char *x = a, *y = b;
    while (n) {
        if (*x != *y)
            return *x - *y;
        x++; y++; n--;
    }
    return 0;
}
void *memchr(const void *s, int c, size_t n)
{
    const unsigned char *p = s;
    while (n) {
        if (*p == (unsigned char)c)
            return (void *)p;
        p++; n--;
    }
    return NULL;
}
size_t strlen(const char *s)
{
    size_t n = 0;
    while (s[n]) n++;
    return n;
}
size_t strnlen(const char *s, size_t maxlen)
{
    size_t n = 0;
    while (n < maxlen && s[n]) n++;
    return n;
}
int strcmp(const char *a, const char *b)
{
    while (*a && *a == *b) { a++; b++; }
    return (unsigned char)*a - (unsigned char)*b;
}
int strncmp(const char *a, const char *b, size_t n)
{
    while (n && *a && *a == *b) { a++; b++; n--; }
    if (!n) return 0;
    return (unsigned char)*a - (unsigned char)*b;
}
int strcasecmp(const char *a, const char *b)
{
    while (*a && tolower((unsigned char)*a) == tolower((unsigned char)*b)) { a++; b++; }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}
int strncasecmp(const char *a, const char *b, size_t n)
{
    while (n && *a && tolower((unsigned char)*a) == tolower((unsigned char)*b)) { a++; b++; n--; }
    if (!n) return 0;
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}
char *strcpy(char *dst, const char *src)
{
    char *d = dst;
    while ((*d++ = *src++)) { }
    return dst;
}
char *strncpy(char *dst, const char *src, size_t n)
{
    size_t i = 0;
    for (; i < n && src[i]; i++) dst[i] = src[i];
    for (; i < n; i++) dst[i] = 0;
    return dst;
}
char *strcat(char *dst, const char *src)
{
    strcpy(dst + strlen(dst), src);
    return dst;
}
char *strncat(char *dst, const char *src, size_t n)
{
    size_t dlen = strlen(dst), i = 0;
    for (; i < n && src[i]; i++) dst[dlen + i] = src[i];
    dst[dlen + i] = 0;
    return dst;
}
char *strchr(const char *s, int c)
{
    for (;; s++) {
        if (*s == (char)c)
            return (char *)s;
        if (!*s)
            return NULL;
    }
}
char *strrchr(const char *s, int c)
{
    const char *last = NULL;
    for (;; s++) {
        if (*s == (char)c)
            last = s;
        if (!*s)
            return (char *)last;
    }
}
char *strstr(const char *haystack, const char *needle)
{
    if (!*needle)
        return (char *)haystack;
    size_t nlen = strlen(needle);
    for (; *haystack; haystack++)
        if (!strncmp(haystack, needle, nlen))
            return (char *)haystack;
    return NULL;
}
size_t strspn(const char *s, const char *accept)
{
    size_t n = 0;
    while (s[n] && strchr(accept, s[n])) n++;
    return n;
}
size_t strcspn(const char *s, const char *reject)
{
    size_t n = 0;
    while (s[n] && !strchr(reject, s[n])) n++;
    return n;
}
char *strpbrk(const char *s, const char *accept)
{
    for (; *s; s++)
        if (strchr(accept, *s))
            return (char *)s;
    return NULL;
}
char *strtok(char *str, const char *delim)
{
    struct shim_state *s = S();
    if (!str)
        str = s->strtok_save;
    if (!str)
        return NULL;
    str += strspn(str, delim);
    if (!*str) {
        s->strtok_save = NULL;
        return NULL;
    }
    char *end = str + strcspn(str, delim);
    if (*end) {
        *end = 0;
        s->strtok_save = end + 1;
    } else {
        s->strtok_save = NULL;
    }
    return str;
}
char *strerror(int errnum)
{
    switch (errnum) {
    case 0: return "Success";
    case EPERM: return "Operation not permitted";
    case ENOENT: return "No such file or directory";
    case EINTR: return "Interrupted system call";
    case EIO: return "Input/output error";
    case ENOMEM: return "Out of memory";
    case EACCES: return "Permission denied";
    case EFAULT: return "Bad address";
    case EINVAL: return "Invalid argument";
    case ERANGE: return "Numerical result out of range";
    case ENOSYS: return "Function not implemented";
    case ETIMEDOUT: return "Connection timed out";
    default: return "Unknown error";
    }
}

/* ---------------- ctype (ASCII; unicode lives in libunicode) ------ */
int isdigit(int c) { return c >= '0' && c <= '9'; }
int isalpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
int isalnum(int c) { return isalpha(c) || isdigit(c); }
int islower(int c) { return c >= 'a' && c <= 'z'; }
int isupper(int c) { return c >= 'A' && c <= 'Z'; }
int isspace(int c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
int isblank(int c) { return c == ' ' || c == '\t'; }
int iscntrl(int c) { return (c >= 0 && c < 0x20) || c == 0x7f; }
int isprint(int c) { return c >= 0x20 && c < 0x7f; }
int isgraph(int c) { return c > 0x20 && c < 0x7f; }
int ispunct(int c) { return isprint(c) && !isalnum(c) && c != ' '; }
int isxdigit(int c) { return isdigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
int tolower(int c) { return isupper(c) ? c + 32 : c; }
int toupper(int c) { return islower(c) ? c - 32 : c; }

/* ---------------- exit / abort / assert ---------------- */
void exit(int status) { noema_plat_exit(status); }
void _Exit(int status) { noema_plat_exit(status); }
void abort(void)
{
    noema_plat_write("[renderer] abort\n", 17);
    noema_plat_exit(134);
}
void __noema_assert_fail(const char *expr, const char *file, int line)
{
    char num[16];
    int i = 0;
    if (line == 0) num[i++] = '0';
    char rev[16]; int r = 0;
    while (line > 0) { rev[r++] = (char)('0' + line % 10); line /= 10; }
    while (r) num[i++] = rev[--r];
    num[i] = 0;
    noema_plat_write("[renderer] assert failed: ", 26);
    noema_plat_write(expr, strlen(expr));
    noema_plat_write(" at ", 4);
    noema_plat_write(file, strlen(file));
    noema_plat_write(":", 1);
    noema_plat_write(num, (size_t)i);
    noema_plat_write("\n", 1);
    noema_plat_exit(134);
}
sighandler_t signal(int signum, sighandler_t handler)
{
    (void)signum; (void)handler;
    return (sighandler_t)0; /* no signals in a cell; registration is a no-op */
}
int raise(int sig) { (void)sig; abort(); return 0; }
char *getenv(const char *name) { (void)name; return NULL; }

/* ---------------- rand (xorshift32; JS Math.random has its own) --- */
void srand(unsigned int seed) { S()->rand_state = seed ? seed : 1; }
int rand(void)
{
    unsigned x = S()->rand_state;
    if (!x) x = 0x9e3779b9u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    S()->rand_state = x;
    return (int)(x & 0x7fffffffu);
}

/* ---------------- stdlib misc ---------------- */
int abs(int j) { return j < 0 ? -j : j; }
long labs(long j) { return j < 0 ? -j : j; }
long long llabs(long long j) { return j < 0 ? -j : j; }
intmax_t imaxabs(intmax_t j) { return j < 0 ? -j : j; }
div_t div(int numer, int denom)
{
    div_t r; r.quot = numer / denom; r.rem = numer % denom; return r;
}
ldiv_t ldiv(long numer, long denom)
{
    ldiv_t r; r.quot = numer / denom; r.rem = numer % denom; return r;
}
static int digit_val(int c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return -1;
}
static unsigned long long strtoull_core(const char *s, char **endptr,
                                        int base, int *neg_out)
{
    const char *p = s;
    while (isspace((unsigned char)*p)) p++;
    int neg = 0;
    if (*p == '+' || *p == '-') { neg = (*p == '-'); p++; }
    if ((base == 0 || base == 16) && p[0] == '0' && (p[1] == 'x' || p[1] == 'X') &&
        digit_val((unsigned char)p[2]) >= 0 && digit_val((unsigned char)p[2]) < 16) {
        p += 2;
        base = 16;
    } else if (base == 0) {
        base = (*p == '0') ? 8 : 10;
    }
    unsigned long long acc = 0;
    int any = 0, overflow = 0;
    for (;; p++) {
        int d = digit_val((unsigned char)*p);
        if (d < 0 || d >= base) break;
        any = 1;
        if (acc > (~0ULL - (unsigned)d) / (unsigned)base) overflow = 1;
        else acc = acc * (unsigned)base + (unsigned)d;
    }
    if (endptr)
        *endptr = (char *)(any ? p : s);
    if (overflow) {
        errno = ERANGE;
        acc = ~0ULL;
    }
    *neg_out = neg;
    return acc;
}
unsigned long long strtoull(const char *s, char **endptr, int base)
{
    int neg;
    unsigned long long v = strtoull_core(s, endptr, base, &neg);
    return neg ? (unsigned long long)(-(long long)v) : v;
}
long long strtoll(const char *s, char **endptr, int base)
{
    int neg;
    unsigned long long v = strtoull_core(s, endptr, base, &neg);
    unsigned long long lim = neg ? 0x8000000000000000ULL : 0x7fffffffffffffffULL;
    if (v > lim) {
        errno = ERANGE;
        return neg ? (-9223372036854775807LL - 1) : 9223372036854775807LL;
    }
    return neg ? -(long long)v : (long long)v;
}
long strtol(const char *s, char **endptr, int base)
{
    long long v = strtoll(s, endptr, base);
#if defined(__x86_64__)
    return (long)v;
#else
    if (v > 2147483647LL) { errno = ERANGE; return 2147483647L; }
    if (v < -2147483648LL) { errno = ERANGE; return -2147483647L - 1; }
    return (long)v;
#endif
}
unsigned long strtoul(const char *s, char **endptr, int base)
{
    unsigned long long v = strtoull(s, endptr, base);
#if defined(__x86_64__)
    return (unsigned long)v;
#else
    if (v > 0xffffffffULL) { errno = ERANGE; return 0xffffffffUL; }
    return (unsigned long)v;
#endif
}
int atoi(const char *s) { return (int)strtol(s, NULL, 10); }
long atol(const char *s) { return strtol(s, NULL, 10); }
long long atoll(const char *s) { return strtoll(s, NULL, 10); }
/* strtod via QuickJS's own correctly-rounded parser (dtoa.c). */
typedef struct { uint64_t mem[27]; } noema_atod_tmp;
double js_atod(const char *str, const char **pnext, int radix, int flags,
               noema_atod_tmp *tmp_mem);
double strtod(const char *s, char **endptr)
{
    noema_atod_tmp tmp;
    const char *next = s;
    double v = js_atod(s, &next, 10, 0, &tmp);
    if (endptr)
        *endptr = (char *)next;
    return v;
}
double atof(const char *s) { return strtod(s, NULL); }

static void byte_swap(unsigned char *a, unsigned char *b, size_t n)
{
    while (n--) {
        unsigned char t = *a; *a++ = *b; *b++ = t;
    }
}
void qsort(void *base, size_t nmemb, size_t size,
           int (*compar)(const void *, const void *))
{
    unsigned char *b = base;
    if (nmemb < 2 || size == 0)
        return;
    /* iterative quicksort with explicit stack, median-of-3 pivot */
    struct { size_t lo, hi; } stack[64];
    int sp = 0;
    stack[sp].lo = 0; stack[sp].hi = nmemb - 1; sp++;
    while (sp) {
        sp--;
        size_t lo = stack[sp].lo, hi = stack[sp].hi;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (compar(b + mid * size, b + lo * size) < 0)
                byte_swap(b + mid * size, b + lo * size, size);
            if (compar(b + hi * size, b + mid * size) < 0)
                byte_swap(b + hi * size, b + mid * size, size);
            if (compar(b + mid * size, b + lo * size) < 0)
                byte_swap(b + mid * size, b + lo * size, size);
            /* pivot = element at mid, parked at hi-1 (if room) */
            if (hi - lo < 2)
                break;
            byte_swap(b + mid * size, b + (hi - 1) * size, size);
            size_t i = lo, j = hi - 1;
            for (;;) {
                while (compar(b + (++i) * size, b + (hi - 1) * size) < 0) { }
                while (compar(b + (--j) * size, b + (hi - 1) * size) > 0) { }
                if (i >= j) break;
                byte_swap(b + i * size, b + j * size, size);
            }
            byte_swap(b + i * size, b + (hi - 1) * size, size);
            /* recurse into smaller side, loop on larger */
            if (i > lo && i - lo < hi - i) {
                if (sp < 64) { stack[sp].lo = lo; stack[sp].hi = i - 1; sp++; }
                lo = i + 1;
            } else {
                if (i < hi && sp < 64) { stack[sp].lo = i + 1; stack[sp].hi = hi; sp++; }
                if (i == lo) break;
                hi = i - 1;
            }
        }
    }
}
void *bsearch(const void *key, const void *base, size_t nmemb, size_t size,
              int (*compar)(const void *, const void *))
{
    const unsigned char *b = base;
    size_t lo = 0, hi = nmemb;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int c = compar(key, b + mid * size);
        if (c == 0)
            return (void *)(b + mid * size);
        if (c < 0) hi = mid;
        else lo = mid + 1;
    }
    return NULL;
}

/* ---------------- time (ticks since boot; UTC) ---------------- */
static long long now_ms(void)
{
    return (long long)(unsigned)noema_plat_ticks() * 10LL;
}
time_t time(time_t *t)
{
    time_t v = now_ms() / 1000;
    if (t) *t = v;
    return v;
}
clock_t clock(void) { return now_ms() * 1000LL; }
int clock_gettime(int clk_id, struct timespec *ts)
{
    (void)clk_id;
    long long ms = now_ms();
    ts->tv_sec = ms / 1000;
    ts->tv_nsec = (long)(ms % 1000) * 1000000L;
    return 0;
}
int gettimeofday(struct timeval *tv, struct timezone *tz)
{
    long long ms = now_ms();
    if (tv) {
        tv->tv_sec = ms / 1000;
        tv->tv_usec = (long)(ms % 1000) * 1000L;
    }
    if (tz) {
        tz->tz_minuteswest = 0;
        tz->tz_dsttime = 0;
    }
    return 0;
}
/* civil-from-days (Howard Hinnant's algorithm), proleptic Gregorian */
static void civil_from_days(long long z, long long *y, unsigned *m, unsigned *d)
{
    z += 719468;
    long long era = (z >= 0 ? z : z - 146096) / 146097;
    unsigned doe = (unsigned)(z - era * 146097);
    unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    long long yy = (long long)yoe + era * 400;
    unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    unsigned mp = (5 * doy + 2) / 153;
    *d = doy - (153 * mp + 2) / 5 + 1;
    *m = mp < 10 ? mp + 3 : mp - 9;
    *y = yy + (*m <= 2);
}
static long long days_from_civil(long long y, unsigned m, unsigned d)
{
    y -= m <= 2;
    long long era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = (unsigned)(y - era * 400);
    unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (long long)doe - 719468;
}
struct tm *gmtime_r(const time_t *timep, struct tm *result)
{
    long long t = *timep;
    long long days = t / 86400;
    long long secs = t % 86400;
    if (secs < 0) { secs += 86400; days--; }
    long long y; unsigned m, d;
    civil_from_days(days, &y, &m, &d);
    result->tm_year = (int)(y - 1900);
    result->tm_mon = (int)m - 1;
    result->tm_mday = (int)d;
    result->tm_hour = (int)(secs / 3600);
    result->tm_min = (int)((secs % 3600) / 60);
    result->tm_sec = (int)(secs % 60);
    long long wd = (days + 4) % 7; /* 1970-01-01 was Thursday */
    if (wd < 0) wd += 7;
    result->tm_wday = (int)wd;
    result->tm_yday = (int)(days - days_from_civil(y, 1, 1));
    result->tm_isdst = 0;
    result->tm_gmtoff = 0;
    result->tm_zone = "UTC";
    return result;
}
struct tm *localtime_r(const time_t *timep, struct tm *result)
{
    return gmtime_r(timep, result); /* timezone is UTC in the cell */
}
struct tm *gmtime(const time_t *timep)
{
    return gmtime_r(timep, &S()->tm_buf);
}
struct tm *localtime(const time_t *timep)
{
    return gmtime_r(timep, &S()->tm_buf);
}
time_t mktime(struct tm *tm)
{
    long long days = days_from_civil(tm->tm_year + 1900LL,
                                     (unsigned)(tm->tm_mon + 1),
                                     (unsigned)tm->tm_mday);
    return days * 86400LL + tm->tm_hour * 3600LL + tm->tm_min * 60LL + tm->tm_sec;
}
double difftime(time_t end, time_t begin) { return (double)(end - begin); }
char *asctime(const struct tm *tm)
{
    static const char wday[7][4] = {"Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
    static const char mon[12][4] = {"Jan","Feb","Mar","Apr","May","Jun",
                                    "Jul","Aug","Sep","Oct","Nov","Dec"};
    char *buf = S()->asctime_buf;
    snprintf(buf, sizeof(S()->asctime_buf), "%s %s %2d %02d:%02d:%02d %d\n",
             wday[((tm->tm_wday % 7) + 7) % 7],
             mon[((tm->tm_mon % 12) + 12) % 12],
             tm->tm_mday, tm->tm_hour, tm->tm_min, tm->tm_sec,
             tm->tm_year + 1900);
    return buf;
}
char *ctime(const time_t *timep)
{
    struct tm tm;
    return asctime(gmtime_r(timep, &tm));
}
size_t strftime(char *s, size_t max, const char *fmt, const struct tm *tm)
{
    static const char wday[7][4] = {"Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
    static const char mon[12][4] = {"Jan","Feb","Mar","Apr","May","Jun",
                                    "Jul","Aug","Sep","Oct","Nov","Dec"};
    size_t n = 0;
    for (const char *p = fmt; *p; p++) {
        char tmp[32];
        const char *piece = tmp;
        size_t plen;
        if (*p != '%') {
            tmp[0] = *p; tmp[1] = 0;
        } else {
            p++;
            switch (*p) {
            case 'Y': snprintf(tmp, sizeof tmp, "%d", tm->tm_year + 1900); break;
            case 'y': snprintf(tmp, sizeof tmp, "%02d", ((tm->tm_year % 100) + 100) % 100); break;
            case 'm': snprintf(tmp, sizeof tmp, "%02d", tm->tm_mon + 1); break;
            case 'd': snprintf(tmp, sizeof tmp, "%02d", tm->tm_mday); break;
            case 'e': snprintf(tmp, sizeof tmp, "%2d", tm->tm_mday); break;
            case 'H': snprintf(tmp, sizeof tmp, "%02d", tm->tm_hour); break;
            case 'I': snprintf(tmp, sizeof tmp, "%02d", ((tm->tm_hour + 11) % 12) + 1); break;
            case 'M': snprintf(tmp, sizeof tmp, "%02d", tm->tm_min); break;
            case 'S': snprintf(tmp, sizeof tmp, "%02d", tm->tm_sec); break;
            case 'j': snprintf(tmp, sizeof tmp, "%03d", tm->tm_yday + 1); break;
            case 'p': piece = tm->tm_hour < 12 ? "AM" : "PM"; break;
            case 'a': piece = wday[((tm->tm_wday % 7) + 7) % 7]; break;
            case 'b': case 'h': piece = mon[((tm->tm_mon % 12) + 12) % 12]; break;
            case 'Z': piece = "UTC"; break;
            case '%': tmp[0] = '%'; tmp[1] = 0; break;
            case 0: p--; tmp[0] = '%'; tmp[1] = 0; break;
            default: tmp[0] = '%'; tmp[1] = *p; tmp[2] = 0; break;
            }
        }
        plen = strlen(piece);
        if (n + plen >= max)
            return 0;
        memcpy(s + n, piece, plen);
        n += plen;
    }
    if (max) s[n] = 0;
    return n;
}

/* ---------------- setjmp / longjmp ---------------- */
#if defined(__x86_64__)
__asm__(
    ".globl setjmp\n"
    "setjmp:\n"
    " mov %rbx, 0(%rdi)\n"
    " mov %rbp, 8(%rdi)\n"
    " mov %r12, 16(%rdi)\n"
    " mov %r13, 24(%rdi)\n"
    " mov %r14, 32(%rdi)\n"
    " mov %r15, 40(%rdi)\n"
    " lea 8(%rsp), %rax\n"
    " mov %rax, 48(%rdi)\n"
    " mov (%rsp), %rax\n"
    " mov %rax, 56(%rdi)\n"
    " xor %eax, %eax\n"
    " ret\n"
    ".globl longjmp\n"
    "longjmp:\n"
    " mov %esi, %eax\n"
    " test %eax, %eax\n"
    " jne 1f\n"
    " inc %eax\n"
    "1:\n"
    " mov 0(%rdi), %rbx\n"
    " mov 8(%rdi), %rbp\n"
    " mov 16(%rdi), %r12\n"
    " mov 24(%rdi), %r13\n"
    " mov 32(%rdi), %r14\n"
    " mov 40(%rdi), %r15\n"
    " mov 48(%rdi), %rsp\n"
    " jmp *56(%rdi)\n");
#else
__asm__(
    ".globl setjmp\n"
    "setjmp:\n"
    " mov 4(%esp), %eax\n"
    " mov %ebx, 0(%eax)\n"
    " mov %esi, 4(%eax)\n"
    " mov %edi, 8(%eax)\n"
    " mov %ebp, 12(%eax)\n"
    " lea 4(%esp), %ecx\n"
    " mov %ecx, 16(%eax)\n"
    " mov (%esp), %ecx\n"
    " mov %ecx, 20(%eax)\n"
    " xor %eax, %eax\n"
    " ret\n"
    ".globl longjmp\n"
    "longjmp:\n"
    " mov 4(%esp), %edx\n"
    " mov 8(%esp), %eax\n"
    " test %eax, %eax\n"
    " jne 1f\n"
    " inc %eax\n"
    "1:\n"
    " mov 0(%edx), %ebx\n"
    " mov 4(%edx), %esi\n"
    " mov 8(%edx), %edi\n"
    " mov 12(%edx), %ebp\n"
    " mov 16(%edx), %esp\n"
    " jmp *20(%edx)\n");
#endif

/* ---------------- compiler helpers (i386) ---------------- */
/* 64-bit division: shift-and-subtract. BigInt in QuickJS needs these;
 * no __udivti3/__umodti3 are referenced (verified with nm -u: the
 * engine uses 64-bit limbs on 32-bit targets). */
unsigned long long __udivmoddi4(unsigned long long n, unsigned long long d,
                               unsigned long long *rem)
{
    if (d == 0) {
        if (rem) *rem = n;
        return ~0ULL;
    }
    unsigned long long q = 0, r = 0;
    for (int i = 63; i >= 0; i--) {
        r = (r << 1) | ((n >> i) & 1ULL);
        if (r >= d) {
            r -= d;
            q |= 1ULL << i;
        }
    }
    if (rem) *rem = r;
    return q;
}
unsigned long long __udivdi3(unsigned long long n, unsigned long long d)
{
    return __udivmoddi4(n, d, NULL);
}
unsigned long long __umoddi3(unsigned long long n, unsigned long long d)
{
    unsigned long long r;
    __udivmoddi4(n, d, &r);
    return r;
}
long long __divdi3(long long n, long long d)
{
    unsigned long long un = n < 0 ? (unsigned long long)-n : (unsigned long long)n;
    unsigned long long ud = d < 0 ? (unsigned long long)-d : (unsigned long long)d;
    unsigned long long q = __udivmoddi4(un, ud, NULL);
    return (n < 0) != (d < 0) ? -(long long)q : (long long)q;
}
long long __divmoddi4(long long n, long long d, long long *rem)
{
    unsigned long long un = n < 0 ? (unsigned long long)-n : (unsigned long long)n;
    unsigned long long ud = d < 0 ? (unsigned long long)-d : (unsigned long long)d;
    unsigned long long r;
    unsigned long long q = __udivmoddi4(un, ud, &r);
    if (rem)
        *rem = n < 0 ? -(long long)r : (long long)r;
    return (n < 0) != (d < 0) ? -(long long)q : (long long)q;
}
long long __moddi3(long long n, long long d)
{
    unsigned long long un = n < 0 ? (unsigned long long)-n : (unsigned long long)n;
    unsigned long long ud = d < 0 ? (unsigned long long)-d : (unsigned long long)d;
    unsigned long long r;
    __udivmoddi4(un, ud, &r);
    return n < 0 ? -(long long)r : (long long)r;
}
/* double <-> int64 conversions (SSE2 only converts 32-bit) */
union dbl_bits { double d; uint64_t u; };
unsigned long long __fixunsdfdi(double d)
{
    union dbl_bits v; v.d = d;
    int exp = (int)((v.u >> 52) & 0x7ff) - 1023;
    if (exp < 0 || d != d)
        return 0;
    if (exp >= 64)
        return ~0ULL;
    uint64_t mant = (v.u & 0xfffffffffffffULL) | 0x10000000000000ULL;
    if (exp >= 52)
        return mant << (exp - 52);
    return mant >> (52 - exp);
}
long long __fixdfdi(double d)
{
    if (d < 0) {
        unsigned long long u = __fixunsdfdi(-d);
        if (u >= 0x8000000000000000ULL)
            return -9223372036854775807LL - 1;
        return -(long long)u;
    }
    unsigned long long u = __fixunsdfdi(d);
    if (u > 0x7fffffffffffffffULL)
        return 9223372036854775807LL;
    return (long long)u;
}
double __floatundidf(unsigned long long u)
{
    double hi = (double)(unsigned)(u >> 32);
    double lo = (double)(unsigned)u;
    return hi * 4294967296.0 + lo;
}
double __floatdidf(long long v)
{
    if (v < 0)
        return -__floatundidf((unsigned long long)-v);
    return __floatundidf((unsigned long long)v);
}

/* ---------------- printf family ----------------
 * Diagnostics only: JS number formatting goes through dtoa.c, not here.
 * Supports the conversions QuickJS and renderer.c use: d i u x X o c s p
 * f F e E g G %, flags - + space # 0, width/precision incl. '*',
 * length hh h l ll z t. Float digits are generated by scaling (good to
 * ~15 significant digits), which is ample for logs/dumps. */
struct outbuf {
    char *buf;
    size_t cap; /* includes NUL */
    size_t len; /* would-be length */
};
static void out_ch(struct outbuf *o, char c)
{
    if (o->cap && o->len < o->cap - 1)
        o->buf[o->len] = c;
    o->len++;
}
static void out_mem(struct outbuf *o, const char *s, size_t n)
{
    while (n--) out_ch(o, *s++);
}
static void out_pad(struct outbuf *o, char c, int n)
{
    while (n-- > 0) out_ch(o, c);
}
/* emit a finished field with width/justify/zero handling; sign+prefix
   (e.g. "-0x") are emitted before zero padding */
static void out_field(struct outbuf *o, const char *prefix, const char *body,
                      size_t body_len, int width, int left, int zero)
{
    size_t plen = strlen(prefix);
    size_t total = plen + body_len;
    int pad = width > (int)total ? width - (int)total : 0;
    if (left) {
        out_mem(o, prefix, plen);
        out_mem(o, body, body_len);
        out_pad(o, ' ', pad);
    } else if (zero) {
        out_mem(o, prefix, plen);
        out_pad(o, '0', pad);
        out_mem(o, body, body_len);
    } else {
        out_pad(o, ' ', pad);
        out_mem(o, prefix, plen);
        out_mem(o, body, body_len);
    }
}
static int fmt_u64(char *tmp, unsigned long long v, unsigned base, int upper)
{
    char rev[24];
    int n = 0;
    if (v == 0)
        rev[n++] = '0';
    while (v) {
        unsigned d = (unsigned)(v % base);
        rev[n++] = (char)(d < 10 ? '0' + d : (upper ? 'A' : 'a') + d - 10);
        v /= base;
    }
    for (int i = 0; i < n; i++)
        tmp[i] = rev[n - 1 - i];
    tmp[n] = 0;
    return n;
}
/* Generate up to 40 significant decimal digits of |x| (x finite, > 0):
   digits[0] != '0', value = d.ddd * 10^exp10. Returns digit count. */
static int fmt_digits(double x, char *digits, int *exp10_out)
{
    static const double pow10tab[] = {
        1e1, 1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e256
    };
    int exp10 = 0;
    double m = x;
    if (m >= 10.0) {
        for (int i = 8; i >= 0; i--) {
            if (m >= pow10tab[i]) {
                m /= pow10tab[i];
                exp10 += 1 << i;
            }
        }
    } else if (m < 1.0) {
        for (int i = 8; i >= 0; i--) {
            if (m * pow10tab[i] < 10.0) {
                m *= pow10tab[i];
                exp10 -= 1 << i;
            }
        }
        /* m in [1,10) now, unless x was subnormal-tiny */
        while (m < 1.0 && m > 0) { m *= 10.0; exp10--; }
    }
    while (m >= 10.0) { m /= 10.0; exp10++; }
    while (m < 1.0) { m *= 10.0; exp10--; }
    int n = 0;
    for (int i = 0; i < 40; i++) {
        int d = (int)m;
        if (d < 0) d = 0;
        if (d > 9) d = 9;
        digits[n++] = (char)('0' + d);
        m = (m - d) * 10.0;
        if (m == 0)
            break;
    }
    digits[n] = 0;
    *exp10_out = exp10;
    return n;
}
/* round digit string to keep digits (keep >= 1); may bump exp10 */
static int fmt_round(char *digits, int ndig, int keep, int *exp10)
{
    if (keep >= ndig)
        return ndig;
    int round_up = digits[keep] >= '5';
    ndig = keep;
    digits[ndig] = 0;
    if (round_up) {
        int i = ndig - 1;
        while (i >= 0 && digits[i] == '9') {
            digits[i] = '0';
            i--;
        }
        if (i < 0) {
            digits[0] = '1';
            (*exp10)++;
        } else {
            digits[i]++;
        }
    }
    return ndig;
}
static int fmt_double_body(char *tmp, double x, int conv, int prec, int alt)
{
    int upper = (conv == 'E' || conv == 'F' || conv == 'G');
    if (x != x) {
        const char *s = upper ? "NAN" : "nan";
        int n = 0; while (s[n]) { tmp[n] = s[n]; n++; } tmp[n] = 0;
        return n;
    }
    double ax = x < 0 ? -x : x;
    if (ax == __builtin_inf()) {
        const char *s = upper ? "INF" : "inf";
        int n = 0; while (s[n]) { tmp[n] = s[n]; n++; } tmp[n] = 0;
        return n;
    }
    char digits[48];
    int exp10 = 0, ndig;
    if (ax == 0) {
        digits[0] = '0'; digits[1] = 0; ndig = 1; exp10 = 0;
    } else {
        ndig = fmt_digits(ax, digits, &exp10);
    }
    int pos = 0;
    if (conv == 'f' || conv == 'F') {
        if (prec < 0) prec = 6;
        /* significant digits needed: integer part (exp10+1) + prec */
        int keep = exp10 + 1 + prec;
        if (keep < 1) {
            /* rounds to 0.000... or 0.001 depending on magnitude */
            if (keep == 0 && digits[0] >= '5') {
                digits[0] = '1'; ndig = 1; exp10 = -prec;
                keep = 1;
            } else {
                tmp[pos++] = '0';
                if (prec > 0 || alt) {
                    tmp[pos++] = '.';
                    for (int i = 0; i < prec; i++) tmp[pos++] = '0';
                }
                tmp[pos] = 0;
                return pos;
            }
        }
        ndig = fmt_round(digits, ndig, keep, &exp10);
        if (exp10 >= 0) {
            for (int i = 0; i <= exp10; i++)
                tmp[pos++] = i < ndig ? digits[i] : '0';
        } else {
            tmp[pos++] = '0';
        }
        if (prec > 0 || alt) {
            tmp[pos++] = '.';
            for (int i = 0; i < prec; i++) {
                int di = exp10 + 1 + i;
                tmp[pos++] = (di >= 0 && di < ndig) ? digits[di] : '0';
            }
        }
        tmp[pos] = 0;
        return pos;
    }
    if (conv == 'e' || conv == 'E') {
        if (prec < 0) prec = 6;
        ndig = fmt_round(digits, ndig, prec + 1, &exp10);
        tmp[pos++] = digits[0];
        if (prec > 0 || alt) {
            tmp[pos++] = '.';
            for (int i = 1; i <= prec; i++)
                tmp[pos++] = i < ndig ? digits[i] : '0';
        }
        tmp[pos++] = upper ? 'E' : 'e';
        tmp[pos++] = exp10 < 0 ? '-' : '+';
        int e = exp10 < 0 ? -exp10 : exp10;
        char eb[8];
        int en = fmt_u64(eb, (unsigned)e, 10, 0);
        if (en < 2) tmp[pos++] = '0';
        for (int i = 0; i < en; i++) tmp[pos++] = eb[i];
        tmp[pos] = 0;
        return pos;
    }
    /* g / G */
    if (prec < 0) prec = 6;
    if (prec == 0) prec = 1;
    ndig = fmt_round(digits, ndig, prec, &exp10);
    if (!alt) {
        while (ndig > 1 && digits[ndig - 1] == '0')
            digits[--ndig] = 0;
    }
    if (exp10 < -4 || exp10 >= prec) {
        tmp[pos++] = digits[0];
        if (ndig > 1 || alt) {
            tmp[pos++] = '.';
            for (int i = 1; i < prec; i++) {
                if (i < ndig) tmp[pos++] = digits[i];
                else if (alt) tmp[pos++] = '0';
            }
        }
        tmp[pos++] = upper ? 'E' : 'e';
        tmp[pos++] = exp10 < 0 ? '-' : '+';
        int e = exp10 < 0 ? -exp10 : exp10;
        char eb[8];
        int en = fmt_u64(eb, (unsigned)e, 10, 0);
        if (en < 2) tmp[pos++] = '0';
        for (int i = 0; i < en; i++) tmp[pos++] = eb[i];
        tmp[pos] = 0;
        return pos;
    }
    /* fixed style with prec significant digits */
    int frac = prec - 1 - exp10;
    if (frac < 0) frac = 0;
    return fmt_double_body(tmp, x, 'f', frac, alt) && !alt
        ? (int)strlen(tmp) : (int)strlen(tmp);
}

int vsnprintf(char *str, size_t size, const char *fmt, va_list ap)
{
    struct outbuf o;
    o.buf = str; o.cap = size; o.len = 0;
    for (const char *p = fmt; *p; p++) {
        if (*p != '%') {
            out_ch(&o, *p);
            continue;
        }
        p++;
        if (*p == '%') { out_ch(&o, '%'); continue; }
        int left = 0, plus = 0, space = 0, alt = 0, zero = 0;
        for (;; p++) {
            if (*p == '-') left = 1;
            else if (*p == '+') plus = 1;
            else if (*p == ' ') space = 1;
            else if (*p == '#') alt = 1;
            else if (*p == '0') zero = 1;
            else break;
        }
        int width = 0;
        if (*p == '*') {
            width = va_arg(ap, int);
            p++;
            if (width < 0) { left = 1; width = -width; }
        } else {
            while (isdigit((unsigned char)*p))
                width = width * 10 + (*p++ - '0');
        }
        int prec = -1;
        if (*p == '.') {
            p++;
            if (*p == '*') {
                prec = va_arg(ap, int);
                p++;
                if (prec < 0) prec = -1;
            } else {
                prec = 0;
                while (isdigit((unsigned char)*p))
                    prec = prec * 10 + (*p++ - '0');
            }
        }
        int lenmod = 0; /* 1=h 2=hh 3=l 4=ll 5=z/t */
        if (*p == 'h') {
            p++;
            if (*p == 'h') { lenmod = 2; p++; } else lenmod = 1;
        } else if (*p == 'l') {
            p++;
            if (*p == 'l') { lenmod = 4; p++; } else lenmod = 3;
        } else if (*p == 'z' || *p == 't' || *p == 'j') {
            lenmod = 5; p++;
        } else if (*p == 'L') {
            p++; /* long double unsupported; treated as double */
        }
        int conv = (unsigned char)*p;
        char tmp[600];
        char prefix[8];
        prefix[0] = 0;
        if (conv == 'd' || conv == 'i' || conv == 'u' || conv == 'x' ||
            conv == 'X' || conv == 'o') {
            unsigned long long uv;
            int neg = 0;
            if (conv == 'd' || conv == 'i') {
                long long sv;
                if (lenmod == 4) sv = va_arg(ap, long long);
                else if (lenmod == 3) sv = va_arg(ap, long);
                else if (lenmod == 5) sv = (long long)va_arg(ap, ptrdiff_t);
                else sv = va_arg(ap, int);
                if (lenmod == 1) sv = (short)sv;
                if (lenmod == 2) sv = (signed char)sv;
                neg = sv < 0;
                uv = neg ? (unsigned long long)-sv : (unsigned long long)sv;
            } else {
                if (lenmod == 4) uv = va_arg(ap, unsigned long long);
                else if (lenmod == 3) uv = va_arg(ap, unsigned long);
                else if (lenmod == 5) uv = va_arg(ap, size_t);
                else uv = va_arg(ap, unsigned int);
                if (lenmod == 1) uv = (unsigned short)uv;
                if (lenmod == 2) uv = (unsigned char)uv;
            }
            unsigned base = conv == 'o' ? 8 : (conv == 'x' || conv == 'X') ? 16 : 10;
            int n = fmt_u64(tmp, uv, base, conv == 'X');
            if (prec == 0 && uv == 0)
                n = 0, tmp[0] = 0;
            /* precision = minimum digits */
            char body[600];
            int blen = 0;
            for (int i = n; i < prec; i++) body[blen++] = '0';
            memcpy(body + blen, tmp, (size_t)n);
            blen += n;
            body[blen] = 0;
            int pi = 0;
            if (neg) prefix[pi++] = '-';
            else if (plus && (conv == 'd' || conv == 'i')) prefix[pi++] = '+';
            else if (space && (conv == 'd' || conv == 'i')) prefix[pi++] = ' ';
            if (alt && (conv == 'x' || conv == 'X') && uv != 0) {
                prefix[pi++] = '0';
                prefix[pi++] = (char)conv;
            }
            if (alt && conv == 'o' && (blen == 0 || body[0] != '0'))
                prefix[pi++] = '0';
            prefix[pi] = 0;
            out_field(&o, prefix, body, (size_t)blen, width, left,
                      zero && !left && prec < 0);
        } else if (conv == 'c') {
            tmp[0] = (char)va_arg(ap, int);
            out_field(&o, "", tmp, 1, width, left, 0);
        } else if (conv == 's') {
            const char *s = va_arg(ap, const char *);
            if (!s) s = "(null)";
            size_t n = prec >= 0 ? strnlen(s, (size_t)prec) : strlen(s);
            out_field(&o, "", s, n, width, left, 0);
        } else if (conv == 'p') {
            void *ptr = va_arg(ap, void *);
            if (!ptr) {
                out_field(&o, "", "(nil)", 5, width, left, 0);
            } else {
                int n = fmt_u64(tmp, (uintptr_t)ptr, 16, 0);
                out_field(&o, "0x", tmp, (size_t)n, width, left, zero && !left);
            }
        } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
                   conv == 'g' || conv == 'G') {
            double x = va_arg(ap, double);
            int neg = __builtin_signbit(x) != 0;
            int n = fmt_double_body(tmp, x, conv, prec, alt);
            int pi = 0;
            if (neg) prefix[pi++] = '-';
            else if (plus) prefix[pi++] = '+';
            else if (space) prefix[pi++] = ' ';
            prefix[pi] = 0;
            int is_special = (x != x) || (x == __builtin_inf()) || (x == -__builtin_inf());
            out_field(&o, prefix, tmp, (size_t)n, width, left,
                      zero && !left && !is_special);
        } else if (conv == 'n') {
            int *np = va_arg(ap, int *);
            if (np) *np = (int)o.len;
        } else if (conv == 0) {
            break;
        } else {
            tmp[0] = '%'; tmp[1] = (char)conv; tmp[2] = 0;
            out_field(&o, "", tmp, 2, width, left, 0);
        }
    }
    if (size) {
        size_t end = o.len < size ? o.len : size - 1;
        str[end] = 0;
    }
    return (int)o.len;
}
int snprintf(char *str, size_t size, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(str, size, fmt, ap);
    va_end(ap);
    return n;
}
int vsprintf(char *str, const char *fmt, va_list ap)
{
    return vsnprintf(str, (size_t)-1 / 2, fmt, ap);
}
int sprintf(char *str, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsprintf(str, fmt, ap);
    va_end(ap);
    return n;
}
int vfprintf(FILE *stream, const char *fmt, va_list ap)
{
    (void)stream; /* stdout/stderr both go to SYS_WRITE */
    char *buf = S()->io_buf;
    int n = vsnprintf(buf, sizeof(S()->io_buf), fmt, ap);
    size_t out = n < 0 ? 0 : (size_t)n;
    if (out >= sizeof(S()->io_buf))
        out = sizeof(S()->io_buf) - 1;
    noema_plat_write(buf, out);
    return n;
}
int fprintf(FILE *stream, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vfprintf(stream, fmt, ap);
    va_end(ap);
    return n;
}
int vprintf(const char *fmt, va_list ap) { return vfprintf(stdout, fmt, ap); }
int printf(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vfprintf(stdout, fmt, ap);
    va_end(ap);
    return n;
}
size_t fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream)
{
    (void)stream;
    noema_plat_write(ptr, size * nmemb);
    return nmemb;
}
size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream)
{
    (void)ptr; (void)size; (void)nmemb; (void)stream;
    return 0; /* no files */
}
int fputc(int c, FILE *stream)
{
    (void)stream;
    char ch = (char)c;
    noema_plat_write(&ch, 1);
    return c;
}
int putc(int c, FILE *stream) { return fputc(c, stream); }
int putchar(int c) { return fputc(c, stdout); }
int fputs(const char *s, FILE *stream)
{
    (void)stream;
    noema_plat_write(s, strlen(s));
    return 0;
}
int puts(const char *s)
{
    fputs(s, stdout);
    fputc('\n', stdout);
    return 0;
}
int fflush(FILE *stream) { (void)stream; return 0; }
int fclose(FILE *stream) { (void)stream; return 0; }
FILE *fopen(const char *path, const char *mode)
{
    (void)path; (void)mode;
    errno = ENOSYS;
    return NULL;
}
int fseek(FILE *stream, long offset, int whence)
{
    (void)stream; (void)offset; (void)whence;
    errno = ENOSYS;
    return -1;
}
long ftell(FILE *stream) { (void)stream; errno = ENOSYS; return -1; }
void perror(const char *s)
{
    fprintf(stderr, "%s: %s\n", s ? s : "", strerror(errno));
}
