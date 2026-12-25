/* Host test for user/whisper.h (Noema v1.7 ASR).
 * Build: gcc -O2 -msse2 -I user -o /tmp/test_whisper_host \
 *          tools/voice/test_whisper_host.c -lm
 * Run:   /tmp/test_whisper_host <pack> <jfk.wav> <clip2.wav> [--pad30]
 * Exits nonzero if JFK WER > 15%, corrupt pack is accepted, or a
 * truncated/short input crashes or is silently accepted. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include "whisper.h"

static unsigned char *read_file(const char *path, long *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(n > 0 ? n : 1);
    if (!buf || (n > 0 && fread(buf, 1, n, f) != (size_t)n)) {
        fclose(f); free(buf); return NULL;
    }
    fclose(f);
    *len_out = n;
    return buf;
}
static unsigned rd32le(const unsigned char *p) {
    return p[0] | (p[1] << 8) | ((unsigned)p[2] << 16) |
           ((unsigned)p[3] << 24);
}
/* Minimal WAV PCM16 parser: mono/stereo, any rate -> 16 kHz mono float.
 * Returns sample count, or -1 on malformed/truncated input. */
static int parse_wav16k(const unsigned char *buf, long len,
                        float **out, double *dur_out) {
    if (len < 44 || memcmp(buf, "RIFF", 4) || memcmp(buf + 8, "WAVE", 4))
        return -1;
    int rate = 0, channels = 0, bits = 0, fmt = 0;
    const unsigned char *data = NULL;
    long data_len = 0;
    long pos = 12;
    while (pos + 8 <= len) {
        unsigned chunk = rd32le(buf + pos + 4);
        if (pos + 8 + (long)chunk > len) return -1;  /* truncated chunk */
        if (!memcmp(buf + pos, "fmt ", 4) && chunk >= 16) {
            fmt = buf[pos + 8] | (buf[pos + 9] << 8);
            channels = buf[pos + 10] | (buf[pos + 11] << 8);
            rate = (int)rd32le(buf + pos + 12);
            bits = buf[pos + 22] | (buf[pos + 23] << 8);
        } else if (!memcmp(buf + pos, "data", 4)) {
            data = buf + pos + 8;
            data_len = chunk;
        }
        pos += 8 + chunk + (chunk & 1);
    }
    if (fmt != 1 || bits != 16 || channels < 1 || channels > 2 ||
        rate < 4000 || rate > 192000 || !data)
        return -1;
    long frames = data_len / (2 * channels);
    if (frames < 1) return -1;
    float *mono = malloc(frames * sizeof(float));
    if (!mono) return -1;
    for (long i = 0; i < frames; i++) {
        int s = 0;
        for (int c = 0; c < channels; c++) {
            const unsigned char *p = data + (i * channels + c) * 2;
            s += (short)(p[0] | (p[1] << 8));
        }
        mono[i] = (float)s / (32768.0f * channels);
    }
    *dur_out = (double)frames / rate;
    if (rate == 16000) { *out = mono; return (int)frames; }
    long n16 = (long)(frames * 16000.0 / rate);
    float *res = malloc((n16 > 0 ? n16 : 1) * sizeof(float));
    if (!res) { free(mono); return -1; }
    for (long i = 0; i < n16; i++) {  /* linear resample */
        double src = (double)i * rate / 16000.0;
        long j = (long)src;
        double frac = src - j;
        float a = mono[j], b = mono[j + 1 < frames ? j + 1 : j];
        res[i] = (float)(a + (b - a) * frac);
    }
    free(mono);
    *out = res;
    return (int)n16;
}
static int split_words(const char *s, char words[][32], int max) {
    int n = 0, i = 0;
    while (s[i] && n < max) {
        while (s[i] && !isalnum((unsigned char)s[i])) i++;
        if (!s[i]) break;
        int k = 0;
        while (s[i] && (isalnum((unsigned char)s[i]) || s[i] == '\''))
            if (k < 31) words[n][k++] = tolower((unsigned char)s[i++]);
            else i++;
        words[n][k] = 0;
        if (k) n++;
    }
    return n;
}
static double wer(const char *hyp, const char *ref, int *edits, int *nref) {
    static char hw[256][32], rw[256][32];
    int hn = split_words(hyp, hw, 256), rn = split_words(ref, rw, 256);
    static int dp[257][257];
    for (int i = 0; i <= hn; i++) dp[i][0] = i;
    for (int j = 0; j <= rn; j++) dp[0][j] = j;
    for (int i = 1; i <= hn; i++)
        for (int j = 1; j <= rn; j++) {
            int sub = dp[i - 1][j - 1] + (strcmp(hw[i - 1], rw[j - 1]) != 0);
            int del = dp[i - 1][j] + 1, ins = dp[i][j - 1] + 1;
            int m = sub < del ? sub : del;
            dp[i][j] = m < ins ? m : ins;
        }
    *edits = dp[hn][rn];
    *nref = rn;
    return rn ? (double)dp[hn][rn] / rn : 1.0;
}
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static const char *JFK_REF =
    "And so my fellow Americans ask not what your country can do for "
    "you ask what you can do for your country";
/* reference = faster-whisper tiny int8 transcript of the Piper TTS
 * clip (noema-v16-prep/asr/prototype.py run, 2026-12-25) */
static const char *CLIP2_REF =
    "Hello Sush I am Nexus your AI native operating system I can speak "
    "English and apparently listen to you and work completely offline "
    "Voice is a system capability here not an application";

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <pack> <jfk.wav> <clip2.wav> [--pad30]\n",
                argv[0]);
        return 2;
    }
    unsigned flags = (argc > 4 && !strcmp(argv[4], "--pad30"))
                         ? WHISPER_F_PAD30 : 0;
    long pack_len = 0;
    unsigned char *pack = read_file(argv[1], &pack_len);
    if (!pack) { fprintf(stderr, "cannot read pack %s\n", argv[1]); return 2; }
    void *arena = malloc(whisper_arena_needed() + 16);
    if (!arena) return 2;
    Whisper *w = NULL;
    double t0 = now_s();
    int rc = whisper_init(&w, pack, (unsigned)pack_len, arena,
                          whisper_arena_needed());
    double init_s = now_s() - t0;
    printf("pack: %ld bytes, init rc=%d in %.3fs (CRC of all tensors), "
           "arena %u bytes\n", pack_len, rc, init_s, whisper_arena_needed());
    if (rc != WHISPER_OK) return 1;

    int failures = 0;
    const char *refs[2] = {JFK_REF, CLIP2_REF};
    for (int c = 0; c < 2; c++) {
        long wav_len = 0;
        unsigned char *wav = read_file(argv[2 + c], &wav_len);
        float *samples = NULL;
        double dur = 0;
        int n = wav ? parse_wav16k(wav, wav_len, &samples, &dur) : -1;
        if (n < 0) {
            printf("%s: WAV parse FAILED\n", argv[2 + c]);
            failures++;
            free(wav);
            continue;
        }
        char text[4096];
        t0 = now_s();
        rc = whisper_transcribe_ex(w, samples, (unsigned)n, text,
                                   sizeof text, flags);
        double dt = now_s() - t0;
        int edits, nref, ntok;
        double e = wer(text, refs[c], &edits, &nref);
        whisper_last_token_ids(w, &ntok);
        printf("\n%s: %.2fs audio (%d samples @16k), rc=%d, %.2fs, "
               "RTF %.3f, %d tokens, t_enc=%d\n",
               argv[2 + c], dur, n, rc, dt, dt / dur, ntok, w->t_enc);
        printf("  transcript: %s\n", text);
        printf("  WER vs reference: %.1f%% (%d edits / %d words)\n",
               e * 100, edits, nref);
        if (rc != WHISPER_OK) failures++;
        if (c == 0 && e > 0.15) failures++;
        free(samples);
        free(wav);
    }

    /* corrupt-pack rejection: flip one byte in tensor data, in the
     * directory, and truncate the pack; init must refuse all three */
    printf("\ncorrupt-pack tests:\n");
    long spots[3] = {pack_len / 2, pack_len - 40, 100};
    const char *names[3] = {"tensor-data byte flip", "directory byte flip",
                            "header byte flip"};
    for (int i = 0; i < 3; i++) {
        unsigned char *bad = malloc(pack_len);
        memcpy(bad, pack, pack_len);
        bad[spots[i]] ^= 0xFF;
        Whisper *bw = NULL;
        int brc = whisper_init(&bw, bad, (unsigned)pack_len, arena,
                               whisper_arena_needed());
        printf("  %s @%ld: rc=%d %s\n", names[i], spots[i], brc,
               brc != WHISPER_OK ? "(rejected)" : "(ACCEPTED - FAIL)");
        if (brc == WHISPER_OK) failures++;
        free(bad);
    }
    {
        Whisper *bw = NULL;
        int brc = whisper_init(&bw, pack, (unsigned)(pack_len / 2), arena,
                               whisper_arena_needed());
        printf("  truncated pack (half): rc=%d %s\n", brc,
               brc != WHISPER_OK ? "(rejected)" : "(ACCEPTED - FAIL)");
        if (brc == WHISPER_OK) failures++;
    }
    /* truncated / degenerate audio handling */
    printf("audio edge tests:\n");
    {
        long wav_len = 0;
        unsigned char *wav = read_file(argv[2], &wav_len);
        float *samples = NULL;
        double dur = 0;
        int n = parse_wav16k(wav, wav_len / 3, &samples, &dur);
        printf("  truncated WAV (1/3): parse rc=%d %s\n", n,
               n < 0 ? "(rejected)" : "(accepted partial data chunk)");
        free(samples);
        float tiny[100] = {0};
        char text[256];
        /* re-init: corrupt tests reused the arena */
        rc = whisper_init(&w, pack, (unsigned)pack_len, arena,
                          whisper_arena_needed());
        int arc = whisper_transcribe(w, tiny, 100, text, sizeof text);
        printf("  100-sample clip: rc=%d %s\n", arc,
               arc == WHISPER_ERR_AUDIO ? "(rejected)" : "(FAIL)");
        if (arc != WHISPER_ERR_AUDIO) failures++;
        float *silence = calloc(16000, sizeof(float));
        arc = whisper_transcribe(w, silence, 16000, text, sizeof text);
        printf("  1s silence: rc=%d transcript=\"%s\"\n", arc, text);
        if (arc != WHISPER_OK && arc != WHISPER_ERR_OUTPUT) failures++;
        free(silence);
        free(wav);
    }
    printf("\n%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    free(arena);
    free(pack);
    return failures ? 1 : 0;
}
