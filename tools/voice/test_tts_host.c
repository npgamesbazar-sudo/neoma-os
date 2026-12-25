/* Host test for Noema v1.7 formant TTS (user/tts.h + user/g2p.h).
 *
 * Synthesizes sentences to 16 kHz PCM16 WAVs and reports phonemes,
 * duration, RMS and peak (pre-normalization).  WAVs are peak-
 * normalized to 0.92 for ASR level-matching; the synthesizer itself
 * is soft-limited to |peak| <= 0.95, so normalization only ever
 * scales up a quiet utterance, never rescues clipping.  Round-trip
 * WER is measured externally with faster-whisper (see
 * docs/VOICE_TTS.md for the exact command and results).
 *
 * Build:  cc -O2 -std=c11 -Wall -Wextra -I user \
 *             tools/voice/test_tts_host.c -o /tmp/test_tts_host
 * Run:    /tmp/test_tts_host [g2p.dict.bin] [out_prefix]
 *         defaults: ~/workspace/noema-voice-packs/g2p.dict.bin, /tmp/tts
 * Extra sentences: pass after `--`, each becomes <prefix>N.wav.
 * Exit status nonzero if any synthesis fails or peak > 0.95.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../../user/tts.h"

/* Caller-owned workspace, exactly as the ring-3 voice cell passes
 * its demand region.  (Host wrappers exist under TTS_HOST_STATIC,
 * but the test deliberately exercises the cell API.) */
static unsigned char tts_ws[64 * 1024];

#define MAX_SAMPLES (60 * TTS_SAMPLE_RATE)
static short pcm[MAX_SAMPLES];
static int pcm_n;

static int collect(void *ctx, const short *buf, int n){
    (void)ctx;
    if(pcm_n + n > MAX_SAMPLES) return 1;
    memcpy(pcm + pcm_n, buf, (size_t)n * sizeof(short));
    pcm_n += n;
    return 0;
}

static int write_wav(const char *path, const short *samples, int n){
    FILE *f = fopen(path, "wb");
    if(!f) return -1;
    unsigned data = (unsigned)n * 2;
    unsigned char h[44];
    memcpy(h, "RIFF", 4);
    unsigned riff = 36 + data;
    memcpy(h + 4, &riff, 4);
    memcpy(h + 8, "WAVEfmt ", 8);
    unsigned fmt = 16; memcpy(h + 16, &fmt, 4);
    unsigned short audio_fmt = 1, ch = 1, bits = 16;
    unsigned rate = TTS_SAMPLE_RATE;
    unsigned byte_rate = rate * 2;
    unsigned short block = 2;
    memcpy(h + 20, &audio_fmt, 2); memcpy(h + 22, &ch, 2);
    memcpy(h + 24, &rate, 4);      memcpy(h + 28, &byte_rate, 4);
    memcpy(h + 32, &block, 2);     memcpy(h + 34, &bits, 2);
    memcpy(h + 36, "data", 4);     memcpy(h + 40, &data, 4);
    fwrite(h, 1, 44, f);
    fwrite(samples, 2, (size_t)n, f);
    fclose(f);
    return 0;
}

static const char *const default_sentences[] = {
    "Noema is ready.",
    "Open the browser and search for Nepal.",
    "Your models are loaded and the microphone is off.",
};

int main(int argc, char **argv){
    const char *dict_path = "~/workspace/noema-voice-packs/g2p.dict.bin";
    const char *prefix = "/tmp/tts";
    const char *extra[32]; int n_extra = 0;
    for(int i = 1; i < argc; i++){
        if(strcmp(argv[i], "--") == 0){
            while(++i < argc && n_extra < 32) extra[n_extra++] = argv[i];
            break;
        } else if(i == 1) dict_path = argv[i];
        else if(i == 2) prefix = argv[i];
    }
    /* expand leading ~/ without depending on the shell */
    char dict_full[512];
    if(dict_path[0] == '~' && dict_path[1] == '/'){
        const char *home = getenv("HOME");
        snprintf(dict_full, sizeof dict_full, "%s%s",
                 home ? home : "", dict_path + 1);
        dict_path = dict_full;
    }
    unsigned char *dict = NULL; unsigned dict_len = 0;
    FILE *df = fopen(dict_path, "rb");
    if(df){
        fseek(df, 0, SEEK_END);
        long sz = ftell(df); fseek(df, 0, SEEK_SET);
        dict = malloc((size_t)sz);
        if(dict && fread(dict, 1, (size_t)sz, df) == (size_t)sz)
            dict_len = (unsigned)sz;
        fclose(df);
    }
    int count = g2p_dict_count(dict, dict_len);
    printf("dict: %s (%u bytes, %d entries%s)\n", dict_path, dict_len,
           count, count < 0 ? " -- INVALID, rules-only G2P" : "");
    if(count < 0){ free(dict); dict = NULL; dict_len = 0; }

    int total = n_extra ? n_extra : 3;
    int failures = 0;
    for(int s = 0; s < total; s++){
        const char *text = n_extra ? extra[s] : default_sentences[s];
        char phon[2048];
        int plen = tts_phonemes_ex(text, dict, dict_len, phon,
                                   sizeof phon, tts_ws, sizeof tts_ws);
        pcm_n = 0;
        volatile int stop = 0;
        int got = tts_speak_ex(text, dict, dict_len, collect, NULL,
                               &stop, tts_ws, sizeof tts_ws);
        double peak = 0, sumsq = 0;
        for(int i = 0; i < pcm_n; i++){
            double v = pcm[i] / 32768.0;
            if(fabs(v) > peak) peak = fabs(v);
            sumsq += v * v;
        }
        double rms = pcm_n ? sqrt(sumsq / pcm_n) : 0;
        /* peak-normalize to 0.92 for ASR level match (scale up only
         * in practice; synth limiter already bounds peak <= 0.95) */
        static short norm[MAX_SAMPLES];
        double gain = peak > 0.01 ? 0.92 / peak : 1.0;
        for(int i = 0; i < pcm_n; i++){
            double v = pcm[i] * gain;
            if(v > 31128) v = 31128;
            if(v < -31128) v = -31128;
            norm[i] = (short)v;
        }
        char path[512];
        snprintf(path, sizeof path, "%s%d.wav", prefix, s + 1);
        int wrc = write_wav(path, norm, pcm_n);
        printf("\n[%d] \"%s\"\n  phonemes: %s\n", s + 1, text,
               plen >= 0 ? phon : "<overflow>");
        printf("  %s: %.2f s, %d samples, RMS %.3f, peak %.3f "
               "(pre-norm), norm gain %.2fx, tts_speak=%d\n",
               path, pcm_n / (double)TTS_SAMPLE_RATE, pcm_n, rms,
               peak, gain, got);
        if(got <= 0 || wrc != 0 || peak > 0.95 || plen < 0){
            printf("  FAIL\n"); failures++;
        }
    }
    /* barge-in sanity: stop flag set before start -> -2, no audio */
    pcm_n = 0;
    volatile int stop_now = 1;
    int rc = tts_speak_ex("This should not be heard.", dict, dict_len,
                          collect, NULL, &stop_now, tts_ws, sizeof tts_ws);
    int rc_small = tts_speak_ex("Nope.", dict, dict_len, collect, NULL,
                                NULL, tts_ws, TTS_WORKSPACE_NEEDED - 1);
    printf("workspace: needed=%u bytes, too-small -> rc=%d (%s)\n",
           TTS_WORKSPACE_NEEDED, rc_small, rc_small == -1 ? "ok" : "FAIL");
    if(rc_small != -1) failures++;
    printf("\nbarge-in: stop preset -> rc=%d, samples=%d (%s)\n",
           rc, pcm_n, (rc == -2 && pcm_n == 0) ? "ok" : "FAIL");
    if(!(rc == -2 && pcm_n == 0)) failures++;
    /* G2P spot checks: numbers, ordinals, OOV, initialism */
    static const char *const probes[] = {
        "Battery is at 85 percent.", "It is the 3rd of 2026.",
        "Open USB settings for Noema.", "The flibberty gibbet snorped.",
        "Call me at 9:30.", "Version 1.7 is ready, Sush.",
    };
    for(unsigned i = 0; i < sizeof probes / sizeof *probes; i++){
        char phon[2048];
        tts_phonemes_ex(probes[i], dict, dict_len, phon, sizeof phon,
                        tts_ws, sizeof tts_ws);
        printf("g2p: \"%s\" -> %s\n", probes[i], phon);
    }
    free(dict);
    printf("\n%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
