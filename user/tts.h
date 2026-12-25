/* Noema v1.7 shipped voice: own Klatt-style formant synthesizer.
 *
 * Why not KittenTTS in-OS this phase: Kitten micro is a 40 MB ONNX
 * StyleTTS2-class graph; a native ring-3 ONNX runtime for it is out
 * of scope for v1.7, so it is a gated catalogue pack
 * (models/kitten-tts-micro.pack.json).  The voice that actually
 * ships is this synthesizer: CMUdict G2P (g2p.h, dictionary blob
 * passed in) + cascade formant synthesis below.  It is robotic but
 * genuinely intelligible speech, verified by ASR round-trip
 * (docs/VOICE_TTS.md) -- not beeps, not a simulation.
 *
 * Design: differentiated glottal pulse source -> parallel formant
 * bank (F1/F2/F3 + fixed F4, peak-normalized resonators, per-type
 * formant gains) for vowels/sonorants/voicing; parallel noise
 * resonator branch for frication; plosives = closure + burst +
 * aspiration into the cascade at the place locus; affricates =
 * closure + frication; diphthongs glide between two targets.
 * Formant/amplitude parameters are one-pole smoothed every 5 ms
 * frame (coarticulation).  F0: declination + primary-stress accent
 * bumps + final fall (statement) / rise (question).
 *
 * Freestanding: no libc/libm/malloc.  Own cos/exp approximations.
 * Bounded: text -> <=768 phoneme bytes, <=640 segments, <=45 s of
 * audio per call; stop flag + callback checked every 256-sample
 * chunk (barge-in).  Output 16 kHz mono PCM16, soft-limited so
 * |peak| <= 0.95 by construction.  NO writable statics (ring-3 code
 * pages are read-only): all state lives in a caller-provided
 * workspace of TTS_WORKSPACE_NEEDED bytes (demand region / arena),
 * 8-byte aligned.  One utterance per workspace at a time.
 */
#ifndef NOEMA_TTS_H
#define NOEMA_TTS_H
#include "g2p.h"

#define TTS_SAMPLE_RATE 16000
/* out_cb: return 0 to continue, nonzero to stop.  pcm valid only
 * for the duration of the call. */
typedef int (*tts_out_cb)(void *ctx, const short *pcm, int n);

/* Workspace: caller-owned writable memory, >= TTS_WORKSPACE_NEEDED
 * bytes, 8-byte aligned (demand region / arena in a ring-3 cell;
 * the synthesizer itself has no writable statics).  The macro is
 * defined with the segment types below; use it after including. */
/* Speak text.  dict/dict_len: g2p.dict.bin blob (may be NULL for
 * rules-only G2P).  stop: optional pointer; synthesis aborts at the
 * next chunk when *stop becomes nonzero (barge-in).
 * Returns samples emitted, or -1 on bad args / text too long /
 * workspace too small, -2 if stopped via stop flag or callback. */
static int tts_speak_ex(const char *text, const unsigned char *dict,
                        unsigned dict_len, tts_out_cb cb, void *ctx,
                        volatile int *stop,
                        void *workspace, unsigned workspace_len);
/* Debug: render the phoneme stream as text, e.g.
 * "N OW1 M AH0 | IH0 Z | R EH1 D IY0 ."  Returns length or -1. */
static int tts_phonemes_ex(const char *text, const unsigned char *dict,
                           unsigned dict_len, char *out, int out_cap,
                           void *workspace, unsigned workspace_len);
#ifdef TTS_HOST_STATIC
/* Host convenience wrappers backed by one static workspace.
 * NEVER define TTS_HOST_STATIC in a ring-3 cell (read-only code
 * pages: the static would fault on write). */
static int tts_speak(const char *text, const unsigned char *dict,
                     unsigned dict_len, tts_out_cb cb, void *ctx,
                     volatile int *stop);
static int tts_phonemes(const char *text, const unsigned char *dict,
                        unsigned dict_len, char *out, int out_cap);
#endif

/* ---- tunable voice constants (host-tuned, see docs/VOICE_TTS.md) */
#ifndef TTS_F0_BASE
#define TTS_F0_BASE   118.0f   /* Hz, phrase start */
#endif
#ifndef TTS_F0_END
#define TTS_F0_END     94.0f   /* Hz, phrase end (declination) */
#endif
#ifndef TTS_GAIN_V
#define TTS_GAIN_V      0.85f  /* parallel formant bank gain */
#endif
#ifndef TTS_GAIN_N
#define TTS_GAIN_N      0.50f  /* frication branch gain */
#endif
#ifndef TTS_RATE
#define TTS_RATE        0.94f   /* >1 slower (duration multiplier) */
#endif
#ifndef TTS_BW_SCALE
#define TTS_BW_SCALE    2.0f   /* formant bandwidth multiplier */
#endif
#ifndef TTS_TILT
#define TTS_TILT        0.30f  /* source tilt LP coefficient */
#endif
#ifndef TTS_TAU_SCALE
#define TTS_TAU_SCALE   0.8f   /* formant transition time scale */
#endif
#ifndef TTS_FG2
#define TTS_FG2         0.62f  /* F2 gain rel. F1 */
#endif
#ifndef TTS_FG3
#define TTS_FG3         0.42f  /* F3 gain rel. F1 */
#endif
#ifndef TTS_HF
#define TTS_HF          0.9f   /* output HF shelf amount */
#endif
#ifndef TTS_BREATH
#define TTS_BREATH      0.012f /* aspiration noise mixed into voicing */
#endif
#ifndef TTS_CONS_SCALE
#define TTS_CONS_SCALE  1.0f   /* consonant duration scale */
#endif
#ifndef TTS_VOW_SCALE
#define TTS_VOW_SCALE   1.0f   /* vowel duration scale */
#endif
#ifndef TTS_LOCUS
#define TTS_LOCUS       0.65f   /* pre-consonant locus glide strength */
#endif
#ifndef TTS_BURST_VD
#define TTS_BURST_VD    0.45f  /* voiced plosive burst noise into bank */
#endif
#ifndef TTS_BURST_VL
#define TTS_BURST_VL    0.80f  /* voiceless plosive burst/aspiration */
#endif

/* ---- own math ---- */
static float tts_fabs(float x){ return x<0?-x:x; }
/* cos(x) for x in [0, pi]: fold to [0, pi/2], Taylor to x^8. */
static float tts_cos(float x){
    const float PI=3.14159265f;
    int neg=0;
    if(x>PI*0.5f){ x=PI-x; neg=1; }
    float x2=x*x;
    float c=1.0f - x2*(0.5f - x2*(0.0416667f - x2*(0.00138889f -
            x2*0.0000248016f)));
    return neg?-c:c;
}
/* exp(-x) for small x>=0 (resonator radius, x<=0.2): Taylor. */
static float tts_exp_neg(float x){
    return 1.0f - x*(1.0f - x*(0.5f - x*(0.166667f - x*0.0416667f)));
}

/* ---- phoneme parameter table ---- */
enum { TT_SIL, TT_VOWEL, TT_DIPH, TT_NASAL, TT_LIQUID, TT_FRIC_VL,
       TT_FRIC_VD, TT_PLOS_VL, TT_PLOS_VD, TT_AFFR_VL, TT_AFFR_VD, TT_HH };
struct tts_ph {
    short f1,f2,f3;      /* formant targets (Hz); locus for plosives */
    short g1,g2,g3;      /* diphthong end target (0 = none) */
    short b1,b2,b3;      /* bandwidths (Hz) */
    short dur;           /* base duration ms */
    short ff;            /* frication centre Hz */
    unsigned char type, vamp, namp; /* amps 0..100 */
};
/*            f1   f2   f3    g1   g2   g3   b1  b2  b3  dur   ff  type        vamp namp */
static const struct tts_ph tts_table[PH_COUNT] = {
 /*SIL*/ { 500,1400,2500,   0,   0,   0, 100,120,160,  60,   0, TT_SIL,      0,  0},
 /*AA */ { 730,1090,2440,   0,   0,   0,  80, 90,120, 125,   0, TT_VOWEL,  100,  0},
 /*AE */ { 660,1720,2410,   0,   0,   0,  80,100,120, 130,   0, TT_VOWEL,  100,  0},
 /*AH */ { 640,1190,2390,   0,   0,   0,  80, 90,120, 110,   0, TT_VOWEL,   95,  0},
 /*AO */ { 570, 840,2410,   0,   0,   0,  70, 90,120, 130,   0, TT_VOWEL,  100,  0},
 /*AW */ { 730,1090,2440, 440,1020,2240,  80, 90,120, 195,   0, TT_DIPH,   100,  0},
 /*AY */ { 730,1090,2440, 430,1800,2500,  80, 95,125, 195,   0, TT_DIPH,   100,  0},
 /*EH */ { 530,1840,2480,   0,   0,   0,  70,100,120, 115,   0, TT_VOWEL,   98,  0},
 /*ER */ { 490,1350,1690,   0,   0,   0,  70,100,140, 135,   0, TT_VOWEL,   95,  0},
 /*EY */ { 500,1800,2480, 390,1990,2550,  70,100,125, 175,   0, TT_DIPH,   98,  0},
 /*IH */ { 390,1990,2550,   0,   0,   0,  60,100,130,  95,   0, TT_VOWEL,   92,  0},
 /*IY */ { 270,2290,3010,   0,   0,   0,  60,100,130, 125,   0, TT_VOWEL,   92,  0},
 /*OW */ { 570, 840,2410, 440,1020,2240,  70, 90,120, 180,   0, TT_DIPH,   100,  0},
 /*OY */ { 570, 840,2410, 430,1800,2500,  70, 95,125, 195,   0, TT_DIPH,   100,  0},
 /*UH */ { 440,1020,2240,   0,   0,   0,  70, 90,120, 100,   0, TT_VOWEL,   95,  0},
 /*UW */ { 300, 940,2240,   0,   0,   0,  60, 90,120, 125,   0, TT_VOWEL,   95,  0},
 /*B  */ { 350, 800,2200,   0,   0,   0,  90,120,160,  70,1800, TT_PLOS_VD,  0, 52},
 /*CH */ { 350,2000,2600,   0,   0,   0, 100,130,170, 150,3400, TT_AFFR_VL,  0, 85},
 /*D  */ { 350,1700,2600,   0,   0,   0,  90,120,160,  70,2800, TT_PLOS_VD,  0, 52},
 /*DH */ { 350,1600,2600,   0,   0,   0,  90,120,160,  75,4500, TT_FRIC_VD, 56, 16},
 /*F  */ { 350,1100,2400,   0,   0,   0, 100,130,170, 105,4800, TT_FRIC_VL,  0, 40},
 /*G  */ { 350,2300,2700,   0,   0,   0,  90,120,160,  75,2600, TT_PLOS_VD,  0, 52},
 /*HH */ { 500,1400,2500,   0,   0,   0, 120,150,200,  75,   0, TT_HH,       0, 55},
 /*JH */ { 350,2000,2600,   0,   0,   0, 100,130,170, 140,3000, TT_AFFR_VD, 45, 65},
 /*K  */ { 350,2300,2700,   0,   0,   0,  90,120,160,  85,2600, TT_PLOS_VL,  0, 72},
 /*L  */ { 360,1300,2700,   0,   0,   0,  80,110,150,  92,   0, TT_LIQUID,  88,  0},
 /*M  */ { 250,1000,2500,   0,   0,   0,  80,250,400, 100,   0, TT_NASAL,   80,  0},
 /*N  */ { 250,1700,2600,   0,   0,   0,  80,250,400,  95,   0, TT_NASAL,   80,  0},
 /*NG */ { 250,2300,2700,   0,   0,   0,  80,250,400, 100,   0, TT_NASAL,   80,  0},
 /*P  */ { 350, 800,2200,   0,   0,   0,  90,120,160,  80,1800, TT_PLOS_VL,  0, 68},
 /*R  */ { 490,1350,1600,   0,   0,   0,  80,110,150,  85,   0, TT_LIQUID,  88,  0},
 /*S  */ { 350,1700,2600,   0,   0,   0, 100,130,170, 135,6200, TT_FRIC_VL,  0, 95},
 /*SH */ { 350,2000,2600,   0,   0,   0, 100,130,170, 140,3400, TT_FRIC_VL,  0, 88},
 /*T  */ { 350,1700,2600,   0,   0,   0,  90,120,160,  80,2800, TT_PLOS_VL,  0, 72},
 /*TH */ { 350,1600,2600,   0,   0,   0, 100,130,170,  90,6000, TT_FRIC_VL,  0, 30},
 /*V  */ { 350,1100,2400,   0,   0,   0,  90,120,160,  85,4500, TT_FRIC_VD, 56, 26},
 /*W  */ { 300, 700,2200,   0,   0,   0,  80,100,140,  70,   0, TT_LIQUID,  78,  0},
 /*Y  */ { 270,2300,3000,   0,   0,   0,  70,100,140,  65,   0, TT_LIQUID,  75,  0},
 /*Z  */ { 350,1700,2600,   0,   0,   0,  90,120,160, 95,5500, TT_FRIC_VD, 42, 58},
 /*ZH */ { 350,2000,2600,   0,   0,   0,  90,120,160, 120,3000, TT_FRIC_VD, 42, 58},
};

/* ---- segment list ---- */
#define TTS_MAX_PHONEMES 768
#define TTS_MAX_SEGS     640
#define TTS_MAX_SAMPLES  (45*TTS_SAMPLE_RATE)
struct tts_seg {
    int samples;
    float f1,f2,f3,b1,b2,b3,ff;
    float vamp;   /* glottal source amp 0..1 */
    float namp;   /* frication branch amp 0..1 */
    float camp;   /* noise into cascade (aspiration/burst) 0..1 */
    float f0;     /* Hz target */
    float tau;    /* formant smoothing time constant, ms */
    float fg2, fg3; /* F2/F3 gains relative to F1 (nasals damped) */
    float fmix;     /* frication: resonant weight (sibilants high) */
    int burst;    /* noise envelope decays fast (plosive release) */
};
struct tts_workspace {
    struct tts_seg segs[TTS_MAX_SEGS];
    unsigned char ph[TTS_MAX_PHONEMES];
};
#define TTS_WORKSPACE_NEEDED ((unsigned)sizeof(struct tts_workspace))

static int tts_add_seg(struct tts_seg *segs, int *ns,
                       const struct tts_seg *s){
    if(*ns>=TTS_MAX_SEGS) return -1;
    segs[(*ns)++]=*s;
    return 0;
}

/* Build segments from a g2p stream.  Returns segment count or -1. */
static int tts_build(const unsigned char *ph, int nph,
                     struct tts_seg *segs){
    int ns=0;
    /* phrase stats for declination: total voiced-ish duration first */
    struct tts_seg sil; 
    for(int i=0;i<(int)sizeof sil;i++) ((char*)&sil)[i]=0;
    sil.f1=500; sil.f2=1400; sil.f3=2500; sil.b1=100; sil.b2=120;
    sil.b3=160; sil.f0=TTS_F0_BASE; sil.tau=40; sil.samples=960; /*60ms*/
    if(tts_add_seg(segs,&ns,&sil)) return -1;

    int phrase_ms=0;      /* ms since last long pause (declination) */
    int word_initial=1;
    int question=0;
    for(int i=0;i<nph;i++){
        int b=ph[i];
        if(b==G2P_WORD_END){ word_initial=1; continue; }
        if(b==G2P_PAUSE_SHORT||b==G2P_PAUSE_LONG||b==G2P_PAUSE_QUESTION){
            struct tts_seg s=sil;
            s.samples=(b==G2P_PAUSE_SHORT?200:340)*16;
            s.f0=TTS_F0_END;
            if(tts_add_seg(segs,&ns,&s)) return -1;
            if(b!=G2P_PAUSE_SHORT){ phrase_ms=0; question=(b==G2P_PAUSE_QUESTION); }
            continue;
        }
        int id=G2P_ID(b), stress=G2P_STRESS(b);
        if(id>=PH_COUNT) continue;
        const struct tts_ph *p=&tts_table[id];
        /* lookahead: next real phoneme + phrase-final? */
        int nid=-1, phrase_final=1, word_final=0;
        for(int j=i+1;j<nph;j++){
            if(ph[j]==G2P_WORD_END){ word_final=1; continue; }
            if(ph[j]>=0xFB){ phrase_final=1; break; }
            nid=G2P_ID(ph[j]); phrase_final=0; break;
        }
        if(i==nph-1) phrase_final=1;
        int next_voiced = nid>=0 &&
            (tts_table[nid].type==TT_VOWEL||tts_table[nid].type==TT_DIPH||
             tts_table[nid].type==TT_NASAL||tts_table[nid].type==TT_LIQUID||
             tts_table[nid].type==TT_FRIC_VD||tts_table[nid].type==TT_PLOS_VD||
             tts_table[nid].type==TT_AFFR_VD);
        int wi=word_initial; word_initial=0;
        float dur=(float)p->dur*TTS_RATE*
            ((p->type==TT_VOWEL||p->type==TT_DIPH)?TTS_VOW_SCALE
                                                 :TTS_CONS_SCALE);
        float vamp=p->vamp/100.0f, namp=p->namp/100.0f;
        if(wi && p->type!=TT_VOWEL && p->type!=TT_DIPH){
            namp*=1.20f; if(namp>1) namp=1; dur*=1.12f;
        }
        float f1=p->f1,f2=p->f2,f3=p->f3;
        if(p->type==TT_VOWEL||p->type==TT_DIPH){
            if(stress==1){ dur*=1.18f; }
            else if(stress==2){ dur*=1.02f; vamp*=0.88f; }
            else { dur*=0.78f; vamp*=0.72f; }
            if(id==PH_AH&&stress==0){ /* schwa */
                f1=500; f2=1400; f3=2500; dur=70*TTS_RATE; vamp*=0.88f;
            }
            if(nid>=0&&next_voiced) dur*=1.12f;      /* pre-voiced lengthening */
            if(nid>=0&&!next_voiced&&tts_table[nid].type!=TT_SIL) dur*=0.92f;
            if(word_final) dur*=1.10f;
            if(phrase_final) dur*=1.45f;
        } else {
            if(word_final) dur*=1.15f;
            if(phrase_final) dur*=1.30f;
        }
        /* F0: declination over ~4 s phrase + stress accent */
        float decl=phrase_ms/4000.0f; if(decl>1) decl=1;
        float f0=TTS_F0_BASE+(TTS_F0_END-TTS_F0_BASE)*decl;
        if((p->type==TT_VOWEL||p->type==TT_DIPH)&&stress==1) f0*=1.16f;
        if((p->type==TT_VOWEL||p->type==TT_DIPH)&&stress==0) f0*=0.97f;
        if(phrase_final&&(p->type==TT_VOWEL||p->type==TT_DIPH))
            f0*=question?1.30f:0.90f;
        phrase_ms+=(int)dur;

        struct tts_seg s;
        for(int k=0;k<(int)sizeof s;k++) ((char*)&s)[k]=0;
        s.f1=f1; s.f2=f2; s.f3=f3; s.b1=p->b1; s.b2=p->b2; s.b3=p->b3;
        s.ff=(float)p->ff; s.f0=f0; s.tau=26; s.fg2=TTS_FG2; s.fg3=TTS_FG3;
        s.fmix=(id==PH_F||id==PH_TH)?0.30f:
               (id==PH_V||id==PH_DH)?0.85f:1.65f;
        if(p->type==TT_NASAL){ s.fg2=0.35f; s.fg3=0.18f; }
        if(p->type==TT_LIQUID){ s.fg2=0.55f; s.fg3=0.38f; }

        if(p->type==TT_PLOS_VL||p->type==TT_PLOS_VD||
           p->type==TT_AFFR_VL||p->type==TT_AFFR_VD){
            int vd=(p->type==TT_PLOS_VD||p->type==TT_AFFR_VD);
            int affr=(p->type==TT_AFFR_VL||p->type==TT_AFFR_VD);
            /* closure: silence, or low voicing bar for voiced */
            s.samples=(int)((vd?48:62)*TTS_RATE*TTS_CONS_SCALE)*16;
            s.vamp=vd?0.22f:0.0f; s.f1=220; s.tau=18;
            if(tts_add_seg(segs,&ns,&s)) return -1;
            /* release: burst (+aspiration) or frication for affricates */
            s.f1=f1; s.vamp=vd?0.30f:0.0f;
            s.namp=namp; s.camp=affr?0.10f:(vd?TTS_BURST_VD:TTS_BURST_VL);
            s.burst=affr?0:1; s.tau=14;
            float rel=(affr?(vd?105:115):(vd?34:46))*TTS_CONS_SCALE;
            s.samples=(int)(rel*TTS_RATE)*16;
            if(tts_add_seg(segs,&ns,&s)) return -1;
        } else if(p->type==TT_DIPH){
            s.vamp=vamp; s.samples=(int)(dur*0.42f)*16;
            if(tts_add_seg(segs,&ns,&s)) return -1;
            s.f1=p->g1; s.f2=p->g2; s.f3=p->g3;
            s.samples=(int)(dur*0.58f)*16; s.tau=55; /* glide */
            if(tts_add_seg(segs,&ns,&s)) return -1;
        } else if(p->type==TT_HH){
            /* aspiration shaped by the following vowel's formants */
            if(nid>=0&&(tts_table[nid].type==TT_VOWEL||
                        tts_table[nid].type==TT_DIPH)){
                s.f1=tts_table[nid].f1; s.f2=tts_table[nid].f2;
                s.f3=tts_table[nid].f3;
            }
            s.camp=0.50f; s.vamp=0; s.tau=20;
            s.samples=(int)dur*16;
            if(tts_add_seg(segs,&ns,&s)) return -1;
        } else if(p->type==TT_VOWEL && nid>=0 &&
                  tts_table[nid].type!=TT_VOWEL &&
                  tts_table[nid].type!=TT_DIPH &&
                  tts_table[nid].type!=TT_SIL && dur>70){
            /* vowel + locus glide into the consonant: the audible
             * F2 transition is the main place-of-articulation cue */
            s.vamp=vamp; s.samples=(int)(dur*0.62f)*16;
            if(tts_add_seg(segs,&ns,&s)) return -1;
            const struct tts_ph *np=&tts_table[nid];
            s.f1=f1+(300.0f-f1)*0.55f*TTS_LOCUS;
            s.f2=f2+((float)np->f2-f2)*0.62f*TTS_LOCUS;
            s.f3=f3+((float)np->f3-f3)*0.45f*TTS_LOCUS;
            s.vamp=vamp*0.92f; s.tau=30;
            s.samples=(int)(dur*0.38f)*16;
            if(tts_add_seg(segs,&ns,&s)) return -1;
        } else {
            s.vamp=vamp; s.namp=namp;
            if(p->type==TT_FRIC_VL||p->type==TT_FRIC_VD) s.tau=16;
            if(p->type==TT_NASAL) s.tau=16;
            s.samples=(int)dur*16;
            if(tts_add_seg(segs,&ns,&s)) return -1;
        }
    }
    struct tts_seg tail=sil; tail.samples=1600; tail.f0=TTS_F0_END;
    if(tts_add_seg(segs,&ns,&tail)) return -1;
    (void)question;
    return ns;
}

/* ---- renderer ---- */
struct tts_res { float a,b,c,y1,y2; };
static void tts_res_set(struct tts_res *r, float freq, float bw){
    if(freq<60) freq=60;
    if(freq>7600) freq=7600;
    if(bw<40) bw=40;
    if(bw>1200) bw=1200;
    float rad=tts_exp_neg(3.14159265f*bw/(float)TTS_SAMPLE_RATE);
    float th=2.0f*3.14159265f*freq/(float)TTS_SAMPLE_RATE;
    r->b=2.0f*rad*tts_cos(th);
    r->c=-rad*rad;
    /* peak-normalized: |H| ~ 1 at resonance, LF strongly rejected
     * (Klatt A=1-B-C passes DC at unity and peaks 5-25x, which in
     * cascade buried F2/F3 under F0 rumble -- measured, see docs) */
    float sn=tts_cos(th-1.5707963f);
    if(sn<0) sn=-sn;
    r->a=(1.0f-rad*rad)*sn;
}
static float tts_res_run(struct tts_res *r, float x){
    float y=r->a*x + r->b*r->y1 + r->c*r->y2;
    r->y2=r->y1; r->y1=y;
    return y;
}

static int tts_render(const struct tts_seg *segs, int ns,
                      tts_out_cb cb, void *ctx, volatile int *stop){
    /* smoothed parameters, start at first segment */
    float f1=segs[0].f1,f2=segs[0].f2,f3=segs[0].f3;
    float b1=segs[0].b1,b2=segs[0].b2,b3=segs[0].b3;
    float vamp=0,namp=0,camp=0,ff=4000,f0=TTS_F0_BASE;
    float fg2=TTS_FG2,fg3=TTS_FG3,fmix=1.65f;
    struct tts_res r1={0,0,0,0,0},r2={0,0,0,0,0},r3={0,0,0,0,0};
    struct tts_res r4={0,0,0,0,0},rn={0,0,0,0,0};
    float phase=0, src_lp=0, src_lp2=0, hp_lp=0, shelf_lp=0, noise_prev=0;
    unsigned rng=0x2545F491u;
    short chunk[256]; int cn=0, total=0;
    for(int si=0;si<ns;si++){
        const struct tts_seg *s=&segs[si];
        int done=0;
        while(done<s->samples){
            if(stop&&*stop) return -2;
            int frame=s->samples-done; if(frame>80) frame=80; /* 5 ms */
            float af=5.0f/(5.0f+s->tau*TTS_TAU_SCALE);         /* formant smoothing */
            float aa=0.55f;                        /* amp smoothing */
            f1+=(s->f1-f1)*af; f2+=(s->f2-f2)*af; f3+=(s->f3-f3)*af;
            b1+=(s->b1-b1)*af; b2+=(s->b2-b2)*af; b3+=(s->b3-b3)*af;
            vamp+=(s->vamp-vamp)*aa; namp+=(s->namp-namp)*aa;
            camp+=(s->camp-camp)*aa;
            fg2+=(s->fg2-fg2)*af; fg3+=(s->fg3-fg3)*af;
            fmix+=(s->fmix-fmix)*aa;
            if(s->ff>0) ff+=(s->ff-ff)*0.6f;
            f0+=(s->f0-f0)*0.35f;
            tts_res_set(&r1,f1,b1*TTS_BW_SCALE); tts_res_set(&r2,f2,b2*TTS_BW_SCALE);
            tts_res_set(&r3,f3,b3*TTS_BW_SCALE);
            tts_res_set(&r4,3500,280);
            tts_res_set(&rn,ff,ff>5000?1600:(ff>2800?1500:1100));
            for(int i=0;i<frame;i++,done++){
                /* glottal source: impulse train (flat harmonics, so
                 * the fundamental does not bury the formants) through
                 * a ~900 Hz one-pole tilt.  Scale compensates the
                 * low duty cycle; HP below removes the small DC. */
                phase+=f0/(float)TTS_SAMPLE_RATE;
                float g=0;
                if(phase>=1.0f){ phase-=1.0f; g=1.0f; }
                src_lp+=(g-src_lp)*TTS_TILT;
                src_lp2+=(src_lp-src_lp2)*TTS_TILT;
                float voice=src_lp2*34.0f*vamp;
                /* white noise (LCG) */
                rng=rng*1664525u+1013904223u;
                float noise=((int)(rng>>9)&0x7FFFFF)/4194304.0f-1.0f;
                float burst_env=1.0f;
                if(s->burst){
                    float t=(float)done/(float)(s->samples>0?s->samples:1);
                    burst_env=tts_exp_neg(3.2f*t);
                }
                float bank_in=voice + noise*camp*0.35f*burst_env
                              + noise*vamp*TTS_BREATH; /* breath */
                float y=tts_res_run(&r1,bank_in)
                      + fg2*tts_res_run(&r2,bank_in)
                      + fg3*tts_res_run(&r3,bank_in)
                      + 0.18f*tts_res_run(&r4,bank_in);
                /* frication: noise resonator + highpass emphasis */
                float fn=tts_res_run(&rn,noise);
                float hp=noise-noise_prev; noise_prev=noise;
                float fric=(fn*fmix+hp*(fmix<1.0f?0.45f:0.35f))*namp*burst_env;
                float out=y*TTS_GAIN_V + fric*TTS_GAIN_N;
                /* DC/rumble block (~70 Hz one-pole highpass) */
                hp_lp+=(out-hp_lp)*0.028f;
                float rad=out-hp_lp;
                shelf_lp+=(rad-shelf_lp)*0.35f;
                rad+=TTS_HF*(rad-shelf_lp);
                /* soft limit: |y|<=0.95 by construction */
                float x=rad*1.15f;
                float lim=x/(1.0f+tts_fabs(x)*0.55f);
                if(lim>0.95f) lim=0.95f;
                if(lim<-0.95f) lim=-0.95f;
                chunk[cn++]=(short)(lim*32767.0f);
                if(cn==256){
                    if(cb(ctx,chunk,cn)) return -2;
                    total+=cn; cn=0;
                    if(total>TTS_MAX_SAMPLES) return total;
                    if(stop&&*stop) return -2;
                }
            }
        }
    }
    if(cn>0){ if(cb(ctx,chunk,cn)) return -2; total+=cn; }
    return total;
}

static int tts_speak_ex(const char *text, const unsigned char *dict,
                        unsigned dict_len, tts_out_cb cb, void *ctx,
                        volatile int *stop,
                        void *workspace, unsigned workspace_len){
    if(!text||!cb||!workspace||workspace_len<TTS_WORKSPACE_NEEDED)
        return -1;
    struct tts_workspace *ws=(struct tts_workspace*)workspace;
    int nph=g2p_text(dict,dict_len,text,ws->ph,TTS_MAX_PHONEMES);
    if(nph<=0) return -1;
    int ns=tts_build(ws->ph,nph,ws->segs);
    if(ns<=0) return -1;
    return tts_render(ws->segs,ns,cb,ctx,stop);
}

static int tts_phonemes_ex(const char *text, const unsigned char *dict,
                           unsigned dict_len, char *out, int out_cap,
                           void *workspace, unsigned workspace_len){
    if(!text||!out||out_cap<2||!workspace||
       workspace_len<TTS_WORKSPACE_NEEDED) return -1;
    struct tts_workspace *ws=(struct tts_workspace*)workspace;
    int nph=g2p_text(dict,dict_len,text,ws->ph,TTS_MAX_PHONEMES);
    if(nph<0) return -1;
    int n=0;
    for(int i=0;i<nph;i++){
        int b=ws->ph[i];
        const char *tok; char tmp[8];
        if(b==G2P_WORD_END) tok="|";
        else if(b==G2P_PAUSE_SHORT) tok=",";
        else if(b==G2P_PAUSE_LONG) tok=".";
        else if(b==G2P_PAUSE_QUESTION) tok="?";
        else {
            const char *nm=g2p_phoneme_name(G2P_ID(b));
            int j=0; while(nm[j]&&j<5){ tmp[j]=nm[j]; j++; }
            if(g2p_is_vowel(G2P_ID(b))) tmp[j++]=(char)('0'+G2P_STRESS(b));
            tmp[j]=0; tok=tmp;
        }
        int tl=0; while(tok[tl]) tl++;
        if(n+tl+2>out_cap) return -1;
        if(n) out[n++]=' ';
        for(int j=0;j<tl;j++) out[n++]=tok[j];
    }
    out[n]=0;
    return n;
}

#ifdef TTS_HOST_STATIC
static struct tts_workspace tts_host_ws;
static int tts_speak(const char *text, const unsigned char *dict,
                     unsigned dict_len, tts_out_cb cb, void *ctx,
                     volatile int *stop){
    return tts_speak_ex(text,dict,dict_len,cb,ctx,stop,
                        &tts_host_ws,TTS_WORKSPACE_NEEDED);
}
static int tts_phonemes(const char *text, const unsigned char *dict,
                        unsigned dict_len, char *out, int out_cap){
    return tts_phonemes_ex(text,dict,dict_len,out,out_cap,
                           &tts_host_ws,TTS_WORKSPACE_NEEDED);
}
#endif /* TTS_HOST_STATIC */

#endif /* NOEMA_TTS_H */
