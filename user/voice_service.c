/* Noema voice service cell (v1.7 "Voice & Language").
 * One ring-3 SSE cell, two modes chosen by pack name at spawn:
 *   whisper-tiny-en -> English ASR (user/whisper.h, MIT weights pack
 *                      mapped RO shared at USER_SHARED_VA)
 *   g2p-dict        -> English formant TTS (user/tts.h + user/g2p.h,
 *                      CMUdict-derived dictionary blob RO shared;
 *                      always-available fallback, no model pack)
 *   kokoro-82m      -> Kokoro quality TTS (user/kokoro/, same
 *                      StyleTTS2 family, 8 voices, catalogue-
 *                      optional pack, RAM-gated by router)
 *   kitten-nano     -> KittenTTS nano native TTS (user/kitten/,
 *                      own C StyleTTS2-class runtime, no ONNX;
 *                      single SHA-256-section-verified pack RO
 *                      shared, chunked synth, 8 voices, speed)
 * The cell holds only the ai-agent principal (READ+EXEC+IPC): no
 * objects, no network, no kernel memory. Microphone gating, sensor
 * indicator and audit live in kernel voice_cmd.c (sensor_start
 * RIGHT_MIC); this cell only ever sees audio the kernel streams it
 * after that gate, and text the user asked to speak. Transcript and
 * synthesized audio are untrusted data back to the kernel.
 *
 * IPC (binary-safe, <=1600 B msgs):
 *   PING -> PONG
 *   ASR:  "AUD <req> <total_samples>" then "DAT <req> <seq> <pcm16...>"
 *         (kernel waits for "ACK <req> <seq>" every 4 chunks),
 *         "AUDEND <req>" -> "TXT <req> <utf8>"... "END <req> <ticks>"
 *         or "ERR <req> <code>"
 *   TTS:  "SAY <req> <text>" (formant) or
 *         "SAY <req> <voice> <speed_milli> <text>" (kitten)
 *         -> "PCM <req> <seq> <pcm16...>"...
 *         "END <req> <samples> <rate> <ticks>" or "ERR <req> <code>".
 *         "STOP <req>" during synthesis aborts (barge-in); END then
 *         reports samples actually sent.
 * Audio is 16 kHz mono PCM16 both ways (VM file-audio path; no mic
 * or speaker hardware is claimed). ASR input capped at 30 s. */
#include "packrt.h"
#include "whisper.h"
#include "g2p.h"
#include "tts.h"
#include "kitten/kitten.h"
#include "kokoro/kokoro.h"

#define VOICE_MAX_SAMPLES (30*16000)
#define VOICE_ARENA_OFF 0x1000u

/* All mutable state in the arena: code pages are read-only. */
struct voice_state {
    char name[32];
    int mode; /* 1=asr 2=formant 3=kitten 4=kokoro */
    struct kitten_state kitten;
    struct kokoro_state kokoro;
    unsigned char *arena_base; unsigned arena_cap, arena_used;
    void *arena_root;
    Whisper *whisper;
    const unsigned char *dict;
    unsigned dict_len;
    float *samples;      /* demand region */
    unsigned nsamples, expected;
    int req, peer, pcm_seq;
    unsigned pcm_sent;
    volatile int stop;
    char text[4096];
    char msg[1600];
};
static struct voice_state *VS(void){
    return (struct voice_state*)(USER_ARENA+0x100);
}
#define v_name (VS()->name)
#define v_mode (VS()->mode)
#define v_whisper (VS()->whisper)
#define v_dict (VS()->dict)
#define v_dict_len (VS()->dict_len)
#define v_samples (VS()->samples)
#define v_nsamples (VS()->nsamples)
#define v_expected (VS()->expected)
#define v_req (VS()->req)
#define v_peer (VS()->peer)
#define v_pcm_seq (VS()->pcm_seq)
#define v_pcm_sent (VS()->pcm_sent)
#define v_stop (VS()->stop)

static int v_starts(const char *s,const char *pfx){
    while(*pfx){ if(*s++!=*pfx++) return 0; }
    return 1;
}
static int v_parse_int(const char **p){
    while(**p==' ') (*p)++;
    int sign=1,v=0;
    if(**p=='-'){ sign=-1; (*p)++; }
    while(**p>='0'&&**p<='9'){ v=v*10+(**p-'0'); (*p)++; }
    return sign*v;
}
/* IPC queue is 8 deep: retry on full (-6) instead of dropping
 * audio/transcript chunks; kernel drains concurrently. STOP is
 * still honoured via v_stop checks in the TTS callback. */
static int send_retry(int dst,const char *buf,int len){
    for(int i=0;i<30000;i++){
        int rc=svc_send(dst,buf,len);
        if(rc!=-6) return rc;
        if(v_stop) return rc;
        sleep_ticks(1);
    }
    return -6;
}
static void send_tag(const char *tag,int req){
    char msg[64]; int pos=0;
    append_str(msg,&pos,tag); append_int(msg,&pos,req);
    send_retry(v_peer,msg,pos);
}
static void send_err(int req,int code){
    char msg[64]; int pos=0;
    append_str(msg,&pos,"ERR "); append_int(msg,&pos,req);
    msg[pos++]=' '; append_int(msg,&pos,code);
    send_retry(v_peer,msg,pos);
}

/* Kitten runtime hooks: STOP poll (mid-chunk barge-in) + arena
 * allocator for the int8 prepared-weight cache (x86_64 VNNI path;
 * i686 cell compiles it out and runs fp32). */
int kitten_stop_poll(void){
    if(v_stop) return 1;
    /* drain queued spawn PINGs so STOP behind them is seen */
    for(int i=0;i<8;i++){
        char msg[64];
        int m=svc_recv(msg,sizeof msg-1,0);
        if(m<=0) break;
        msg[m]=0;
        if(v_starts(msg,"STOP")){ v_stop=1; break; }
    }
    return v_stop;
}
void kitten_stage(int stage){
    if(v_mode==4){ print("[kokoro] stage "); print_int(stage); print("\n"); }
}
void *kitten_arena_alloc(size_t n){
    struct voice_state *vs=VS();
    unsigned off=(vs->arena_used+15u)&~15u;
    if(off+n>vs->arena_cap) return NULL;
    vs->arena_used=off+(unsigned)n;
    return vs->arena_base+off;
}
void *kitten_arena_root(size_t n){
    struct voice_state *vs=VS();
    if(!vs->arena_root) vs->arena_root=kitten_arena_alloc(n);
    return vs->arena_root;
}

/* ---- TTS output streaming ---- */
static int tts_cb(void *ctx,const short *pcm,int n){
    (void)ctx;
    /* poll STOP (barge-in) between chunks */
    char msg[64];
    int m=svc_recv(msg,sizeof msg-1,0);
    if(m>0){
        msg[m]=0;
        if(v_starts(msg,"STOP")) v_stop=1;
    }
    if(v_stop) return 1;
    int off=0;
    while(off<n){
        char out[1600]; int pos=0;
        append_str(out,&pos,"PCM "); append_int(out,&pos,v_req);
        out[pos++]=' '; append_int(out,&pos,v_pcm_seq++);
        out[pos++]=' ';
        int room=(int)sizeof out-pos;
        int take=n-off; if(take>room/2) take=room/2;
        memcpy(out+pos,pcm+off,(unsigned)take*2);
        send_retry(v_peer,out,pos+take*2);
        v_pcm_sent+=(unsigned)take;
        off+=take;
    }
    return 0;
}

static void handle_say(int sender,char *msg){
    const char *p=msg+4;
    int req=v_parse_int(&p);
    while(*p==' ') p++;
    v_peer=sender; v_req=req; v_stop=0; v_pcm_seq=0; v_pcm_sent=0;
    if(v_mode==3||v_mode==4){
        /* SAY <req> <voice> <speed_milli> <text> */
        char voice[32]; int vi=0;
        while(*p&&*p!=' '&&vi<31) voice[vi++]=*p++;
        voice[vi]=0;
        int speed_milli=v_parse_int(&p);
        while(*p==' ') p++;
        if(speed_milli<=0) speed_milli=1000;
        int t0=ticks();
        int rc=v_mode==4?
            kokoro_speak(&VS()->kokoro,voice,speed_milli/1000.0f,
                         p,tts_cb,0):
            kitten_speak(&VS()->kitten,voice,speed_milli/1000.0f,
                         p,tts_cb,0);
        if(rc!=0&&rc!=-2){ send_err(req,rc); return; }
        if(rc==-2) v_stop=1;
        char out[96]; int pos=0;
        append_str(out,&pos,"END "); append_int(out,&pos,req);
        out[pos++]=' '; append_int(out,&pos,(int)v_pcm_sent);
        out[pos++]=' '; append_int(out,&pos,16000);
        out[pos++]=' '; append_int(out,&pos,ticks()-t0);
        out[pos++]=' '; append_int(out,&pos,v_stop?1:0);
        send_retry(sender,out,pos);
        return;
    }
    if(v_mode!=2){ send_err(req,-20); return; }
    int t0=ticks();
    int rc=tts_speak_ex(p,v_dict,v_dict_len,tts_cb,0,&VS()->stop,
                        (void*)USER_DEMAND_VA,TTS_WORKSPACE_NEEDED);
    char out[96]; int pos=0;
    if(rc==-1){ send_err(req,rc); return; }
    if(rc==-2) v_stop=1;
    append_str(out,&pos,"END "); append_int(out,&pos,req);
    out[pos++]=' '; append_int(out,&pos,(int)v_pcm_sent);
    out[pos++]=' '; append_int(out,&pos,TTS_SAMPLE_RATE);
    out[pos++]=' '; append_int(out,&pos,ticks()-t0);
    out[pos++]=' '; append_int(out,&pos,v_stop?1:0);
    send_retry(sender,out,pos);
}

static void handle_aud(int sender,char *msg){
    const char *p=msg+4;
    int req=v_parse_int(&p);
    int total=v_parse_int(&p);
    v_peer=sender; v_req=req; v_nsamples=0;
    if(v_mode!=1||total<320||total>VOICE_MAX_SAMPLES){
        v_expected=0; send_err(req,-21); return;
    }
    v_expected=(unsigned)total;
    send_tag("RDY ",req);
}
static void handle_dat(int sender,char *msg,int len){
    /* "DAT <req> <seq> <binary pcm16>" — header is space-terminated
     * three times; binary may contain spaces/NULs. */
    const char *p=msg+4;
    int req=v_parse_int(&p);
    int seq=v_parse_int(&p);
    if(*p==' ') p++;
    int hdr=(int)(p-msg);
    int bytes=len-hdr;
    if(bytes<0) bytes=0;
    int nsamp=bytes/2;
    v_peer=sender;
    if(v_mode!=1||req!=v_req||!v_expected){
        send_err(req,-22); return;
    }
    for(int i=0;i<nsamp;i++){
        if(v_nsamples>=v_expected) break;
        short s; memcpy(&s,p+i*2,2);
        v_samples[v_nsamples++]=(float)s/32768.0f;
    }
    if((seq&3)==3||v_nsamples>=v_expected){
        char out[64]; int pos=0;
        append_str(out,&pos,"ACK "); append_int(out,&pos,req);
        out[pos++]=' '; append_int(out,&pos,seq);
        send_retry(sender,out,pos);
    }
}
static void handle_audend(int sender,char *msg){
    const char *p=msg+7;
    int req=v_parse_int(&p);
    v_peer=sender;
    if(v_mode!=1||req!=v_req||!v_expected){ send_err(req,-23); return; }
    /* VAD gate: silence hallucinates on tiny models; refuse quietly */
    double acc=0;
    for(unsigned i=0;i<v_nsamples;i++){
        double x=v_samples[i]; acc+=x*x;
    }
    double rms=v_nsamples?acc/v_nsamples:0;
    int t0=ticks();
    if(rms<1e-6){ /* RMS < 0.001 */
        char out[64]; int pos=0;
        append_str(out,&pos,"END "); append_int(out,&pos,req);
        out[pos++]=' '; append_int(out,&pos,0);
        out[pos++]=' '; append_int(out,&pos,ticks()-t0);
        append_str(out,&pos," silence");
        send_retry(sender,out,pos);
        v_expected=0; return;
    }
    char *text=VS()->text;
    print("[voice] transcribing\n");
    int rc=whisper_transcribe(v_whisper,v_samples,v_nsamples,
                              text,4096);
    if(rc!=0){ send_err(req,rc); v_expected=0; return; }
    int tl=0; while(text[tl]) tl++;
    int off=0;
    while(off<tl){
        char out[1600]; int pos=0;
        append_str(out,&pos,"TXT "); append_int(out,&pos,req);
        out[pos++]=' ';
        int take=tl-off; if(take>1400) take=1400;
        memcpy(out+pos,text+off,(unsigned)take);
        svc_send(sender,out,pos+take);
        off+=take;
    }
    char out[64]; int pos=0;
    append_str(out,&pos,"END "); append_int(out,&pos,req);
    out[pos++]=' '; append_int(out,&pos,tl);
    out[pos++]=' '; append_int(out,&pos,ticks()-t0);
    send_retry(sender,out,pos);
    v_expected=0;
}

static void cell_main(void);
__attribute__((used)) static void cell_exit_trampoline(void){
    exit(0);
    for(;;){}
}
__attribute__((naked,section(".text._start")))
void _start(void){
    __asm__ volatile("call cell_main\n\t"
                     "call cell_exit_trampoline\n\t"
                     "ud2\n\t");
}
__attribute__((used)) static void cell_main(void){
    struct pack_launch *cfg=(struct pack_launch*)USER_ARENA;
    if(cfg->magic!=PACK_LAUNCH_MAGIC){
        print("[voice] bad launch config\n"); exit(15);
    }
    memset(VS(),0,sizeof(struct voice_state));
    s_copy(v_name,cfg->name,32);
    const unsigned char *pack=(const unsigned char*)USER_SHARED_VA;
    if(!strcmp(v_name,"whisper-tiny-en")){
        v_mode=1;
        void *arena=(void*)(USER_DEMAND_VA);
        unsigned need=whisper_arena_needed();
        if(need>cfg->demand_cap){
            print("[voice] asr arena exceeds quota\n"); exit(11);
        }
        int rc=whisper_init(&v_whisper,pack,cfg->pack_len,arena,
                            cfg->demand_cap);
        if(rc!=0){
            print("[voice] whisper pack rejected code ");
            print_int(rc); print(" - service not started\n");
            exit(10);
        }
        v_samples=(float*)(USER_DEMAND_VA+need);
        if(need+VOICE_MAX_SAMPLES*4u>cfg->demand_cap){
            print("[voice] asr sample buffer exceeds quota\n");
            exit(11);
        }
    }else if(!strcmp(v_name,"g2p-dict")){
        v_mode=2;
        v_dict=pack; v_dict_len=cfg->pack_len;
        if(g2p_dict_count(v_dict,v_dict_len)<=0){
            print("[voice] g2p dictionary rejected - not started\n");
            exit(10);
        }
    }else if(!strcmp(v_name,"kokoro-82m")){
        v_mode=4;
        unsigned need=kokoro_demand_needed();
        if(need>cfg->demand_cap){
            print("[voice] kokoro arena exceeds quota\n"); exit(11);
        }
        int rc=kokoro_init(&VS()->kokoro,pack,cfg->pack_len,
                           (void*)USER_DEMAND_VA_BIG,cfg->demand_cap);
        if(rc!=0){
            print("[voice] kokoro pack rejected code ");
            print_int(rc); print(" - service not started\n");
            exit(10);
        }
        print("[voice] kokoro cpu vnni=");
        print_int(kitten_cpu_vnni());
        print(" ssse3="); print_int(kitten_cpu_ssse3());
        print("\n");
        VS()->arena_base=(unsigned char*)(USER_DEMAND_VA_BIG+need);
        VS()->arena_cap=cfg->demand_cap-need;
        VS()->arena_used=0;
    }else if(!strcmp(v_name,"kitten-nano")){
        v_mode=3;
        unsigned need=kitten_demand_needed();
        if(need>cfg->demand_cap){
            print("[voice] kitten arena exceeds quota\n"); exit(11);
        }
        int rc=kitten_init(&VS()->kitten,pack,cfg->pack_len,
                           (void*)USER_DEMAND_VA,cfg->demand_cap);
        if(rc!=0){
            print("[voice] kitten pack rejected code ");
            print_int(rc); print(" - service not started\n");
            exit(10);
        }
        print("[voice] kitten cpu vnni=");
        print_int(kitten_cpu_vnni());
        print(" ssse3="); print_int(kitten_cpu_ssse3());
        print("\n");
        VS()->arena_base=(unsigned char*)(USER_DEMAND_VA+need);
        VS()->arena_cap=cfg->demand_cap-need;
        VS()->arena_used=0;
    }else{
        print("[voice] unknown voice pack '"); print(v_name);
        print("'\n"); exit(12);
    }
    print("[voice] service ready: "); print(v_name);
    print(v_mode==1?" (asr en, ring 3)\n":
          v_mode==4?" (tts en kokoro-82m native, ring 3)\n":
          v_mode==3?" (tts en kitten-nano native, ring 3)\n":
                    " (tts en formant, ring 3)\n");
    for(;;){
        char *msg=VS()->msg;
        int n=svc_recv(msg,1599,1000);
        if(n<=0) continue;
        msg[n]=0;
        int sender=svc_sender();
        if(v_starts(msg,"PING")) svc_send(sender,"PONG",4);
        else if(v_starts(msg,"AUDEND ")) handle_audend(sender,msg);
        else if(v_starts(msg,"AUD ")) handle_aud(sender,msg);
        else if(v_starts(msg,"DAT ")) handle_dat(sender,msg,n);
        else if(v_starts(msg,"SAY ")) handle_say(sender,msg);
        else if(v_starts(msg,"STOP")) v_stop=1;
    }
}
