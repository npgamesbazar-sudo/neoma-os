/* Noema voice commands (v1.7 "Voice & Language").
 * English ASR (Whisper-tiny.en pack) + English formant TTS (own
 * G2P dictionary pack) in a ring-3 voice cell whose blob lives on
 * disk at LBA 10240 (hash-verified before spawn, like the QuickJS
 * renderer) because the kernel slot has no room for it.
 * VM file-audio path, honestly: no mic/speaker hardware. Input WAV
 * is read from the download region (LBA 14336); synthesized WAV is
 * written back there. The microphone gate is real regardless:
 * listen requires sensor_start(RIGHT_MIC) (default-deny, audited,
 * top-bar indicator lit while live, revoke/expiry kills session).
 * Transcript is untrusted data: stored as an object and only run
 * as an intention after explicit `voice confirm` (same compiler/
 * validator/approval path as typed intentions). Speech out only
 * on explicit user action; `voice stop`/GUI stop = barge-in.
 * Nepali speech is NOT shipped (no permissive profile-fitting
 * model; see docs/MODELS.md v1.8 path). Voice cloning not shipped.
 * v1.8.1: Kitten nano native TTS (kitten-nano pack, user/kitten/)
 * is the default speak engine when installed (router rank 60);
 * formant+g2p-dict remains the pack-absent fallback. Same cell,
 * same ai-agent principal, no new rights.
 * Kokoro quality voice (kokoro-82m pack, user/kokoro/, rank 70)
 * is picked only when installed AND the RAM budget fits its
 * 640 MiB catalogue profile; otherwise Kitten/formant fallback
 * with the reason shown in voice status. --engine overrides. */
#include "kernel.h"
#include "syscall.h"
#include "tls.h"
#if __has_include("voice_hash.h")
# include "voice_hash.h"
#endif
#ifndef VOICE_SHA256_HEX
# define VOICE_SHA256_HEX ""
# define VOICE_BYTES 0
#endif
#define VOICE_LBA 10240u       /* 1 MiB cell blob, clear of objects */
#define AUDIO_LBA 14336u       /* download region: WAV in/out */
#define AUDIO_MAX_BYTES (1024u*1024u)
#define VOICE_MAX_SAMPLES (30*16000)

static u8 *voice_blob;
static int voice_blob_len=-1;
static char pending_transcript[1024];
static volatile int voice_stop_flag;
static int voice_cell_pid=-1;

void voice_stop_request(void){ voice_stop_flag=1; }

static void hex32(const u8 *d,char *out){
    static const char *h="0123456789abcdef";
    for(int i=0;i<32;i++){ out[i*2]=h[d[i]>>4]; out[i*2+1]=h[d[i]&15]; }
    out[64]=0;
}
static int voice_load_blob(void){
    if(voice_blob_len>=0) return voice_blob_len;
    voice_blob_len=0;
    if(VOICE_BYTES<=0||VOICE_BYTES>1024*1024){
        kprintf("[voice] voice cell not built into this image\n");
        return 0;
    }
    if(!voice_blob) voice_blob=kmalloc(VOICE_BYTES+512);
    if(!voice_blob) return 0;
    u32 sectors=(VOICE_BYTES+511)/512,done=0;
    while(done<sectors){
        u32 chunk=sectors-done>255?255:sectors-done;
        if(ata_read(VOICE_LBA+done,(u8)chunk,
                    voice_blob+done*512)!=0){
            kprintf("[voice] voice cell disk read failed\n");
            return 0;
        }
        done+=chunk;
    }
    struct sha256_ctx ctx; u8 digest[32]; char hex[65];
    noema_sha256_init(&ctx);
    noema_sha256_update(&ctx,voice_blob,VOICE_BYTES);
    noema_sha256_final(&ctx,digest);
    hex32(digest,hex);
    if(strcmp(hex,VOICE_SHA256_HEX)!=0){
        kprintf("[voice] voice cell hash mismatch - refusing spawn\n");
        audit_log(PR_KERNEL,"voice cell hash mismatch",0);
        return 0;
    }
    voice_blob_len=VOICE_BYTES;
    return voice_blob_len;
}
static int my_pid(void){ return current_task?current_task->id:0; }
static int wait_msg(int pid,char *buf,u32 max,u32 timeout_ticks){
    u32 deadline=ticks+timeout_ticks;
    for(;;){
        int n=ai_ipc_take(my_pid(),pid,buf,max);
        if(n>=0&&strcmp(buf,"PONG")==0) continue; /* spawn handshake */
        if(n>=0) return n;
        if(pid<0||tasks[pid].state==TASK_DEAD||
           tasks[pid].state==TASK_UNUSED) return -2;
        if((i32)(ticks-deadline)>=0) return -1;
        sleep_ticks(2);
    }
}
/* Enqueue with retry: spawn PINGs can fill the cell's 8-deep IPC
 * queue, and a silently dropped SAY/AUD hangs the command until
 * its deadline. Bounded by cell death. */
static int enqueue_retry(int pid,const char *msg,u32 len){
    while(ipc_enqueue(pid,my_pid(),msg,len)!=0){
        if(tasks[pid].state==TASK_DEAD||
           tasks[pid].state==TASK_UNUSED) return -1;
        sleep_ticks(2);
    }
    return 0;
}
static int voice_spawn(const char *pack,u32 demand_cap){
    if(!pack_find(pack)){
        kprintf("[voice] pack '%s' not installed (AI image / ai pull)\n",
                pack);
        return -1;
    }
    int len=voice_load_blob();
    if(!len) return -1;
    int pid=pack_spawn_voice(pack,voice_blob,(u32)len,demand_cap);
    if(pid<0){
        kprintf("[voice] could not spawn voice cell for %s\n",pack);
        return -1;
    }
    voice_cell_pid=pid;
    char buf[128];
    u32 deadline=ticks+100*600; /* pack CRC under TCG can crawl */
    u32 next=0;
    while((i32)(ticks-deadline)<0){
        if(tasks[pid].state==TASK_DEAD||
           tasks[pid].state==TASK_UNUSED) break;
        if(ticks>=next){
            ipc_enqueue(pid,my_pid(),"PING",4); next=ticks+50;
        }
        int n=ai_ipc_take(my_pid(),pid,buf,sizeof buf);
        if(n>=0&&strcmp(buf,"PONG")==0) return pid;
        sleep_ticks(2);
    }
    kprintf("[voice] voice cell did not become ready\n");
    task_kill(pid); voice_cell_pid=-1;
    return -1;
}
static void voice_kill(int pid){
    if(pid>=0) task_kill(pid);
    if(voice_cell_pid==pid) voice_cell_pid=-1;
}

/* ---- WAV in (download region) ---- */
static u32 rd32le(const u8 *p){
    return (u32)p[0]|((u32)p[1]<<8)|((u32)p[2]<<16)|((u32)p[3]<<24);
}
static u32 rd16le(const u8 *p){ return (u32)p[0]|((u32)p[1]<<8); }
/* Returns malloc'd 16kHz mono PCM16 + count, or NULL with message. */
static i16 *wav_load(u32 *out_n){
    u8 *raw=kmalloc(AUDIO_MAX_BYTES);
    if(!raw) return NULL;
    u32 sectors=AUDIO_MAX_BYTES/512;
    for(u32 done=0;done<sectors;){
        u32 chunk=sectors-done>255?255:sectors-done;
        if(ata_read(AUDIO_LBA+done,(u8)chunk,raw+done*512)!=0){
            kfree(raw); kprintf("[voice] audio region read failed\n");
            return NULL;
        }
        done+=chunk;
    }
    if(memcmp(raw,"RIFF",4)||memcmp(raw+8,"WAVE",4)){
        kfree(raw);
        kprintf("[voice] no WAV in audio region (LBA %u); "
                "write a 16-bit PCM WAV there first\n",AUDIO_LBA);
        return NULL;
    }
    u32 rate=0,channels=0,bits=0,fmt=0;
    const u8 *data=NULL; u32 data_len=0;
    u32 off=12;
    while(off+8<=AUDIO_MAX_BYTES){
        u32 clen=rd32le(raw+off+4);
        if(off+8+clen>AUDIO_MAX_BYTES) break;
        if(!memcmp(raw+off,"fmt ",4)&&clen>=16){
            fmt=rd16le(raw+off+8); channels=rd16le(raw+off+10);
            rate=rd32le(raw+off+12); bits=rd16le(raw+off+22);
        }else if(!memcmp(raw+off,"data",4)){
            data=raw+off+8; data_len=clen;
        }
        off+=8+clen+((clen&1)?1:0);
        if(data&&rate) break;
    }
    if(fmt!=1||bits!=16||!channels||channels>2||!rate||
       rate<8000||rate>48000||!data||data_len<640){
        kfree(raw);
        kprintf("[voice] unsupported WAV (need PCM16 mono/stereo "
                "8-48kHz); fmt=%u bits=%u ch=%u rate=%u\n",
                fmt,bits,channels,rate);
        return NULL;
    }
    u32 frames=data_len/(2*channels);
    u32 out_n64=(frames/rate)*16000+((frames%rate)*16000)/rate;
    if(out_n64>VOICE_MAX_SAMPLES){
        kprintf("[voice] clip longer than 30s; using first 30s\n");
        out_n64=VOICE_MAX_SAMPLES;
    }
    i16 *out=kmalloc(out_n64*2+2);
    if(!out){ kfree(raw); return NULL; }
    u64 acc=0; u32 step=(rate<<16)/16000;
    for(u32 i=0;i<out_n64;i++){
        u32 src=(u32)(acc>>16); acc+=step;
        if(src>=frames) src=frames-1;
        i32 acc=0;
        for(u32 c=0;c<channels;c++){
            const u8 *p=data+(src*channels+c)*2;
            acc+=(i16)rd16le(p);
        }
        out[i]=(i16)(acc/(i32)channels);
    }
    kfree(raw);
    *out_n=out_n64;
    kprintf("[voice] wav %u Hz ch=%u -> %u samples @16kHz\n",
            rate,channels,out_n64);
    return out;
}

static int voice_listen(void){
    if(sensor_start(RIGHT_MIC,"voice listen (file audio)")!=0){
        kprintf("[voice] microphone denied (default-deny, audited). "
                "Grant in AI > Permissions or: voice mic grant 60\n");
        return -1;
    }
    u32 n=0;
    i16 *pcm=wav_load(&n);
    if(!pcm){ sensor_stop(RIGHT_MIC); return -1; }
    int pid=voice_spawn("whisper-tiny-en",96u*1024*1024);
    if(pid<0){ kfree(pcm); sensor_stop(RIGHT_MIC); return -1; }
    audit_log(PR_AI,"voice listen started",1);
    char msg[1600];
    int mlen=snprintf(msg,sizeof msg,"AUD 1 %u",n);
    if(enqueue_retry(pid,msg,(u32)mlen)!=0){ voice_kill(pid); kfree(pcm); sensor_stop(RIGHT_MIC); return -1; }
    char buf[1600];
    int rc=wait_msg(pid,buf,sizeof buf,100*120);
    if(rc<0||strncmp(buf,"RDY",3)){
        kprintf("[voice] asr cell not ready for audio (%s)\n",
                rc<0?"timeout":buf);
        voice_kill(pid); kfree(pcm); sensor_stop(RIGHT_MIC);
        return -1;
    }
    u32 sent=0; int seq=0, aborted=0;
    while(sent<n){
        if(!(sensor_active_mask()&RIGHT_MIC)){
            kprintf("[voice] microphone revoked/expired - "
                    "session killed\n");
            aborted=1; break;
        }
        int pos=snprintf(msg,sizeof msg,"DAT 1 %d ",seq);
        u32 take=n-sent; if(take>700) take=700;
        memcpy(msg+pos,pcm+sent,take*2);
        while(ipc_enqueue(pid,my_pid(),msg,(u32)pos+take*2)!=0){
            if(wait_msg(pid,buf,sizeof buf,100*30)<0){ aborted=1; break; }
        }
        if(aborted) break;
        sent+=take; seq++;
        if(seq%50==0) kprintf("[voice] streamed %u/%u samples\n",sent,n);
        if((seq&3)==0&&sent<n){
            if(wait_msg(pid,buf,sizeof buf,100*120)<0){
                kprintf("[voice] asr stream ack timeout\n");
                aborted=1; break;
            }
        }
    }
    kfree(pcm);
    if(aborted){ voice_kill(pid); sensor_stop(RIGHT_MIC); return -1; }
    enqueue_retry(pid,"AUDEND 1",8);
    pending_transcript[0]=0;
    u32 tlen=0; int done=0, silence=0, err=0;
    u32 deadline=ticks+100*1800; /* TCG ASR is batch, not realtime */
    while(!done&&(i32)(ticks-deadline)<0){
        int r=wait_msg(pid,buf,sizeof buf,100*60);
        if(r==-2) break;
        if(r<0) continue;
        buf[r<1599?r:1599]=0;
        if(!strncmp(buf,"TXT 1 ",6)){
            const char *t=buf+6; u32 tl=strlen(t);
            if(tlen+tl<sizeof pending_transcript-1){
                memcpy(pending_transcript+tlen,t,tl);
                tlen+=tl; pending_transcript[tlen]=0;
            }
        }else if(!strncmp(buf,"END 1 ",6)){
            if(strstr(buf,"silence")) silence=1;
            done=1;
        }else if(!strncmp(buf,"ERR ",4)){ err=1; done=1; }
    }
    voice_kill(pid);
    sensor_stop(RIGHT_MIC);
    if(err||!done){
        kprintf("[voice] transcription failed (%s)\n",
                err?"cell error":"timeout/death");
        audit_log(PR_AI,"voice listen failed",0);
        return -1;
    }
    if(silence||!tlen){
        kprintf("[voice] no speech detected (silence gate)\n");
        pending_transcript[0]=0;
        return 0;
    }
    kprintf("[voice] transcript: %s\n",pending_transcript);
    if(obj_find("voice-transcript"))
        obj_delete(PR_USER,"voice-transcript");
    obj_create(PR_USER,"voice-transcript","voice asr transcript",
               pending_transcript);
    audit_log(PR_AI,"voice transcript stored",1);
    kprintf("[voice] stored as voice-transcript; "
            "run only after: voice confirm\n");
    return 0;
}

/* ---- WAV out (download region) ---- */
static int wav_write_header(u32 samples){
    u8 h[44]; memset(h,0,sizeof h);
    memcpy(h,"RIFF",4);
    u32 bytes=samples*2;
    u32 v=36+bytes; memcpy(h+4,&v,4);
    memcpy(h+8,"WAVEfmt ",8);
    v=16; memcpy(h+16,&v,4);
    u16 s=1; memcpy(h+20,&s,2); memcpy(h+22,&s,2);
    v=16000; memcpy(h+24,&v,4);
    v=32000; memcpy(h+28,&v,4);
    s=2; memcpy(h+32,&s,2); s=16; memcpy(h+34,&s,2);
    memcpy(h+36,"data",4); memcpy(h+40,&bytes,4);
    u8 sec[512]; memset(sec,0,sizeof sec); memcpy(sec,h,44);
    return ata_write(AUDIO_LBA,1,sec);
}
static int voice_speak_engine(const char *text,const char *voice,
                              int speed_milli,const char *want,
                              int stop_after_ms);
static int voice_speak_ex(const char *text,const char *voice,
                          int speed_milli,int force_formant,
                          int stop_after_ms){
    return voice_speak_engine(text,voice,speed_milli,
                              force_formant?"g2p-dict":NULL,
                              stop_after_ms);
}
static int voice_speak_engine(const char *text,const char *voice,
                              int speed_milli,const char *want,
                              int stop_after_ms){
    if(!text||!*text){ kprintf("usage: voice speak <text>\n"); return -1; }
    /* engine: explicit --engine, else router pick for speak
     * (kokoro rank70 RAM-gated, kitten 60, formant 40) */
    const char *engine=want;
    if(!engine){
        const char *pick=pack_route_pick("speak",0);
        engine=pick&&pack_find(pick)?pick:"g2p-dict";
    }
    if(!pack_find(engine)){
        kprintf("[voice] engine %s not installed\n",engine);
        return -1;
    }
    int kokoro=!strcmp(engine,"kokoro-82m");
    int kitten=!strcmp(engine,"kitten-nano");
    int neural=kokoro||kitten;
    int pid=voice_spawn(engine,kokoro?512u*1024*1024:
                        kitten?128u*1024*1024:16u*1024*1024);
    if(pid<0) return -1;
    audit_log(PR_USER,"voice speak requested",1);
    kprintf("[voice] speak engine=%s voice=%s speed=%d\n",engine,
            neural?voice:"formant",speed_milli);
    voice_stop_flag=0;
    char msg[1600];
    int mlen=neural?
        snprintf(msg,sizeof msg,"SAY 1 %s %d %s",voice,speed_milli,text):
        snprintf(msg,sizeof msg,"SAY 1 %s",text);
    if(mlen>1599) mlen=1599;
    if(enqueue_retry(pid,msg,(u32)mlen)!=0){ voice_kill(pid); return -1; }
    /* Buffer PCM in RAM (ata_write per sector is too slow to drain
     * the 8-deep IPC queue live), bulk-write WAV after END. */
    u8 *pcmbuf=kmalloc(AUDIO_MAX_BYTES);
    if(!pcmbuf){ voice_kill(pid); return -1; }
    u32 samples=0;
    int done=0, err=0, stopped=0, stop_sent=0, synth_ticks=0;
    /* TCG synth is batch, not realtime: long deadline */
    u32 deadline=ticks+100*(kokoro?3600:kitten?1800:600);
    u32 stop_at=stop_after_ms>0?ticks+(u32)stop_after_ms/10:0;
    char buf[1600];
    while(!done&&(i32)(ticks-deadline)<0){
        if(stop_at&&(i32)(ticks-stop_at)>=0) voice_stop_flag=1;
        if(voice_stop_flag&&!stop_sent){
            /* retry until queued: spawn PINGs can fill the cell
             * IPC queue (8 deep) and a dropped STOP would hang
             * barge-in until synth completes */
            if(ipc_enqueue(pid,my_pid(),"STOP 1",6)==0){
                stop_sent=1; stopped=1;
            }
        }
        int r=wait_msg(pid,buf,sizeof buf,100*30);
        if(r==-2) break;
        if(r<0) continue;
        if(!strncmp(buf,"PCM 1 ",6)){
            const char *p=buf+6;
            while(*p>='0'&&*p<='9') p++;   /* seq */
            if(*p==' ') p++;
            int bytes=r-(int)(p-buf);
            if(bytes<0) bytes=0;
            if(samples*2+(u32)bytes<=AUDIO_MAX_BYTES-44){
                memcpy(pcmbuf+44+samples*2,p,(u32)bytes);
                samples+=(u32)bytes/2;
            }
        }else if(!strncmp(buf,"END 1 ",6)){
            if(stop_sent) stopped=1;
            /* END 1 <samples> <rate> <ticks> <stopped> */
            const char *p=buf+6; int f[4]={0,0,0,0};
            for(int i=0;i<4;i++){ while(*p==' ')p++;
                while(*p>='0'&&*p<='9') f[i]=f[i]*10+(*p++-'0'); }
            synth_ticks=f[2]; if(f[3]) stopped=1;
            done=1;
        }else if(!strncmp(buf,"ERR ",4)){ err=1; done=1; }
    }
    voice_kill(pid);
    if(!err&&done&&stopped&&!samples){
        /* barge-in before first chunk streamed: honest stopped
         * outcome, not a synthesis failure */
        kprintf("[voice] spoke 0 samples (stopped before first "
                "chunk)\n");
        audit_log(PR_USER,"voice speak stopped",1);
        kfree(pcmbuf);
        return 0;
    }
    if(err||!done||!samples){
        kprintf("[voice] synthesis failed (%s)\n",
                err?"cell error (unknown voice?)":done?"no audio":
                "timeout/death");
        audit_log(PR_USER,"voice speak failed",0);
        kfree(pcmbuf);
        return -1;
    }
    {
        u32 total=44+samples*2;
        u32 sectors=(total+511)/512;
        for(u32 done_sec=0;done_sec<sectors;){
            u32 chunk=sectors-done_sec>255?255:sectors-done_sec;
            ata_write(AUDIO_LBA+done_sec,(u8)chunk,
                      pcmbuf+done_sec*512);
            done_sec+=chunk;
        }
    }
    kfree(pcmbuf);
    wav_write_header(samples);
    kprintf("[voice] spoke %u samples (%u.%us @16kHz%s, synth "
            "%u.%02us) -> WAV at LBA %u (%u bytes)\n",samples,
            samples/16000,(samples%16000)*10/16000,
            stopped?", stopped":"",synth_ticks/100,synth_ticks%100,
            AUDIO_LBA,44+samples*2);
    if(obj_find("voice-output"))
        obj_delete(PR_USER,"voice-output");
    char meta[256];
    snprintf(meta,sizeof meta,
             "tts wav lba=%u bytes=%u samples=%u rate=16000 text=%s",
             AUDIO_LBA,44+samples*2,samples,text);
    obj_create(PR_USER,"voice-output","voice tts wav",meta);
    audit_log(PR_USER,"voice speak completed",1);
    return 0;
}

/* GUI entry points run in a kernel task so the compositor and the
 * top-bar sensor indicator stay live during batch ASR/TTS. */
static volatile int voice_busy;
static char voice_speak_buf[512];
static void voice_task_listen(void *arg){
    (void)arg; voice_listen(); voice_busy=0;
}
static void voice_task_speak(void *arg){
    (void)arg; voice_speak_ex(voice_speak_buf,"Bella",1000,0,0);
    voice_busy=0;
}
void voice_gui_listen(void){
    if(voice_busy){ kprintf("[voice] already running\n"); return; }
    voice_busy=1;
    if(task_create("voice-listen",voice_task_listen,NULL,PR_USER)<0){
        voice_busy=0; voice_listen();
    }
}
void voice_gui_speak(const char *text){
    if(voice_busy){ kprintf("[voice] already running\n"); return; }
    strncpy(voice_speak_buf,text&&*text?text:"Noema is ready.",
            sizeof voice_speak_buf-1);
    voice_speak_buf[sizeof voice_speak_buf-1]=0;
    voice_busy=1;
    if(task_create("voice-speak",voice_task_speak,NULL,PR_USER)<0){
        voice_busy=0;
        voice_speak_ex(voice_speak_buf,"Bella",1000,0,0);
    }
}

static char *next_tok2(char **p){
    while(**p==' ') (*p)++;
    if(!**p) return NULL;
    char *s=*p;
    while(**p&&**p!=' ') (*p)++;
    if(**p){ **p=0; (*p)++; }
    return s;
}
void voice_command(char *rest){
    char *p=rest;
    char *sub=next_tok2(&p);
    while(*p==' ') p++;
    if(!sub||!strcmp(sub,"status")){
        const struct pack_entry *a=pack_find("whisper-tiny-en");
        const struct pack_entry *t=pack_find("g2p-dict");
        const struct pack_entry *k=pack_find("kitten-nano");
        const struct pack_entry *ko=pack_find("kokoro-82m");
        kprintf("voice: asr whisper-tiny-en %s | tts kokoro-82m %s"
                " | tts kitten-nano %s | tts formant+g2p %s\n",
                a?"installed":"not installed",
                ko?"installed":"not installed",
                k?"installed":"not installed",
                t?"installed":"not installed");
        if(ko){
            const char *pick=pack_route_pick("speak",0);
            if(!pick||strcmp(pick,"kokoro-82m"))
                kprintf("  kokoro needs 640 MiB RAM budget; "
                        "router picks %s on this machine\n",
                        pick?pick:"formant");
        }
        kprintf("  mic grant=%s session=%s (default-deny; "
                "indicator in top bar)\n",
                (cap_rights_of(PR_AI)&RIGHT_MIC)?"yes":"no",
                (sensor_active_mask()&RIGHT_MIC)?"LIVE":"off");
        kprintf("  english speech only; nepali read/type (IME); "
                "VM file-audio WAV at LBA %u\n",AUDIO_LBA);
        if(pending_transcript[0])
            kprintf("  pending transcript: %s\n",pending_transcript);
        return;
    }
    if(!strcmp(sub,"listen")){ voice_listen(); return; }
    if(!strcmp(sub,"speak")){
        /* voice speak [--voice NAME] [--speed MILLI] [--formant]
         *             [--stop-after-ms N] <text> */
        const char *voice="Bella";
        const char *engine=NULL;
        int speed=1000, formant=0, stop_ms=0;
        for(;;){
            while(*p==' ') p++;
            if(!strncmp(p,"--voice ",8)){ p+=8; voice=next_tok2(&p); }
            else if(!strncmp(p,"--speed ",8)){
                p+=8; speed=atoi(next_tok2(&p));
            }else if(!strncmp(p,"--formant",9)){ p+=9; formant=1; }
            else if(!strncmp(p,"--stop-after-ms ",16)){
                p+=16; stop_ms=atoi(next_tok2(&p));
            }else break;
            if(!voice) voice="Bella";
        }
        while(*p==' ') p++;
        if(engine) voice_speak_engine(p,voice,speed,engine,stop_ms);
        else voice_speak_ex(p,voice,speed,formant,stop_ms);
        return;
    }
    if(!strcmp(sub,"stop")){
        voice_stop_request();
        if(voice_cell_pid>=0)
            ipc_enqueue(voice_cell_pid,my_pid(),"STOP 1",6);
        kprintf("[voice] stop requested\n");
        return;
    }
    if(!strcmp(sub,"confirm")){
        if(!pending_transcript[0]){
            kprintf("[voice] no pending transcript\n"); return;
        }
        char sentence[1024];
        strncpy(sentence,pending_transcript,sizeof sentence-1);
        sentence[sizeof sentence-1]=0;
        pending_transcript[0]=0;
        audit_log(PR_USER,"voice transcript confirmed as intention",1);
        intent_handle(sentence);
        return;
    }
    if(!strcmp(sub,"mic")){
        char *act=next_tok2(&p);
        if(act&&!strcmp(act,"grant")){
            int secs=atoi(p); if(secs<=0) secs=60;
            cap_grant(PR_AI,RIGHT_MIC,(u32)secs);
            kprintf("[voice] microphone granted to AI for %ds "
                    "(audited; indicator lights while live)\n",secs);
        }else if(act&&!strcmp(act,"revoke")){
            cap_revoke(PR_AI,RIGHT_MIC);
            sensor_stop(RIGHT_MIC);
            kprintf("[voice] microphone revoked; session killed\n");
        }else kprintf("usage: voice mic grant [secs]|revoke\n");
        return;
    }
    kprintf("usage: voice status|listen|speak [--voice NAME] "
            "[--speed MILLI] [--engine NAME] [--formant] <text>|"
            "stop|confirm|mic grant [secs]|mic revoke\n");
}
