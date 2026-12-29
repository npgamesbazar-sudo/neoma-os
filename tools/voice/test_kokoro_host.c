/* Host test for native Kokoro TTS (user/kokoro/kokoro.c).
 * Usage:
 *   test_kokoro_host speak <pack> <out.wav> <voice> <speed> <text>
 *   test_kokoro_host golden <pack> <outdir>
 * Golden mode runs each module on the prep golden ids/style
 * (af_heart row 16) and dumps fp32 outputs for comparison with
 * ~/workspace/noema-kokoro-prep/golden_*.npz. Includes kokoro.c
 * directly to reach the static voice table. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../../user/kokoro/kokoro.c"

int kitten_stop_poll(void){ return 0; }
void kitten_stage(int s){ (void)s; }
static unsigned char *arena_mem;
static unsigned long arena_used,arena_cap;
static void *arena_root;
void *kitten_arena_alloc(unsigned n){
    unsigned long off=(arena_used+15)&~15UL;
    if(off+n>arena_cap) return NULL;
    arena_used=off+n;
    return arena_mem+off;
}
void *kitten_arena_root(unsigned n){
    if(!arena_root){ arena_root=kitten_arena_alloc(n);
        if(arena_root) memset(arena_root,0,n); }
    return arena_root;
}
static FILE *out;
static long total;
static double sumsq;
static float peak;
static int cb(void *ctx,const short *pcm,int n){
    (void)ctx;
    fwrite(pcm,2,n,out);
    for(int i=0;i<n;i++){
        double v=pcm[i]/32767.0;
        sumsq+=v*v;
        if(fabs(v)>peak) peak=fabs(v);
    }
    total+=n;
    return 0;
}
static double now_s(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec/1e9;
}
static struct kokoro_state st;
static int load_pack(const char *path){
    FILE *f=fopen(path,"rb");
    if(!f){ perror("pack"); return 2; }
    fseek(f,0,SEEK_END); long len=ftell(f); fseek(f,0,SEEK_SET);
    unsigned char *pack=malloc(len);
    if(fread(pack,1,len,f)!=(size_t)len) return 2;
    fclose(f);
    unsigned need=kokoro_demand_needed();
    void *demand=malloc(need);
    arena_cap=128UL*1024*1024;
    arena_mem=malloc(arena_cap);
    double t0=now_s();
    int rc=kokoro_init(&st,pack,len,demand,need);
    printf("kokoro_init rc=%d demand=%u init_s=%.2f\n",
           rc,need,now_s()-t0);
    return rc?1:0;
}
static void dump(const char *dir,const char *name,
                 const float *data,long n){
    char path[1024];
    snprintf(path,sizeof path,"%s/%s.f32",dir,name);
    FILE *f=fopen(path,"wb");
    fwrite(data,4,n,f);
    fclose(f);
    double ss=0; float pk=0;
    for(long i=0;i<n;i++){ ss+=(double)data[i]*data[i];
        if(fabsf(data[i])>pk) pk=fabsf(data[i]); }
    printf("%s n=%ld rms=%.4f peak=%.4f\n",name,n,
           sqrt(ss/n),pk);
}
static int golden(const char *dir){
    static const int ids[16]={0,72,83,54,156,83,16,72,156,54,
                              11,83,54,156,83,0};
    unsigned rows,cols;
    const unsigned char *table=voice_table(&st,0,&rows,&cols);
    if(!table){ printf("no voice table\n"); return 1; }
    const unsigned char *sp=table+16*cols*2;
    for(int i=0;i<256;i++)
        st.style[i]=fp16f(sp[i*2]|(sp[i*2+1]<<8));
    int rc;
    double t0;
    t0=now_s();
    rc=kokoro_albert(st.w[0],ids,16,st.scratch,st.bert);
    printf("albert rc=%d %.3fs\n",rc,now_s()-t0);
    dump(dir,"bert",st.bert,16*512);
    t0=now_s();
    rc=kokoro_textenc(st.w[1],ids,16,st.scratch,st.text);
    printf("textenc rc=%d %.3fs\n",rc,now_s()-t0);
    dump(dir,"text",st.text,16*512);
    static float logits[16*50];
    t0=now_s();
    rc=kokoro_predictor(st.w[2],st.bert,st.style,16,1.0f,
                        st.scratch,st.dur,logits,st.enc);
    printf("predictor rc=%d %.3fs dur=",rc,now_s()-t0);
    int frames=0;
    for(int i=0;i<16;i++){ printf("%d ",st.dur[i]); frames+=st.dur[i]; }
    printf("sum=%d\n",frames);
    dump(dir,"logits",logits,16*50);
    dump(dir,"enc",st.enc,16*640);
    t0=now_s();
    rc=kokoro_f0n(st.w[3],st.enc,st.style,st.dur,16,
                  st.scratch,st.f0,st.en);
    printf("f0n rc=%d %.3fs\n",rc,now_s()-t0);
    dump(dir,"f0",st.f0,2*frames);
    dump(dir,"n",st.en,2*frames);
    t0=now_s();
    rc=kokoro_decoder(st.w[4],st.text,st.dur,16,st.f0,st.en,
                      st.style,st.scratch,st.dec);
    printf("decoder rc=%d %.3fs\n",rc,now_s()-t0);
    dump(dir,"dec",st.dec,2*frames*512);
    { /* encode stage alone, same concat as kokoro_decoder */
        static float concat[512*514],enc_out[512*1024],tmpb[1<<20];
        static float asr[512*512],f0c[512],nc[512];
        int pos=0;
        for(int t=0;t<16;t++) for(int r=0;r<st.dur[t];r++){
            memcpy(asr+pos*512,st.text+t*512,512*sizeof(float)); pos++; }
        const float *fw=st.w[4]+KD_F0_CONV_W,*nw=st.w[4]+KD_N_CONV_W;
        for(int t=0;t<frames;t++){
            float a=2*t>0?st.f0[2*t-1]:0,b=st.f0[2*t],d=st.f0[2*t+1];
            f0c[t]=a*fw[0]+b*fw[1]+d*fw[2]+st.w[4][KD_F0_CONV_B];
            a=2*t>0?st.en[2*t-1]:0;b=st.en[2*t];d=st.en[2*t+1];
            nc[t]=a*nw[0]+b*nw[1]+d*nw[2]+st.w[4][KD_N_CONV_B];
            memcpy(concat+t*514,asr+t*512,512*sizeof(float));
            concat[t*514+512]=f0c[t]; concat[t*514+513]=nc[t];
        }
        adain_block(st.w[4],st.style,concat,enc_out,tmpb,
                    &dec_off[0],frames,514,1024,0);
        dump(dir,"encode",enc_out,frames*1024);
    }
    t0=now_s();
    rc=kokoro_generator(st.w[5],st.dec,st.f0,st.style,
                        2*frames,1234,st.scratch,st.pcm24);
    printf("generator rc=%d %.3fs\n",rc,now_s()-t0);
    dump(dir,"wav24",st.pcm24,300*2*frames);
    return 0;
}
int main(int argc,char **argv){
    if(argc<3){
        printf("usage: %s speak pack out.wav voice speed text\n"
               "       %s golden pack outdir\n",argv[0],argv[0]);
        return 2;
    }
    if(load_pack(argv[2])) return 1;
    if(!strcmp(argv[1],"golden")){
        if(argc<4) return 2;
        return golden(argv[3]);
    }
    if(strcmp(argv[1],"speak")||argc<7) return 2;
    out=fopen(argv[3],"wb");
    unsigned char hdr[44]={0};
    fwrite(hdr,1,44,out);
    double t0=now_s();
    int rc=kokoro_speak(&st,argv[4],atof(argv[5]),argv[6],cb,0);
    double dt=now_s()-t0;
    unsigned data=total*2;
    fseek(out,0,SEEK_SET);
    memcpy(hdr,"RIFF",4);
    unsigned v=36+data; memcpy(hdr+4,&v,4);
    memcpy(hdr+8,"WAVEfmt ",8);
    v=16; memcpy(hdr+16,&v,4);
    unsigned short s=1; memcpy(hdr+20,&s,2); memcpy(hdr+22,&s,2);
    v=16000; memcpy(hdr+24,&v,4);
    v=32000; memcpy(hdr+28,&v,4);
    s=2; memcpy(hdr+32,&s,2); s=16; memcpy(hdr+34,&s,2);
    memcpy(hdr+36,"data",4); memcpy(hdr+40,&data,4);
    fwrite(hdr,1,44,out);
    fclose(out);
    printf("speak rc=%d samples=%ld sec=%.2f synth_s=%.2f "
           "rtf=%.3f rms=%.4f peak=%.4f arena_used=%lu\n",
           rc,total,total/16000.0,dt,
           total?dt/(total/16000.0):0,
           total?sqrt(sumsq/total):0,peak,arena_used);
    return rc?1:0;
}
