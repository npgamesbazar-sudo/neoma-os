/* Host test for native Kitten TTS (user/kitten/*.c).
 * Usage: test_kitten_host <pack> <out.wav> <voice> <speed> <text>
 * Exit codes mirror kitten.h errors; prints samples/rms/peak. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kitten.h"

int kitten_stop_poll(void){ return 0; }
static unsigned char arena_mem[64*1024*1024];
static unsigned long arena_used;
static void *arena_root;
void *kitten_arena_alloc(unsigned n){
    unsigned long off=(arena_used+15)&~15UL;
    if(off+n>sizeof arena_mem) return NULL;
    arena_used=off+n;
    return arena_mem+off;
}
void *kitten_arena_root(unsigned n){
    if(!arena_root){ arena_root=kitten_arena_alloc(n);
        memset(arena_root,0,n); }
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
int main(int argc,char **argv){
    if(argc<6){ printf("usage: %s pack out.wav voice speed text\n",argv[0]); return 2; }
    FILE *f=fopen(argv[1],"rb");
    if(!f){ perror("pack"); return 2; }
    fseek(f,0,SEEK_END); long len=ftell(f); fseek(f,0,SEEK_SET);
    unsigned char *pack=malloc(len);
    if(fread(pack,1,len,f)!=(size_t)len) return 2;
    fclose(f);
    unsigned need=kitten_demand_needed();
    void *demand=malloc(need);
    static struct kitten_state st;
    int rc=kitten_init(&st,pack,len,demand,need);
    if(rc){ printf("kitten_init rc=%d\n",rc); return 1; }
    printf("init ok demand=%u vnni=%d\n",need,st.vnni);
    out=fopen(argv[2],"wb");
    unsigned char hdr[44]={0};
    fwrite(hdr,1,44,out);
    rc=kitten_speak(&st,argv[3],atof(argv[4]),argv[5],cb,0);
    unsigned data=total*2;
    fseek(out,0,SEEK_SET);
    fwrite("RIFF",1,4,out);
    unsigned riff=36+data; fwrite(&riff,4,1,out);
    fwrite("WAVEfmt ",1,8,out);
    unsigned sub=16; fwrite(&sub,4,1,out);
    unsigned short fmt=1,ch=1,bits=16; unsigned rate=16000,br=32000;
    unsigned short ba=2;
    fwrite(&fmt,2,1,out); fwrite(&ch,2,1,out); fwrite(&rate,4,1,out);
    fwrite(&br,4,1,out); fwrite(&ba,2,1,out); fwrite(&bits,2,1,out);
    fwrite("data",1,4,out); fwrite(&data,4,1,out);
    fclose(out);
    printf("speak rc=%d samples=%ld sec=%.2f rms=%.4f peak=%.4f\n",
           rc,total,total/16000.0,total?sqrt(sumsq/total):0,peak);
    return rc?1:0;
}
