/* Noema LLM service cell: decoder packs (llama SmolLM2, qwen2
 * Coder with attention biases, qwen3 with per-head QK-norm; pack
 * format v1+v2, v1.6 "Many Minds"). Qwen3 thinking is disabled by
 * the broker with an empty think-block assistant prefix (the soft
 * /no_think switch was measured ignored host-side). KV cache is
 * fp16 by default; catalogue entries with kv_mode=1 (Qwen3) use
 * int8 K+V with per-(layer,pos,kv-head) f32 scales (kv8, host-
 * verified: needle exact at 971 tok, long-ctx PPL +2.37% vs fp16;
 * prep runtime/KV8_NOTES.md). fp16 stays the fallback/A-B path.
 * in ring 3. Weights are read-only shared pages mapped by the kernel
 * at USER_SHARED_VA from the model store; KV cache, tokenizer merge
 * table and scratch live in the demand-paged region under a quota.
 * The cell holds only the ai-agent principal (READ+EXEC+IPC): it
 * cannot write objects, use the network, or touch kernel memory.
 * It proposes text; deterministic kernel code enforces permissions.
 *
 * Ported from the verified host prototype (llm_host.c): RMSNorm,
 * RoPE rotate-half, GQA attention, SwiGLU, tied head, Q8_0/Q4_0
 * matvec, byte-BPE tokenizer, ChatML wrap, greedy/sampling decode.
 * Every tensor CRC32 is verified at load; a corrupt pack is refused
 * (exit 10) and the kernel keeps the previous service running.
 *
 * IPC (same contract as ai_service): PING->PONG,
 * ASK req maxtok temp_x100 use_ctx <prompt> -> TOK req <chunk>...,
 * END req ntok cancelled ticks prompt_tokens prefill_ticks;
 * use_ctx 0=ChatML fresh, 1=ChatML keep KV (chat), 2=raw completion.
 * CANCEL req, STATS, CTX, CLEARCTX, TOKTEST <text>. */
#include "packrt.h"

#define MAX_TENSORS 320
#define MAX_IDS 1600
typedef struct { u64 key; u32 merged,rank; int used; } MergeEnt;
typedef struct {
    const Pack*p;
    const Tensor*embed,*norm,*head;
    const Tensor*attn_norm[128],*wq[128],*wk[128],*wv[128],*wo[128];
    const Tensor*bq[128],*bk[128],*bv[128];      /* qwen2 biases */
    const Tensor*qnorm[128],*knorm[128];         /* qwen3 QK-norm */
    const Tensor*ffn_norm[128],*gate[128],*up[128],*down[128];
    u16*kcache,*vcache;                          /* fp16 KV (kv_mode 0) */
    i8*kcache8,*vcache8;                         /* int8 KV (kv_mode 1) */
    float*kscale,*vscale;                        /* per layer,pos,kv-head */
    int kv_mode;
    int think_id,endthink_id;                    /* qwen3, -1 else */
    int ctx_cap;
    float*rope_cos,*rope_sin,*scores,*kbuf,*vbuf;
    float*x,*xb,*q,*att,*hb,*hb2,*logits;
} Model;
struct pending { int sender; char msg[1024]; };
struct llm_state {
    Pack pack;
    Tensor tensors[MAX_TENSORS];
    u32 crc_table[256];
    Model m;
    MergeEnt*merge_hash;
    u32 merge_hash_size;
    u32 alloc_off,demand_cap;
    u64 rng;
    int stat_requests,stat_tokens;
    int ctx_pos,ctx_started;
    u32 params;
    char name[32];
    u32 ids[MAX_IDS];
    u32 cps[1100];
    u32 offs[1102];
    u32 sym[1100];
    u8 exp_buf[3300];
    struct pending pending_q[4];
    int pending_head,pending_tail,pending_count;
    char gen_buf[256];
    int gen_len;
};
static struct llm_state*S(void){
    return (struct llm_state*)(USER_ARENA+0x100);
}
static void*bump(u64 bytes){
    struct llm_state*s=S();
    u64 off=((u64)s->alloc_off+15)&~15ull;
    if(bytes>s->demand_cap||off+bytes>s->demand_cap) return NULL;
    s->alloc_off=(u32)(off+bytes);
    return (void*)(USER_DEMAND_VA+(u32)off);
}

/* ---------- tokenizer (byte BPE, GPT-2 pre-tokenization) ---------- */
static void merge_hash_build(void){
    struct llm_state*s=S();
    const Pack*p=&s->pack;
    s->merge_hash_size=1;
    while(s->merge_hash_size<p->n_merges*3) s->merge_hash_size<<=1;
    s->merge_hash=bump((u64)s->merge_hash_size*sizeof(MergeEnt));
    if(!s->merge_hash) return;
    memset(s->merge_hash,0,s->merge_hash_size*sizeof(MergeEnt));
    for(u32 r=0;r<p->n_merges;r++){
        const u8*m=p->merges+(size_t)r*12;
        u64 key=((u64)rd32(m)<<32)|rd32(m+4);
        u32 h=(u32)(key*0x9E3779B97F4A7C15ull>>32)&(s->merge_hash_size-1);
        while(s->merge_hash[h].used) h=(h+1)&(s->merge_hash_size-1);
        s->merge_hash[h].key=key;
        s->merge_hash[h].merged=rd32(m+8);
        s->merge_hash[h].rank=r;
        s->merge_hash[h].used=1;
    }
}
static const MergeEnt*merge_lookup(u32 a,u32 b){
    struct llm_state*s=S();
    if(!s->merge_hash||!s->merge_hash_size) return NULL;
    u64 key=((u64)a<<32)|b;
    u32 h=(u32)(key*0x9E3779B97F4A7C15ull>>32)&(s->merge_hash_size-1);
    while(s->merge_hash[h].used){
        if(s->merge_hash[h].key==key) return &s->merge_hash[h];
        h=(h+1)&(s->merge_hash_size-1);
    }
    return NULL;
}
static int cp_is_space(u32 cp){
    return cp==' '||cp=='\t'||cp=='\n'||cp=='\r'||cp==0x0B||cp==0x0C||
           cp==0xA0||cp==0x1680||(cp>=0x2000&&cp<=0x200A)||
           cp==0x2028||cp==0x2029||cp==0x202F||cp==0x205F||cp==0x3000;
}
static int cp_is_digit(u32 cp){ return cp>='0'&&cp<='9'; }
static int cp_is_letter(u32 cp){
    if((cp>='a'&&cp<='z')||(cp>='A'&&cp<='Z')) return 1;
    if(cp<0xAA) return 0;
    if(cp>=0x2000&&cp<=0x2BFF) return 0;
    if(cp>=0x3000&&cp<=0x303F) return 0;
    if(cp>=0xFF01&&cp<=0xFF65) return 0;
    return 1;
}
typedef struct { u32*ids; int n,cap; } IdVec;
static void idvec_push(IdVec*v,u32 id){
    if(v->n<v->cap) v->ids[v->n++]=id;
}
static void bpe_chunk(const u8*bytes,size_t n,IdVec*out){
    struct llm_state*s=S();
    const Pack*p=&s->pack;
    if(n>1000) n=1000;
    /* exp_buf/sym are fixed: a chunk of bytes with no single-byte
     * token expands 3x to U+FFFD, so cap the expansion at the
     * symbol capacity (host mallocs; cell truncates the chunk)
     * and skip any still-missing byte id (fuzz class 5) */
    size_t en=0;
    for(size_t i=0;i<n&&en+3<=1100;i++){
        if(p->byte_token_id[bytes[i]]==0xFFFFFFFFu){
            s->exp_buf[en++]=0xEF; s->exp_buf[en++]=0xBF; s->exp_buf[en++]=0xBD;
        }else s->exp_buf[en++]=bytes[i];
    }
    int ns=0;
    for(size_t i=0;i<en&&ns<1100;i++)
        if(p->byte_token_id[s->exp_buf[i]]!=0xFFFFFFFFu)
            s->sym[ns++]=p->byte_token_id[s->exp_buf[i]];
    while(ns>1){
        const MergeEnt*best=NULL;
        for(int i=0;i+1<ns;i++){
            const MergeEnt*e=merge_lookup(s->sym[i],s->sym[i+1]);
            if(e&&(!best||e->rank<best->rank)) best=e;
        }
        if(!best) break;
        u32 left=(u32)(best->key>>32),right=(u32)best->key;
        int w=0;
        for(int i=0;i<ns;){
            if(i+1<ns&&s->sym[i]==left&&s->sym[i+1]==right){
                s->sym[w++]=best->merged; i+=2;
            }else s->sym[w++]=s->sym[i++];
        }
        ns=w;
    }
    for(int i=0;i<ns;i++) idvec_push(out,s->sym[i]);
}
static int lower_ascii(u32 cp){
    return (cp>='A'&&cp<='Z')?(int)cp+32:(int)cp;
}
static void encode_text(const char*text,IdVec*out){
    struct llm_state*s=S();
    const u8*str=(const u8*)text;
    size_t n=strlen(text);
    if(n>1000) n=1000;
    int nc=0;
    for(size_t i=0;i<n;){
        u32 cp; int len=utf8_decode(str+i,n-i,&cp);
        s->cps[nc]=cp; s->offs[nc]=(u32)i; nc++; i+=(size_t)len;
    }
    s->offs[nc]=(u32)n;
    int i=0;
    while(i<nc){
        int start=i;
        u32 cp=s->cps[i];
        if(cp=='\''&&i+1<nc){
            int a=lower_ascii(s->cps[i+1]);
            int b=(i+2<nc)?lower_ascii(s->cps[i+2]):0;
            if(a=='s'||a=='t'||a=='m'||a=='d') i+=2;
            else if((a=='r'&&b=='e')||(a=='v'&&b=='e')||(a=='l'&&b=='l')) i+=3;
            else i+=1;
            if(i>start+1||s->cps[start]=='\''){
                if(i==start+1){
                    while(i<nc&&!cp_is_space(s->cps[i])&&
                          !cp_is_letter(s->cps[i])&&!cp_is_digit(s->cps[i])) i++;
                }
                bpe_chunk(str+s->offs[start],s->offs[i]-s->offs[start],out);
                continue;
            }
        }
        if(cp==' '&&i+1<nc&&cp_is_letter(s->cps[i+1])){
            i++;
            while(i<nc&&cp_is_letter(s->cps[i])) i++;
        }else if(cp==' '&&i+1<nc&&!cp_is_space(s->cps[i+1])&&
                 !cp_is_letter(s->cps[i+1])&&!cp_is_digit(s->cps[i+1])){
            i++;
            while(i<nc&&!cp_is_space(s->cps[i])&&!cp_is_letter(s->cps[i])&&
                  !cp_is_digit(s->cps[i])) i++;
        }else if(cp_is_letter(cp)){
            while(i<nc&&cp_is_letter(s->cps[i])) i++;
        }else if(cp_is_digit(cp)){
            i++;
        }else if(cp_is_space(cp)){
            int j=i;
            while(j<nc&&cp_is_space(s->cps[j])) j++;
            if(j==nc) i=j;
            else if(j-i>=2) i=j-1;
            else i=j;
        }else{
            while(i<nc&&!cp_is_space(s->cps[i])&&!cp_is_letter(s->cps[i])&&
                  !cp_is_digit(s->cps[i])) i++;
        }
        bpe_chunk(str+s->offs[start],s->offs[i]-s->offs[start],out);
    }
}
static int decode_id(u32 id,char*out,int cap){
    const Pack*p=&S()->pack;
    if((int)id>=p->vocab) return 0;
    u32 a=p->tok_offsets[id],b=p->tok_offsets[id+1];
    int n=0;
    for(u32 i=a;i<b&&n<cap;i++){
        char c=(char)p->tok_blob[i];
        out[n++]=c?c:' ';
    }
    return n;
}

/* ---------- model ---------- */
static void rmsnorm(float*out,const float*x,const float*w,int n,float eps){
    double ss=0;
    for(int i=0;i<n;i++) ss+=(double)x[i]*x[i];
    float scale=1.0f/f_sqrt((float)(ss/n)+eps);
    for(int i=0;i<n;i++) out[i]=x[i]*scale*w[i];
}
static int model_init(int ctx_cap,int kv_mode){
    struct llm_state*s=S();
    Model*m=&s->m;
    const Pack*p=&s->pack;
    memset(m,0,sizeof *m);
    m->p=p;
    m->embed=find_tensor(p,"embed");
    m->norm=find_tensor(p,"norm");
    m->head=p->tied?m->embed:find_tensor(p,"head");
    if(!m->embed||!m->norm||!m->head) return -1;
    /* exact shapes/dtypes vs config before any matvec reads
     * them (fuzz class 3: dims/length were never checked) */
    if(!expect2(m->embed,p->vocab,p->hidden,1)||
       !expect2(m->head,p->vocab,p->hidden,1)||
       !expect1(m->norm,p->hidden)) return -4;
    char name[32];
    for(int i=0;i<p->n_layers;i++){
        const struct { const char*suffix; const Tensor**dst; } spec[9]={
            {"attn_norm",m->attn_norm},{"q",m->wq},{"k",m->wk},
            {"v",m->wv},{"o",m->wo},{"ffn_norm",m->ffn_norm},
            {"gate",m->gate},{"up",m->up},{"down",m->down}};
        for(int j=0;j<9;j++){
            int pos=0;
            name[pos++]='L';
            name[pos++]=(char)('0'+(i/10)%10);
            name[pos++]=(char)('0'+i%10);
            name[pos++]='.';
            const char*suf=spec[j].suffix;
            while(*suf) name[pos++]=*suf++;
            name[pos]=0;
            spec[j].dst[i]=find_tensor(p,name);
            if(!spec[j].dst[i]) return -2;
        }
        /* v2 optional tensors, required iff their flag is set */
        const struct { const char*suffix; const Tensor**dst;
                       int flag; } opt[5]={
            {"q_b",m->bq,1},{"k_b",m->bk,1},{"v_b",m->bv,1},
            {"q_norm",m->qnorm,2},{"k_norm",m->knorm,2}};
        for(int j=0;j<5;j++){
            int pos=0;
            name[pos++]='L';
            name[pos++]=(char)('0'+(i/10)%10);
            name[pos++]=(char)('0'+i%10);
            name[pos++]='.';
            const char*suf=opt[j].suffix;
            while(*suf) name[pos++]=*suf++;
            name[pos]=0;
            opt[j].dst[i]=find_tensor(p,name);
            if((p->flags&opt[j].flag)&&!opt[j].dst[i]) return -2;
        }
        {
            int q_dim=p->n_heads*p->head_dim;
            int kv_dim=p->kv_heads*p->head_dim;
            if(!expect1(m->attn_norm[i],p->hidden)||
               !expect1(m->ffn_norm[i],p->hidden)||
               !expect2(m->wq[i],q_dim,p->hidden,1)||
               !expect2(m->wk[i],kv_dim,p->hidden,1)||
               !expect2(m->wv[i],kv_dim,p->hidden,1)||
               !expect2(m->wo[i],p->hidden,q_dim,1)||
               !expect2(m->gate[i],p->ffn,p->hidden,1)||
               !expect2(m->up[i],p->ffn,p->hidden,1)||
               !expect2(m->down[i],p->hidden,p->ffn,1))
                return -4;
            /* optional tensors shape-checked whenever present,
             * not only when their flag requires them */
            if(m->bq[i]&&!expect1(m->bq[i],q_dim)) return -4;
            if(m->bk[i]&&!expect1(m->bk[i],kv_dim)) return -4;
            if(m->bv[i]&&!expect1(m->bv[i],kv_dim)) return -4;
            if(m->qnorm[i]&&!expect1(m->qnorm[i],p->head_dim))
                return -4;
            if(m->knorm[i]&&!expect1(m->knorm[i],p->head_dim))
                return -4;
        }
    }
    m->think_id=m->endthink_id=-1;
    if(p->arch==4){
        m->think_id=pack_find_token(p,"<think>");
        m->endthink_id=pack_find_token(p,"</think>");
        if(m->think_id<0||m->endthink_id<0) return -2;
    }
    int kv_dim=p->kv_heads*p->head_dim;
    m->ctx_cap=ctx_cap;
    m->kv_mode=kv_mode==1;
    /* kv8 arena: layers*ctx*(2*kv_dim + 8*kv_heads) bytes vs fp16
     * layers*ctx*4*kv_dim. Demand-paged: only touched positions
     * fault in; row+scales for a position are written together. */
    if(m->kv_mode){
        m->kcache8=bump((u64)p->n_layers*ctx_cap*kv_dim);
        m->vcache8=bump((u64)p->n_layers*ctx_cap*kv_dim);
        m->kscale=bump((u64)p->n_layers*ctx_cap*p->kv_heads*4);
        m->vscale=bump((u64)p->n_layers*ctx_cap*p->kv_heads*4);
    }else{
        m->kcache=bump((u64)p->n_layers*ctx_cap*kv_dim*2);
        m->vcache=bump((u64)p->n_layers*ctx_cap*kv_dim*2);
    }
    m->x=bump((u64)p->hidden*4); m->xb=bump((u64)p->hidden*4);
    m->q=bump((u64)p->n_heads*p->head_dim*4);
    m->att=bump((u64)p->n_heads*p->head_dim*4);
    m->hb=bump((u64)p->ffn*4); m->hb2=bump((u64)p->ffn*4);
    m->logits=bump((u64)p->vocab*4);
    m->scores=bump((u64)ctx_cap*4);
    m->kbuf=bump((u64)kv_dim*4); m->vbuf=bump((u64)kv_dim*4);
    int half=p->head_dim/2;
    m->rope_cos=bump((u64)ctx_cap*half*4);
    m->rope_sin=bump((u64)ctx_cap*half*4);
    if((m->kv_mode?(!m->kcache8||!m->vcache8||!m->kscale||!m->vscale)
                   :(!m->kcache||!m->vcache))||
       !m->x||!m->xb||!m->q||!m->att||
       !m->hb||!m->hb2||!m->logits||!m->scores||!m->kbuf||!m->vbuf||
       !m->rope_cos||!m->rope_sin)
        return -3;                  /* demand quota too small */
    /* RoPE freq_i = theta^(-2i/head_dim), built iteratively */
    float ratio=f_exp(-f_log(p->rope_theta)*2.0f/p->head_dim);
    for(int pos=0;pos<ctx_cap;pos++){
        float freq=1.0f;
        for(int i=0;i<half;i++){
            float ang=pos*freq;
            m->rope_cos[pos*half+i]=f_cos(ang);
            m->rope_sin[pos*half+i]=f_sin(ang);
            freq*=ratio;
        }
    }
    return 0;
}
/* kv8 write: symmetric per-head scale amax/127 over head_dim.
 * No libm in the cell: round-half-away-from-zero replaces host
 * lrintf (half-even); re-verified host-side in kv8-port tests. */
static void kv8_store(i8*dst,float*scale_out,const float*src,int hd){
    float amax=0;
    for(int i=0;i<hd;i++){ float a=src[i]<0?-src[i]:src[i];
                           if(a>amax) amax=a; }
    float scale=amax>0?amax/127.0f:1.0f;
    *scale_out=scale;
    float inv=1.0f/scale;
    for(int i=0;i<hd;i++){
        float x=src[i]*inv;
        int q=(int)(x+(x>=0?0.5f:-0.5f));
        if(q>127) q=127; else if(q<-127) q=-127;
        dst[i]=(i8)q;
    }
}
static void forward(int token,int pos){
    Model*m=&S()->m;
    const Pack*p=m->p;
    if(token<0||token>=p->vocab||pos<0||pos>=m->ctx_cap) return;
    int H=p->hidden,hd=p->head_dim;
    int q_dim=p->n_heads*hd,kv_dim=p->kv_heads*hd;
    int group=p->n_heads/p->kv_heads;
    dequant_row(m->x,m->embed,token,H,0);
    float*kbuf=m->kbuf,*vbuf=m->vbuf;
    const float*rcos=m->rope_cos+(size_t)pos*(hd/2);
    const float*rsin=m->rope_sin+(size_t)pos*(hd/2);
    for(int l=0;l<p->n_layers;l++){
        rmsnorm(m->xb,m->x,(const float*)m->attn_norm[l]->data,H,p->norm_eps);
        matvec(m->q,m->wq[l],m->xb,q_dim,H);
        matvec(kbuf,m->wk[l],m->xb,kv_dim,H);
        matvec(vbuf,m->wv[l],m->xb,kv_dim,H);
        if(m->bq[l]){               /* qwen2 attention biases */
            const float*bq=(const float*)m->bq[l]->data;
            const float*bk=(const float*)m->bk[l]->data;
            const float*bv=(const float*)m->bv[l]->data;
            for(int i=0;i<q_dim;i++) m->q[i]+=bq[i];
            for(int i=0;i<kv_dim;i++){ kbuf[i]+=bk[i]; vbuf[i]+=bv[i]; }
        }
        if(m->qnorm[l]){            /* qwen3 per-head QK-norm, pre-RoPE */
            for(int h=0;h<p->n_heads;h++)
                rmsnorm(m->q+h*hd,m->q+h*hd,
                        (const float*)m->qnorm[l]->data,hd,p->norm_eps);
            for(int h=0;h<p->kv_heads;h++)
                rmsnorm(kbuf+h*hd,kbuf+h*hd,
                        (const float*)m->knorm[l]->data,hd,p->norm_eps);
        }
        for(int h=0;h<p->n_heads;h++){
            float*qh=m->q+h*hd;
            for(int i=0;i<hd/2;i++){
                float c=rcos[i],sn=rsin[i];
                float a=qh[i],b=qh[i+hd/2];
                qh[i]=a*c-b*sn;
                qh[i+hd/2]=a*sn+b*c;
            }
        }
        for(int h=0;h<p->kv_heads;h++){
            float*kh=kbuf+h*hd;
            for(int i=0;i<hd/2;i++){
                float c=rcos[i],sn=rsin[i];
                float a=kh[i],b=kh[i+hd/2];
                kh[i]=a*c-b*sn;
                kh[i+hd/2]=a*sn+b*c;
            }
        }
        if(m->kv_mode){
            size_t row=((size_t)l*m->ctx_cap+pos)*kv_dim;
            size_t srow=((size_t)l*m->ctx_cap+pos)*p->kv_heads;
            for(int h=0;h<p->kv_heads;h++){
                kv8_store(m->kcache8+row+h*hd,&m->kscale[srow+h],
                          kbuf+h*hd,hd);
                kv8_store(m->vcache8+row+h*hd,&m->vscale[srow+h],
                          vbuf+h*hd,hd);
            }
        }else{
            u16*kc=m->kcache+((size_t)l*m->ctx_cap+pos)*kv_dim;
            u16*vc=m->vcache+((size_t)l*m->ctx_cap+pos)*kv_dim;
            for(int i=0;i<kv_dim;i++){
                kc[i]=f32_to_f16(kbuf[i]);
                vc[i]=f32_to_f16(vbuf[i]);
            }
        }
        float scale=1.0f/f_sqrt((float)hd);
        for(int h=0;h<p->n_heads;h++){
            int kvh=h/group;
            float*qh=m->q+h*hd;
            float*outh=m->att+h*hd;
            for(int i=0;i<hd;i++) outh[i]=0;
            float maxv=-1e30f;
            for(int t=0;t<=pos;t++){
                float dot=0;
                if(m->kv_mode){
                    const i8*kt=m->kcache8+
                        ((size_t)l*m->ctx_cap+t)*kv_dim+kvh*hd;
                    for(int i=0;i<hd;i++) dot+=qh[i]*(float)kt[i];
                    dot*=m->kscale[((size_t)l*m->ctx_cap+t)*
                                   p->kv_heads+kvh];
                }else{
                    const u16*kt=m->kcache+
                        ((size_t)l*m->ctx_cap+t)*kv_dim+kvh*hd;
                    for(int i=0;i<hd;i++) dot+=qh[i]*f16_to_f32(kt[i]);
                }
                dot*=scale;
                m->scores[t]=dot;
                if(dot>maxv) maxv=dot;
            }
            float denom=0;
            for(int t=0;t<=pos;t++){
                float w=f_exp(m->scores[t]-maxv);
                denom+=w;
                if(m->kv_mode){
                    const i8*vt=m->vcache8+
                        ((size_t)l*m->ctx_cap+t)*kv_dim+kvh*hd;
                    float ws=w*m->vscale[((size_t)l*m->ctx_cap+t)*
                                         p->kv_heads+kvh];
                    for(int i=0;i<hd;i++) outh[i]+=ws*(float)vt[i];
                }else{
                    const u16*vt=m->vcache+
                        ((size_t)l*m->ctx_cap+t)*kv_dim+kvh*hd;
                    for(int i=0;i<hd;i++) outh[i]+=w*f16_to_f32(vt[i]);
                }
            }
            for(int i=0;i<hd;i++) outh[i]/=denom;
        }
        matvec(m->xb,m->wo[l],m->att,H,q_dim);
        for(int i=0;i<H;i++) m->x[i]+=m->xb[i];
        rmsnorm(m->xb,m->x,(const float*)m->ffn_norm[l]->data,H,p->norm_eps);
        matvec(m->hb,m->gate[l],m->xb,p->ffn,H);
        matvec(m->hb2,m->up[l],m->xb,p->ffn,H);
        for(int i=0;i<p->ffn;i++){
            float g=m->hb[i];
            m->hb[i]=(g/(1.0f+f_exp(-g)))*m->hb2[i];
        }
        matvec(m->xb,m->down[l],m->hb,H,p->ffn);
        for(int i=0;i<H;i++) m->x[i]+=m->xb[i];
    }
    rmsnorm(m->xb,m->x,(const float*)m->norm->data,H,p->norm_eps);
    matvec(m->logits,m->head,m->xb,p->vocab,H);
}
static float rng_float(void){
    struct llm_state*s=S();
    s->rng^=s->rng>>12; s->rng^=s->rng<<25; s->rng^=s->rng>>27;
    return (float)((s->rng*0x2545F4914F6CDD1Dull)>>40)/16777216.0f;
}
static int sample(float temp){
    Model*m=&S()->m;
    int best=0;
    if(temp<=0.0f){
        for(int i=1;i<m->p->vocab;i++)
            if(m->logits[i]>m->logits[best]) best=i;
        return best;
    }
    float maxv=m->logits[0];
    for(int i=1;i<m->p->vocab;i++)
        if(m->logits[i]>maxv) maxv=m->logits[i];
    double sum=0;
    for(int i=0;i<m->p->vocab;i++){
        m->logits[i]=f_exp((m->logits[i]-maxv)/temp);
        sum+=m->logits[i];
    }
    double r=rng_float()*sum;
    for(int i=0;i<m->p->vocab;i++){
        r-=m->logits[i];
        if(r<=0) return i;
    }
    return m->p->vocab-1;
}

/* ---------- IPC protocol ---------- */
static void flush_gen(int dst,int req){
    struct llm_state*s=S();
    if(s->gen_len<=0) return;
    char msg[320]; int pos=0;
    append_str(msg,&pos,"TOK ");
    append_int(msg,&pos,req);
    msg[pos++]=' ';
    for(int i=0;i<s->gen_len;i++) msg[pos++]=s->gen_buf[i];
    msg[pos]=0;
    svc_send(dst,msg,pos);
    s->gen_len=0;
}
static int poll_cancel(int req){
    struct llm_state*s=S();
    char msg[1024];
    int n=svc_recv(msg,sizeof msg-1,0);
    if(n<=0) return 0;
    msg[n]=0;
    int sender=svc_sender();
    if(s_starts(msg,"CANCEL ")){
        const char*p=msg+7;
        if(parse_int(&p)==req) return 1;
        return 0;
    }
    if(s->pending_count<4){
        struct pending*pe=&s->pending_q[s->pending_head];
        pe->sender=sender;
        s_copy(pe->msg,msg,sizeof pe->msg);
        s->pending_head=(s->pending_head+1)%4;
        s->pending_count++;
    }
    return 0;
}

/* ChatML prompt build. System prompt is deliberately short: at
 * in-OS TCG prefill speeds every system token costs seconds on the
 * larger packs. Qwen3 (arch 4) gets the empty think-block assistant
 * prefix (template enable_thinking=false); the soft /no_think user
 * switch was measured ignored by greedy Qwen3-0.6B host-side, and
 * thinking tokens at ~0.1 tok/s would be a latency liability. The
 * plan validator stays authoritative regardless of model output. */
static void build_chat_ids(IdVec*ids,const char*cur,int with_system){
    struct llm_state*s=S();
    const Pack*p=&s->pack;
    if(with_system){
        idvec_push(ids,(u32)p->im_start_id);
        encode_text("system\nYou are Noema, a helpful local "
                    "assistant.",ids);
        idvec_push(ids,(u32)p->im_end_id);
        encode_text("\n",ids);
    }
    idvec_push(ids,(u32)p->im_start_id);
    encode_text("user\n",ids);
    encode_text(cur,ids);
    idvec_push(ids,(u32)p->im_end_id);
    encode_text("\n",ids);
    idvec_push(ids,(u32)p->im_start_id);
    encode_text("assistant\n",ids);
    if(p->arch==4&&s->m.think_id>=0){
        idvec_push(ids,(u32)s->m.think_id);
        encode_text("\n\n",ids);
        idvec_push(ids,(u32)s->m.endthink_id);
        encode_text("\n\n",ids);
    }
}
static void handle_ask(int sender,char*msg){
    struct llm_state*s=S();
    const Pack*p=&s->pack;
    const char*cur=msg+4;
    int req=parse_int(&cur);
    int max_tokens=parse_int(&cur);
    int temp_x100=parse_int(&cur);
    int use_ctx=parse_int(&cur);
    while(*cur==' ') cur++;
    if(max_tokens<1) max_tokens=1;
    if(max_tokens>512) max_tokens=512;
    float temp=temp_x100/100.0f;
    IdVec ids={s->ids,0,MAX_IDS};
    int keep_ctx=(use_ctx==1&&s->ctx_started);
    if(use_ctx==2){
        encode_text(cur,&ids);
        s->ctx_pos=0; s->ctx_started=0;
    }else{
        if(!keep_ctx) s->ctx_pos=0;
        build_chat_ids(&ids,cur,!keep_ctx);
    }
    int ctx_cap=s->m.ctx_cap;
    if(s->ctx_pos+ids.n+max_tokens>ctx_cap){
        /* bounded KV: reset rather than overflow (chat restarts) */
        if(keep_ctx){
            s->ctx_pos=0; s->ctx_started=0;
            ids.n=0;
            build_chat_ids(&ids,cur,1);
        }
        if(ids.n+max_tokens>ctx_cap){
            /* truncate prompt from the left, keep the tail */
            int drop=ids.n+max_tokens-ctx_cap;
            if(drop>=ids.n) drop=ids.n-1;
            for(int i=0;i+drop<ids.n;i++) ids.ids[i]=ids.ids[i+drop];
            ids.n-=drop;
            s->ctx_pos=0;
        }
    }
    int start_tick=ticks();
    int pos=s->ctx_pos;
    for(int i=0;i<ids.n;i++) forward((int)ids.ids[i],pos++);
    int prefill_ticks=ticks()-start_tick;
    int generated=0,cancelled=0;
    s->gen_len=0;
    for(int g=0;g<max_tokens&&pos<ctx_cap;g++){
        int next=sample(temp);
        if(next==p->eos_id||next==p->im_end_id) break;
        char piece[64];
        int plen=decode_id((u32)next,piece,sizeof piece);
        for(int i=0;i<plen;i++){
            if(s->gen_len<(int)sizeof s->gen_buf-1)
                s->gen_buf[s->gen_len++]=piece[i];
        }
        generated++;
        s->stat_tokens++;
        if(s->gen_len>=48) flush_gen(sender,req);
        if(poll_cancel(req)){ cancelled=1; break; }
        if(g+1<max_tokens&&pos<ctx_cap) forward(next,pos++);
        else if(pos<ctx_cap){ forward(next,pos++); }
    }
    flush_gen(sender,req);
    if(use_ctx==1&&!cancelled){
        /* close the assistant turn in KV so chat can continue */
        IdVec tail={s->ids,0,MAX_IDS};
        idvec_push(&tail,(u32)p->im_end_id);
        encode_text("\n",&tail);
        for(int i=0;i<tail.n&&pos<ctx_cap;i++)
            forward((int)tail.ids[i],pos++);
        s->ctx_pos=pos;
        s->ctx_started=1;
    }else if(use_ctx!=1){
        s->ctx_pos=0; s->ctx_started=0;
    }else{
        s->ctx_pos=pos;
    }
    s->stat_requests++;
    char end[128]; int epos=0;
    append_str(end,&epos,"END ");
    append_int(end,&epos,req); end[epos++]=' ';
    append_int(end,&epos,generated); end[epos++]=' ';
    append_int(end,&epos,cancelled); end[epos++]=' ';
    append_int(end,&epos,ticks()-start_tick); end[epos++]=' ';
    append_int(end,&epos,ids.n); end[epos++]=' ';
    append_int(end,&epos,prefill_ticks);
    svc_send(sender,end,epos);
}
static void handle_msg(int sender,char*msg){
    struct llm_state*s=S();
    if(s_starts(msg,"ASK ")) handle_ask(sender,msg);
    else if(s_starts(msg,"PING")) svc_send(sender,"PONG",4);
    else if(s_starts(msg,"STATS")){
        char reply[160]; int pos=0;
        append_str(reply,&pos,"STAT ");
        append_int(reply,&pos,s->stat_requests); reply[pos++]=' ';
        append_int(reply,&pos,s->stat_tokens); reply[pos++]=' ';
        append_int(reply,&pos,s->ctx_pos); reply[pos++]=' ';
        append_int(reply,&pos,s->m.ctx_cap); reply[pos++]=' ';
        append_str(reply,&pos,s->name); reply[pos++]=' ';
        append_int(reply,&pos,(int)s->params); reply[pos++]=' ';
        append_int(reply,&pos,s->pack.vocab);
        append_str(reply,&pos," pack");
        svc_send(sender,reply,pos);
    }else if(s_starts(msg,"CLEARCTX")){
        s->ctx_pos=0; s->ctx_started=0;
        svc_send(sender,"CTXT ",5);
    }else if(s_starts(msg,"CTX")){
        char reply[96]; int pos=0;
        append_str(reply,&pos,"CTXT ");
        append_int(reply,&pos,s->ctx_pos);
        append_str(reply,&pos,"/");
        append_int(reply,&pos,s->m.ctx_cap);
        append_str(reply,&pos," kv tokens kept in cell");
        svc_send(sender,reply,pos);
    }else if(s_starts(msg,"TOKTEST ")){
        IdVec ids={s->ids,0,MAX_IDS};
        encode_text(msg+8,&ids);
        char reply[256]; int pos=0;
        append_str(reply,&pos,"TOKR ");
        append_int(reply,&pos,ids.n);
        reply[pos++]=' ';
        for(int i=0;i<ids.n&&pos<124;i++){
            char piece[64];
            int plen=decode_id(ids.ids[i],piece,sizeof piece);
            for(int j=0;j<plen&&pos<124;j++) reply[pos++]=piece[j];
        }
        reply[pos]=0;
        svc_send(sender,reply,pos);
    }
    /* CANCEL outside generation: nothing to cancel */
}

/* Kernel enters with esp 16-aligned and NO return address, but
 * compiled C assumes entry esp%16==12 (post-call). Entering C
 * directly shifts every frame by 4 and aligned SSE spills
 * (movaps in QuickJS JSValue passing) #GP. Naked trampoline:
 * the call itself restores the ABI alignment. */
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
    struct pack_launch*cfg=(struct pack_launch*)USER_ARENA;
    if(cfg->magic!=PACK_LAUNCH_MAGIC){
        print("[llm] bad launch config\n");
        exit(15);
    }
    struct llm_state*s=S();
    memset(s,0,sizeof *s);
    s_copy(s->name,cfg->name,sizeof s->name);
    s->demand_cap=cfg->demand_cap;
    char err_name[32]={0};
    int rc=pack_parse(&s->pack,(const u8*)USER_SHARED_VA,cfg->pack_len,(1<<1)|(1<<3)|(1<<4),
                      s->tensors,MAX_TENSORS,s->crc_table,err_name);
    if(rc!=0){
        print("[llm] pack '"); print(s->name);
        print("' validation failed (code "); print_int(rc);
        if(err_name[0]){ print(", tensor "); print(err_name); }
        print(") - service not started\n");
        exit(10);
    }
    u64 params=0;
    for(int i=0;i<s->pack.n_tensors;i++){
        u64 n=1;
        for(int d=0;d<s->tensors[i].ndims;d++) n*=s->tensors[i].dims[d];
        params+=n;
    }
    s->params=(u32)params;
    merge_hash_build();
    int ctx_cap=(int)cfg->ctx_cap;
    if(ctx_cap<64) ctx_cap=64;
    if(ctx_cap>s->pack.max_ctx) ctx_cap=s->pack.max_ctx;
    if(!s->merge_hash||model_init(ctx_cap,(int)cfg->kv_mode)!=0){
        print("[llm] model init failed (demand quota?)\n");
        exit(11);
    }
    s->rng=0x9E3779B97F4A7C15ull^((u64)(u32)ticks()*2654435761u)^
           (u64)(u32)getpid();
    print("[llm] service ready: model '"); print(s->name);
    print("' "); print_int((int)s->params);
    print(" params, ctx "); print_int(ctx_cap);
    print(", vocab "); print_int(s->pack.vocab);
    print(", layers "); print_int(s->pack.n_layers);
    print(", arch "); print_int(s->pack.arch);
    print(" packv"); print_int(s->pack.version);
    print(" flags "); print_int(s->pack.flags);
    print(s->m.kv_mode?", kv8 KV":", fp16 KV");
    print(", cell "); print_int(getpid());
    print(" (ring 3, RO shared weights, demand KV)\n");
    for(;;){
        char msg[1024];
        int sender;
        if(s->pending_count>0){
            struct pending*pe=&s->pending_q[s->pending_tail];
            sender=pe->sender;
            s_copy(msg,pe->msg,sizeof msg);
            s->pending_tail=(s->pending_tail+1)%4;
            s->pending_count--;
        }else{
            int n=svc_recv(msg,sizeof msg-1,1000);
            if(n<=0) continue;
            msg[n]=0;
            sender=svc_sender();
        }
        handle_msg(sender,msg);
    }
}
