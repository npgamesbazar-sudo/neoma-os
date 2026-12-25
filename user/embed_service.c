/* Noema embedding service cell: BERT encoder packs (all-MiniLM-L6-v2
 * mean-pooling, bge-small-en-v1.5 CLS-pooling pack v2 flag 4;
 * v1.6 "Many Minds") in ring 3. WordPiece tokenization, encoder forward,
 * pool (mean or CLS by pack flag) + L2 normalize, exactly
 * as the verified host prototype (embed_host.c, numpy oracle
 * embed_ref.py). Weights are RO shared pages; activations live in
 * the demand region under quota. ai-agent principal only.
 *
 * IPC: PING->PONG; EMBED req <text> -> binary "EMBV req dim " +
 * int16[dim] (unit vector scaled by 30000); STATS. */
#include "packrt.h"

#define MAX_TENSORS 320  /* bge 197 tensors (MiniLM 101) */
#define MAX_SEQ 256
typedef struct { u32 hash; int id; int used; } VocabEnt;
typedef struct {
    const Pack*p;
    const Tensor*emb_word,*emb_pos,*emb_type,*emb_norm_w,*emb_norm_b;
    const Tensor*q[64],*q_b[64],*k[64],*k_b[64],*v[64],*v_b[64];
    const Tensor*attn_out[64],*attn_out_b[64];
    const Tensor*attn_norm_w[64],*attn_norm_b[64];
    const Tensor*ffn_in[64],*ffn_in_b[64],*ffn_out[64],*ffn_out_b[64];
    const Tensor*ffn_norm_w[64],*ffn_norm_b[64];
    float*x,*qbuf,*kbuf,*vbuf,*ctx,*tmp,*hb,*scores,*out;
    int seq_cap;
} Bert;
struct embed_state {
    Pack pack;
    Tensor tensors[MAX_TENSORS];
    u32 crc_table[256];
    Bert m;
    VocabEnt*vocab_hash;
    u32 vocab_hash_size;
    u32 alloc_off,demand_cap;
    int stat_requests;
    u32 params;
    char name[32];
    u32 ids[MAX_SEQ];
    u8 word[2200];
};
static struct embed_state*S(void){
    return (struct embed_state*)(USER_ARENA+0x100);
}
static void*bump(u64 bytes){
    struct embed_state*s=S();
    u64 off=((u64)s->alloc_off+15)&~15ull;
    if(bytes>s->demand_cap||off+bytes>s->demand_cap) return NULL;
    s->alloc_off=(u32)(off+bytes);
    return (void*)(USER_DEMAND_VA+(u32)off);
}

/* ---------- WordPiece tokenizer ---------- */
static u32 fnv1a(const u8*s,size_t n){
    u32 h=2166136261u;
    for(size_t i=0;i<n;i++){ h^=s[i]; h*=16777619u; }
    return h;
}
static void vocab_hash_build(void){
    struct embed_state*s=S();
    const Pack*p=&s->pack;
    s->vocab_hash_size=1;
    while(s->vocab_hash_size<(u32)p->vocab*3) s->vocab_hash_size<<=1;
    s->vocab_hash=bump((u64)s->vocab_hash_size*sizeof(VocabEnt));
    if(!s->vocab_hash) return;
    memset(s->vocab_hash,0,s->vocab_hash_size*sizeof(VocabEnt));
    for(int id=0;id<p->vocab;id++){
        const u8*tok=p->tok_blob+p->tok_offsets[id];
        size_t len=p->tok_offsets[id+1]-p->tok_offsets[id];
        u32 h=fnv1a(tok,len);
        u32 slot=h&(s->vocab_hash_size-1);
        while(s->vocab_hash[slot].used) slot=(slot+1)&(s->vocab_hash_size-1);
        s->vocab_hash[slot].hash=h;
        s->vocab_hash[slot].id=id;
        s->vocab_hash[slot].used=1;
    }
}
static int vocab_lookup(const u8*str,size_t n){
    struct embed_state*s=S();
    const Pack*p=&s->pack;
    if(!s->vocab_hash||!s->vocab_hash_size) return -1;
    u32 h=fnv1a(str,n);
    u32 slot=h&(s->vocab_hash_size-1);
    while(s->vocab_hash[slot].used){
        int id=s->vocab_hash[slot].id;
        size_t len=p->tok_offsets[id+1]-p->tok_offsets[id];
        if(s->vocab_hash[slot].hash==h&&len==n&&
           memcmp(p->tok_blob+p->tok_offsets[id],str,n)==0)
            return id;
        slot=(slot+1)&(s->vocab_hash_size-1);
    }
    return -1;
}
static int utf8_encode(u32 cp,u8*out){
    if(cp<0x80){ out[0]=(u8)cp; return 1; }
    if(cp<0x800){
        out[0]=(u8)(0xC0|(cp>>6)); out[1]=(u8)(0x80|(cp&0x3F)); return 2;
    }
    if(cp<0x10000){
        out[0]=(u8)(0xE0|(cp>>12)); out[1]=(u8)(0x80|((cp>>6)&0x3F));
        out[2]=(u8)(0x80|(cp&0x3F)); return 3;
    }
    out[0]=(u8)(0xF0|(cp>>18)); out[1]=(u8)(0x80|((cp>>12)&0x3F));
    out[2]=(u8)(0x80|((cp>>6)&0x3F)); out[3]=(u8)(0x80|(cp&0x3F));
    return 4;
}
/* BERT uncased: lowercase + strip accents (approximation, as host). */
static u32 normalize_cp(u32 cp){
    if(cp>=0x300&&cp<=0x36F) return 0;
    if(cp>='A'&&cp<='Z') cp+=32;
    else if(cp>=0xC0&&cp<=0xDE&&cp!=0xD7) cp+=32;
    else if(cp>=0x391&&cp<=0x3A1) cp+=32;
    else if(cp>=0x3A3&&cp<=0x3AB) cp+=32;
    else if(cp>=0x410&&cp<=0x42F) cp+=32;
    if(cp>=0xE0&&cp<=0xE5) return 'a';
    if(cp==0xE6) return cp;
    if(cp==0xE7) return 'c';
    if(cp>=0xE8&&cp<=0xEB) return 'e';
    if(cp>=0xEC&&cp<=0xEF) return 'i';
    if(cp==0xF0) return cp;
    if(cp==0xF1) return 'n';
    if(cp>=0xF2&&cp<=0xF6) return 'o';
    if(cp==0xF8) return 'o';
    if(cp>=0xF9&&cp<=0xFC) return 'u';
    if(cp==0xFD||cp==0xFF) return 'y';
    if(cp==0xFE) return cp;
    if(cp>=0x100&&cp<=0x17F){
        static const char base[]=
            "aaaaaa" "cc" "cccc" "dddd" "eeeee" "eeee" "gggg" "gggg"
            "hhhh" "iiiiii" "ii" "jj" "kk" "llllll" "ll" "nnnnnn" "nn"
            "oooooo" "oo" "rrrrrr" "ssss" "ssss" "tttt" "tt"
            "uuuuuu" "uuuu" "yy" "zzzzzz" "s";
        u32 idx=cp-0x100;
        if(idx<sizeof(base)-1&&base[idx]) return (u8)base[idx];
    }
    return cp;
}
static int cp_is_space(u32 cp){
    return cp==' '||cp=='\t'||cp=='\n'||cp=='\r'||cp==0x0B||cp==0x0C||
           cp==0xA0||cp==0x1680||(cp>=0x2000&&cp<=0x200A)||
           cp==0x2028||cp==0x2029||cp==0x202F||cp==0x205F||cp==0x3000;
}
static int cp_is_punct(u32 cp){
    if(cp<0x80){
        const char*punct="!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
        for(int i=0;punct[i];i++) if((u32)punct[i]==cp) return 1;
        return 0;
    }
    if(cp>=0x2000&&cp<=0x206F) return 1;
    if(cp>=0x3000&&cp<=0x303F) return 1;
    if(cp>=0xFF01&&cp<=0xFF0F) return 1;
    if(cp>=0xFF1A&&cp<=0xFF20) return 1;
    if(cp>=0xFF3B&&cp<=0xFF40) return 1;
    if(cp>=0xFF5B&&cp<=0xFF65) return 1;
    if(cp==0xA1||cp==0xAB||cp==0xBB||cp==0xBF) return 1;
    return 0;
}
typedef struct { u32*ids; int n,cap; } IdVec;
static void idvec_push(IdVec*v,u32 id){
    if(v->n<v->cap) v->ids[v->n++]=id;
}
static void wordpiece_word(const u8*word,size_t n,int unk_id,IdVec*out){
    if(n>100){ idvec_push(out,(u32)unk_id); return; }
    u32 sub[128];
    int nsub=0;
    size_t start=0;
    while(start<n){
        size_t end=n;
        int found=-1;
        while(end>start){
            u8 cand[104];
            size_t clen=0;
            if(start>0){ cand[0]='#'; cand[1]='#'; clen=2; }
            memcpy(cand+clen,word+start,end-start);
            clen+=end-start;
            found=vocab_lookup(cand,clen);
            if(found>=0) break;
            end--;
        }
        if(found<0){ idvec_push(out,(u32)unk_id); return; }
        sub[nsub++]=(u32)found;
        start=end;
    }
    for(int i=0;i<nsub;i++) idvec_push(out,sub[i]);
}
static int encode_text(const char*text,IdVec*out){
    struct embed_state*s=S();
    int cls=vocab_lookup((const u8*)"[CLS]",5);
    int sep=vocab_lookup((const u8*)"[SEP]",5);
    int unk=vocab_lookup((const u8*)"[UNK]",5);
    if(cls<0||sep<0||unk<0) return -1;
    idvec_push(out,(u32)cls);
    const u8*str=(const u8*)text;
    size_t n=strlen(text);
    if(n>1000) n=1000;
    size_t wlen=0;
    for(size_t i=0;i<n;){
        u32 cp; int len=utf8_decode(str+i,n-i,&cp);
        i+=(size_t)len;
        cp=normalize_cp(cp);
        if(cp==0) continue;
        if(cp_is_space(cp)){
            if(wlen){ wordpiece_word(s->word,wlen,unk,out); wlen=0; }
        }else if(cp_is_punct(cp)){
            if(wlen){ wordpiece_word(s->word,wlen,unk,out); wlen=0; }
            u8 buf[4];
            int bl=utf8_encode(cp,buf);
            wordpiece_word(buf,(size_t)bl,unk,out);
        }else{
            if(wlen<sizeof s->word-8)
                wlen+=(size_t)utf8_encode(cp,s->word+wlen);
        }
    }
    if(wlen) wordpiece_word(s->word,wlen,unk,out);
    idvec_push(out,(u32)sep);
    return 0;
}

/* ---------- BERT forward ---------- */
static void layernorm(float*x,const Tensor*w,const Tensor*b,
                      int n,float eps){
    const float*wv=(const float*)w->data;
    const float*bv=(const float*)b->data;
    double mu=0;
    for(int i=0;i<n;i++) mu+=x[i];
    mu/=n;
    double var=0;
    for(int i=0;i<n;i++){ double d=x[i]-mu; var+=d*d; }
    var/=n;
    float scale=1.0f/f_sqrt((float)(var+eps));
    for(int i=0;i<n;i++) x[i]=(x[i]-(float)mu)*scale*wv[i]+bv[i];
}
static void linear(float*y,const float*x,const Tensor*w,
                   const Tensor*bias,int n,int rows,int cols){
    const float*bv=bias?(const float*)bias->data:NULL;
    for(int t=0;t<n;t++){
        matvec(y+(size_t)t*rows,w,x+(size_t)t*cols,rows,cols);
        if(bv)
            for(int i=0;i<rows;i++) y[(size_t)t*rows+i]+=bv[i];
    }
}
static int bert_init(int seq_cap){
    struct embed_state*s=S();
    Bert*m=&s->m;
    const Pack*p=&s->pack;
    memset(m,0,sizeof *m);
    m->p=p;
    if(p->n_layers>64) return -1;
    m->emb_word=find_tensor(p,"embed.word");
    m->emb_pos=find_tensor(p,"embed.pos");
    m->emb_type=find_tensor(p,"embed.type");
    m->emb_norm_w=find_tensor(p,"embed.norm_w");
    m->emb_norm_b=find_tensor(p,"embed.norm_b");
    if(!m->emb_word||!m->emb_pos||!m->emb_type||
       !m->emb_norm_w||!m->emb_norm_b) return -1;
    /* exact shapes/dtypes vs config before any matvec reads
     * them (fuzz class 3); pos/type rows are minimums */
    if(!expect2(m->emb_word,p->vocab,p->hidden,1)||
       m->emb_pos->ndims!=2||(int)m->emb_pos->dims[0]<p->max_ctx||
       (int)m->emb_pos->dims[1]!=p->hidden||
       (m->emb_pos->dtype!=0&&m->emb_pos->dtype!=2)||
       m->emb_type->ndims!=2||(int)m->emb_type->dims[0]<2||
       (int)m->emb_type->dims[1]!=p->hidden||
       (m->emb_type->dtype!=0&&m->emb_type->dtype!=2)||
       !expect1(m->emb_norm_w,p->hidden)||
       !expect1(m->emb_norm_b,p->hidden)) return -4;
    char name[32];
    static const char*suffixes[14]={"q","q_b","k","k_b","v","v_b",
        "attn_out","attn_out_b","attn_norm_w","attn_norm_b",
        "ffn_in","ffn_in_b","ffn_out","ffn_out_b"};
    /* ffn_norm handled separately below (14+2=16 tensors/layer) */
    for(int i=0;i<p->n_layers;i++){
        const Tensor**dsts[16]={m->q,m->q_b,m->k,m->k_b,m->v,m->v_b,
            m->attn_out,m->attn_out_b,m->attn_norm_w,m->attn_norm_b,
            m->ffn_in,m->ffn_in_b,m->ffn_out,m->ffn_out_b,
            m->ffn_norm_w,m->ffn_norm_b};
        static const char*all[16]={"q","q_b","k","k_b","v","v_b",
            "attn_out","attn_out_b","attn_norm_w","attn_norm_b",
            "ffn_in","ffn_in_b","ffn_out","ffn_out_b",
            "ffn_norm_w","ffn_norm_b"};
        (void)suffixes;
        for(int j=0;j<16;j++){
            int pos=0;
            name[pos++]='L';
            name[pos++]=(char)('0'+(i/10)%10);
            name[pos++]=(char)('0'+i%10);
            name[pos++]='.';
            const char*suf=all[j];
            while(*suf) name[pos++]=*suf++;
            name[pos]=0;
            dsts[j][i]=find_tensor(p,name);
            if(!dsts[j][i]) return -2;
        }
        if(!expect2(m->q[i],p->hidden,p->hidden,1)||
           !expect2(m->k[i],p->hidden,p->hidden,1)||
           !expect2(m->v[i],p->hidden,p->hidden,1)||
           !expect2(m->attn_out[i],p->hidden,p->hidden,1)||
           !expect2(m->ffn_in[i],p->ffn,p->hidden,1)||
           !expect2(m->ffn_out[i],p->hidden,p->ffn,1)||
           !expect1(m->q_b[i],p->hidden)||
           !expect1(m->k_b[i],p->hidden)||
           !expect1(m->v_b[i],p->hidden)||
           !expect1(m->attn_out_b[i],p->hidden)||
           !expect1(m->attn_norm_w[i],p->hidden)||
           !expect1(m->attn_norm_b[i],p->hidden)||
           !expect1(m->ffn_in_b[i],p->ffn)||
           !expect1(m->ffn_out_b[i],p->hidden)||
           !expect1(m->ffn_norm_w[i],p->hidden)||
           !expect1(m->ffn_norm_b[i],p->hidden)) return -4;
    }
    int H=p->hidden;
    m->seq_cap=seq_cap;
    m->x=bump((u64)seq_cap*H*4);
    m->qbuf=bump((u64)seq_cap*H*4);
    m->kbuf=bump((u64)seq_cap*H*4);
    m->vbuf=bump((u64)seq_cap*H*4);
    m->ctx=bump((u64)seq_cap*H*4);
    m->tmp=bump((u64)seq_cap*H*4);
    m->hb=bump((u64)seq_cap*p->ffn*4);
    m->scores=bump((u64)seq_cap*4);
    m->out=bump((u64)H*4);
    if(!m->x||!m->qbuf||!m->kbuf||!m->vbuf||!m->ctx||!m->tmp||
       !m->hb||!m->scores||!m->out) return -3;
    return 0;
}
static void bert_embed(const u32*ids,int n,float*out){
    Bert*m=&S()->m;
    const Pack*p=m->p;
    if(n<1) n=1;
    if(n>m->seq_cap) n=m->seq_cap;
    int H=p->hidden,hd=p->head_dim,nh=p->n_heads;
    float*x=m->x,*q=m->qbuf,*k=m->kbuf,*v=m->vbuf;
    float*ctx=m->ctx,*tmp=m->tmp,*hb=m->hb,*scores=m->scores;
    for(int t=0;t<n;t++){
        float*row=x+(size_t)t*H;
        for(int i=0;i<H;i++) row[i]=0;
        dequant_row(row,m->emb_word,
                    ids[t]<(u32)p->vocab?(int)ids[t]:0,H,1);
        dequant_row(row,m->emb_pos,t,H,1);
        dequant_row(row,m->emb_type,0,H,1);
        layernorm(row,m->emb_norm_w,m->emb_norm_b,H,p->norm_eps);
    }
    float scale=1.0f/f_sqrt((float)hd);
    for(int l=0;l<p->n_layers;l++){
        linear(q,x,m->q[l],m->q_b[l],n,H,H);
        linear(k,x,m->k[l],m->k_b[l],n,H,H);
        linear(v,x,m->v[l],m->v_b[l],n,H,H);
        for(int h=0;h<nh;h++){
            for(int i=0;i<n;i++){
                const float*qh=q+(size_t)i*H+h*hd;
                float maxv=-1e30f;
                for(int j=0;j<n;j++){
                    const float*kh=k+(size_t)j*H+h*hd;
                    float dot=0;
                    for(int d=0;d<hd;d++) dot+=qh[d]*kh[d];
                    scores[j]=dot*scale;
                    if(scores[j]>maxv) maxv=scores[j];
                }
                float denom=0;
                for(int j=0;j<n;j++){
                    scores[j]=f_exp(scores[j]-maxv);
                    denom+=scores[j];
                }
                float*outh=ctx+(size_t)i*H+h*hd;
                for(int d=0;d<hd;d++) outh[d]=0;
                for(int j=0;j<n;j++){
                    float w=scores[j]/denom;
                    const float*vh=v+(size_t)j*H+h*hd;
                    for(int d=0;d<hd;d++) outh[d]+=w*vh[d];
                }
            }
        }
        linear(tmp,ctx,m->attn_out[l],m->attn_out_b[l],n,H,H);
        for(int t=0;t<n;t++){
            float*row=x+(size_t)t*H;
            for(int i=0;i<H;i++) row[i]+=tmp[(size_t)t*H+i];
            layernorm(row,m->attn_norm_w[l],m->attn_norm_b[l],H,p->norm_eps);
        }
        linear(hb,x,m->ffn_in[l],m->ffn_in_b[l],n,p->ffn,H);
        for(int i=0;i<n*p->ffn;i++){
            float g=hb[i];
            hb[i]=0.5f*g*(1.0f+f_erf(g/1.41421356f));  /* exact GELU */
        }
        linear(tmp,hb,m->ffn_out[l],m->ffn_out_b[l],n,H,p->ffn);
        for(int t=0;t<n;t++){
            float*row=x+(size_t)t*H;
            for(int i=0;i<H;i++) row[i]+=tmp[(size_t)t*H+i];
            layernorm(row,m->ffn_norm_w[l],m->ffn_norm_b[l],H,p->norm_eps);
        }
    }
    for(int i=0;i<H;i++) out[i]=0;
    if(p->flags&4){
        /* bge CLS pooling: sentence vector is token 0 ([CLS]) */
        for(int i=0;i<H;i++) out[i]=x[i];
    }else{
        for(int t=0;t<n;t++)
            for(int i=0;i<H;i++) out[i]+=x[(size_t)t*H+i];
        for(int i=0;i<H;i++) out[i]/=n;
    }
    double norm=0;
    for(int i=0;i<H;i++) norm+=(double)out[i]*out[i];
    norm=norm>0?f_sqrt((float)norm):1.0f;
    for(int i=0;i<H;i++) out[i]=(float)(out[i]/norm);
}

static void handle_msg(int sender,char*msg){
    struct embed_state*s=S();
    if(s_starts(msg,"PING")){ svc_send(sender,"PONG",4); return; }
    if(s_starts(msg,"STATS")){
        char reply[128]; int pos=0;
        append_str(reply,&pos,"STAT ");
        append_int(reply,&pos,s->stat_requests); reply[pos++]=' ';
        append_str(reply,&pos,s->name); reply[pos++]=' ';
        append_int(reply,&pos,(int)s->params); reply[pos++]=' ';
        append_int(reply,&pos,s->pack.hidden);
        svc_send(sender,reply,pos);
        return;
    }
    if(s_starts(msg,"EMBED ")){
        const char*cur=msg+6;
        int req=parse_int(&cur);
        while(*cur==' ') cur++;
        IdVec ids={s->ids,0,s->m.seq_cap};
        char reply[1200];
        if(encode_text(cur,&ids)!=0||ids.n<2){
            int pos=0;
            append_str(reply,&pos,"EMBERR ");
            append_int(reply,&pos,req);
            svc_send(sender,reply,pos);
            return;
        }
        bert_embed(ids.ids,ids.n,s->m.out);
        s->stat_requests++;
        int dim=s->pack.hidden;
        int pos=0;
        append_str(reply,&pos,"EMBV ");
        append_int(reply,&pos,req); reply[pos++]=' ';
        append_int(reply,&pos,dim); reply[pos++]=' ';
        for(int i=0;i<dim&&pos+2<=(int)sizeof reply;i++){
            int v=(int)(s->m.out[i]*30000.0f);
            if(v>32767) v=32767;
            if(v<-32768) v=-32768;
            reply[pos++]=(char)(v&0xFF);
            reply[pos++]=(char)((v>>8)&0xFF);
        }
        svc_send(sender,reply,pos);
        return;
    }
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
        print("[embed] bad launch config\n");
        exit(15);
    }
    struct embed_state*s=S();
    memset(s,0,sizeof *s);
    s_copy(s->name,cfg->name,sizeof s->name);
    s->demand_cap=cfg->demand_cap;
    char err_name[32]={0};
    int rc=pack_parse(&s->pack,(const u8*)USER_SHARED_VA,cfg->pack_len,(1<<2),
                      s->tensors,MAX_TENSORS,s->crc_table,err_name);
    if(rc!=0){
        print("[embed] pack '"); print(s->name);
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
    vocab_hash_build();
    int seq_cap=(int)cfg->ctx_cap;
    if(seq_cap<16) seq_cap=128;
    if(seq_cap>MAX_SEQ) seq_cap=MAX_SEQ;
    if(seq_cap>s->pack.max_ctx) seq_cap=s->pack.max_ctx;
    if(!s->vocab_hash||bert_init(seq_cap)!=0){
        print("[embed] model init failed (demand quota?)\n");
        exit(11);
    }
    print("[embed] service ready: model '"); print(s->name);
    print("' "); print_int((int)s->params);
    print(" params, dim "); print_int(s->pack.hidden);
    print(", seq "); print_int(seq_cap);
    print((s->pack.flags&4)?", cls-pool":", mean-pool");
    print(", cell "); print_int(getpid());
    print(" (ring 3, RO shared weights)\n");
    for(;;){
        char msg[1200];
        int n=svc_recv(msg,sizeof msg-1,1000);
        if(n<=0) continue;
        msg[n]=0;
        handle_msg(svc_sender(),msg);
    }
}
