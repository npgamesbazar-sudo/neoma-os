/* Romanized-Nepali -> Devanagari IME core (Noema v1.7).
 * Port of the v1.7 prep prototype (input/roman.py via its C port
 * input/cport/ime.c: 64/64 corpus exact, 2000/2000 differential).
 * Same tables and rules; tables are packed as NUL-separated
 * "token\0devanagari\0" blobs instead of pointer arrays to save
 * kernel-slot bytes. Freestanding: no malloc, caller buffer,
 * returns bytes written (excluding NUL) or -1 if too small.
 * Scheme: long vowels typed aa/ee/oo, capitals for retroflex
 * T/D/N/S, M = anusvara, ~ = chandrabindu; a small exception
 * dictionary covers non-phonetic common spellings (kathmandu,
 * dhanyabad, nepal, tapaai, ...). Included once, from gui.c. */
#ifndef NOEMA_IME_H
#define NOEMA_IME_H

static const char ime_vowels[]=
  "aa\0आ\0ai\0ऐ\0au\0औ\0ee\0ई\0ii\0ई\0oo\0ऊ\0ri\0ऋ\0uu\0ऊ\0"
  "a\0अ\0e\0ए\0i\0इ\0o\0ओ\0u\0उ\0";
static const char ime_matras[]=
  "aa\0ा\0ai\0ै\0au\0ौ\0ee\0ी\0ii\0ी\0oo\0ू\0ri\0ृ\0uu\0ू\0"
  "a\0\0e\0े\0i\0ि\0o\0ो\0u\0ु\0";
static const char ime_cons[]=
  "chh\0छ\0ksh\0क्ष\0bh\0भ\0ch\0च\0dh\0ध\0gh\0घ\0gy\0ज्ञ\0jh\0झ\0"
  "kh\0ख\0ng\0ङ\0ny\0ञ\0ph\0फ\0sh\0श\0th\0थ\0tr\0त्र\0Dh\0ढ\0Th\0ठ\0"
  "b\0ब\0d\0द\0f\0फ\0g\0ग\0h\0ह\0j\0ज\0k\0क\0l\0ल\0m\0म\0n\0न\0"
  "p\0प\0r\0र\0s\0स\0t\0त\0v\0व\0w\0व\0y\0य\0D\0ड\0N\0ण\0S\0ष\0T\0ट\0";
static const char ime_signs[]="M\0ं\0~\0ँ\0";
static const char ime_exceptions[]=
  "aaja\0आज\0aama\0आमा\0bhaat\0भात\0bholi\0भोलि\0buwa\0बुवा\0"
  "chaamal\0चामल\0chiyaa\0चिया\0dhanyabaad\0धन्यवाद\0dhanyabad\0धन्यवाद\0"
  "dudh\0दुध\0ghar\0घर\0hajur\0हजुर\0hijo\0हिजो\0kafi\0कफी\0"
  "kathmandu\0काठमाडौं\0keta\0केटा\0keti\0केटी\0khaana\0खाना\0"
  "manchhe\0मान्छे\0masu\0मासु\0mero\0मेरो\0naramro\0नराम्रो\0"
  "nepal\0नेपाल\0nepali\0नेपाली\0paani\0पानी\0pradhaanmantree\0प्रधानमन्त्री\0"
  "pradhaanmantri\0प्रधानमन्त्री\0ramro\0राम्रो\0saathi\0साथी\0sabji\0सब्जी\0"
  "sanchai\0सन्चै\0sano\0सानो\0sarkaar\0सरकार\0school\0स्कुल\0"
  "tapaai\0तपाईं\0thulo\0ठूलो\0timro\0तिम्रो\0";

struct ime_pair { const char*tok,*dev; };
static int __attribute__((noinline,optimize("Os"))) ime_match(const char*tab,const char*s,int maxlen,
                     struct ime_pair*out){
    /* tables are longest-token-first; first match wins */
    for(const char*p=tab;*p;){
        const char*dev=p+strlen(p)+1;
        int l=(int)strlen(p);
        if(l<=maxlen&&!strncmp(s,p,l)){ out->tok=p; out->dev=dev; return l; }
        p=dev+strlen(dev)+1;
    }
    return 0;
}
struct ime_out { char*buf; int cap,n,err; };
static void __attribute__((noinline,optimize("Os"))) ime_emit(struct ime_out*o,const char*s){
    int l=(int)strlen(s);
    if(o->n+l>=o->cap){ o->err=1; return; }
    memcpy(o->buf+o->n,s,l); o->n+=l;
}
static void __attribute__((noinline,optimize("Os"))) ime_emit_ch(struct ime_out*o,char c){
    char s[2]={c,0}; ime_emit(o,s);
}
#define IME_MAXTOK 128
struct ime_tok { struct ime_pair pair; int kind; char ch; };
/* kind: 0 cons, 1 vowel, 2 sign, 3 other */
static int __attribute__((noinline,optimize("Os"))) ime_tokenize(const char*w,int wlen,struct ime_tok*toks){
    static const char*tabs[3];
    tabs[0]=ime_cons; tabs[1]=ime_vowels; tabs[2]=ime_signs;
    int n=0,i=0;
    while(i<wlen&&n<IME_MAXTOK){
        struct ime_pair best={0,0}; int blen=0,bkind=3;
        for(int k=0;k<3;k++){
            struct ime_pair p={0,0}; int len=ime_match(tabs[k],w+i,wlen-i,&p);
            if(len>blen){ best=p; blen=len; bkind=k; }
        }
        if(best.tok){ toks[n].pair=best; toks[n].kind=bkind; toks[n].ch=0;
                      n++; i+=blen; }
        else { toks[n].pair.tok=0; toks[n].kind=3; toks[n].ch=w[i];
               n++; i++; }
    }
    return n;
}
static const char*__attribute__((noinline,optimize("Os"))) ime_matra_for(const char*vowel_tok){
    for(const char*p=ime_matras;*p;){
        const char*dev=p+strlen(p)+1;
        if(!strcmp(p,vowel_tok)) return dev;
        p=dev+strlen(dev)+1;
    }
    return "";
}
static int __attribute__((noinline,optimize("Os"))) ime_is_punct(char c){
    return c=='.'||c==','||c=='!'||c=='?'||c==';'||c==':';
}
static void __attribute__((noinline,optimize("Os"))) ime_convert_word(const char*w,int wlen,struct ime_out*o){
    int lead=0,tail=wlen;
    while(lead<wlen&&ime_is_punct(w[lead])) lead++;
    while(tail>lead&&ime_is_punct(w[tail-1])) tail--;
    int core_len=tail-lead,lower=core_len>0;
    for(int i=lead;i<tail;i++)
        if(w[i]>='A'&&w[i]<='Z') lower=0;
    if(lower){
        for(const char*p=ime_exceptions;*p;){
            const char*dev=p+strlen(p)+1;
            if((int)strlen(p)==core_len&&!strncmp(w+lead,p,core_len)){
                for(int j=0;j<lead;j++) ime_emit_ch(o,w[j]);
                ime_emit(o,dev);
                for(int j=tail;j<wlen;j++) ime_emit_ch(o,w[j]);
                return;
            }
            p=dev+strlen(dev)+1;
        }
    }
    struct ime_tok toks[IME_MAXTOK];
    int n=ime_tokenize(w,wlen,toks);
    for(int i=0;i<n;i++){
        struct ime_tok*t=&toks[i];
        struct ime_tok*nxt=i+1<n?&toks[i+1]:0;
        if(t->kind==0){
            const char*base=t->pair.dev;
            if(!strcmp(t->pair.tok,"sh")&&nxt&&nxt->kind==0&&
               (!strcmp(nxt->pair.tok,"N")||!strcmp(nxt->pair.tok,"T")||
                !strcmp(nxt->pair.tok,"Th")||!strcmp(nxt->pair.tok,"D")||
                !strcmp(nxt->pair.tok,"Dh")))
                base="ष";               /* retroflex assimilation */
            ime_emit(o,base);
            if(nxt&&nxt->kind==1) ime_emit(o,ime_matra_for(nxt->pair.tok));
            else if(nxt&&(nxt->kind==0||(nxt->kind==3&&nxt->ch=='\'')))
                ime_emit(o,"्");        /* halant */
        } else if(t->kind==1){
            struct ime_tok*prev=i>0?&toks[i-1]:0;
            if(!(prev&&prev->kind==0)) ime_emit(o,t->pair.dev);
        } else if(t->kind==2){
            ime_emit(o,t->pair.dev);
        } else if(t->ch!='\''){
            ime_emit_ch(o,t->ch);
        }
    }
}
static int __attribute__((noinline,optimize("Os"))) ime_convert(const char*roman,char*out,int out_cap){
    struct ime_out o={out,out_cap,0,0};
    const char*p=roman;
    int first=1;
    while(*p){
        const char*sp=strchr(p,' ');
        int wlen=sp?(int)(sp-p):(int)strlen(p);
        if(!first) ime_emit_ch(&o,' ');
        first=0;
        ime_convert_word(p,wlen,&o);
        if(!sp) break;
        p=sp+1;
    }
    if(o.err||o.n>=out_cap) return -1;
    out[o.n]=0;
    return o.n;
}
#endif
