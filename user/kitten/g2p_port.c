#include "g2p_port.h"
static unsigned rd32(const unsigned char *p){
  return p[0]|(p[1]<<8)|(p[2]<<16)|((unsigned)p[3]<<24);
}
static int word_cmp(const unsigned char *w,int wl,const char *word,int len){
  int n=wl<len?wl:len;
  for(int i=0;i<n;i++){
    if(w[i]!=(unsigned char)word[i]) return w[i]<(unsigned char)word[i]?-1:1;
  }
  return wl<len?-1:(wl>len?1:0);
}
/* Build offset index lazily into caller scratch? For prep, linear
 * scan with early exit is O(n); binary search needs index.
 * Index built once into static arena by g2p_index(). */
/* Index state in caller buffers (RO code pages, no BSS writes):
 * g2p_index fills idx_off_out; lookup uses the last indexed pack
 * via file-scope pointers set once at init... pointers are also
 * mutable, so state travels in a caller struct instead. */
struct g2p_state { const unsigned char *pack; unsigned *off;
                   unsigned count; };
int g2p_index(const unsigned char *pack,unsigned pack_len,
              unsigned *idx_off,unsigned idx_cap,void *state){
  if(pack_len<12||pack[0]!='N'||pack[1]!='K'||pack[2]!='T'||pack[3]!='G')
    return -1;
  unsigned idx_count=rd32(pack+8);
  if(idx_count>idx_cap) return -1;
  unsigned off=12;
  for(unsigned i=0;i<idx_count;i++){
    if(off+2>pack_len) return -1;
    idx_off[i]=off;
    off+=2+pack[off]+pack[off+1];
  }
  if(off>pack_len) return -1;
  struct g2p_state *st=(struct g2p_state*)state;
  st->pack=pack; st->off=idx_off; st->count=idx_count;
  return (int)idx_count;
}
int g2p_lookup(const unsigned char *pack,unsigned pack_len,
               const char *word,int word_len,unsigned char *ids,
               const void *state){
  (void)pack_len;
  const struct g2p_state *st=(const struct g2p_state*)state;
  if(!st||pack!=st->pack) return -1;
  unsigned lo=0,hi=st->count;
  while(lo<hi){
    unsigned mid=(lo+hi)/2;
    const unsigned char *e=pack+st->off[mid];
    int c=word_cmp(e+2,e[0],word,word_len);
    if(c==0){
      int n=e[1];
      for(int i=0;i<n;i++) ids[i]=e[2+e[0]+i];
      return n;
    }
    if(c<0) lo=mid+1; else hi=mid;
  }
  return -1;
}
static const char *ones[]={"zero","one","two","three","four","five",
  "six","seven","eight","nine","ten","eleven","twelve","thirteen",
  "fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"};
static const char *tens[]={"","","twenty","thirty","forty","fifty",
  "sixty","seventy","eighty","ninety"};
static int emit_word(const unsigned char *pack,unsigned pack_len,
                     const char *word,int *ids,int max_ids,int n,int *first,
                     const void *state){
  unsigned char ph[32];
  int wl=0; while(word[wl]) wl++;
  int pn=g2p_lookup(pack,pack_len,word,wl,ph,state);
  if(pn<0) return n;
  if(!*first){ if(n>=max_ids) return -1;
        ids[n++]=16; }
  *first=0;
  for(int j=0;j<pn;j++){ if(n>=max_ids) return -1;
            ids[n++]=ph[j]; }
  return n;
}
static int emit_number(const unsigned char *pack,unsigned pack_len,
                       long v,int *ids,int max_ids,int n,int *first,
                       const void *state){
  if(v>=1000000){ n=emit_number(pack,pack_len,v/1000000,ids,max_ids,n,first,state);
    if(n<0)return -1;
    n=emit_word(pack,pack_len,"million",ids,max_ids,n,first,state); v%=1000000; }
  if(v>=1000){ n=emit_number(pack,pack_len,v/1000,ids,max_ids,n,first,state);
    if(n<0)return -1;
    n=emit_word(pack,pack_len,"thousand",ids,max_ids,n,first,state); v%=1000; }
  if(v>=100){ n=emit_word(pack,pack_len,ones[v/100],ids,max_ids,n,first,state);
    if(n<0)return -1;
    n=emit_word(pack,pack_len,"hundred",ids,max_ids,n,first,state); v%=100; }
  if(v>=20){ n=emit_word(pack,pack_len,tens[v/10],ids,max_ids,n,first,state);
    if(n<0)return -1;
    v%=10; }
  if(v>0||n==1) n=emit_word(pack,pack_len,ones[v],ids,max_ids,n,first,state);
  return n;
}
static int is_alpha(char c){
  return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||c=='\'';
}
static char lower(char c){ return c>='A'&&c<='Z'?c+32:c; }
/* punctuation -> symbol id (from Kitten symbol table) */
static int punct_id(char c){
  switch(c){
    case '$':return 0; case ';':return 1; case ':':return 2;
    case ',':return 3; case '.':return 4; case '!':return 5;
    case '?':return 6; case '-':return -1;
    default:return -1;
  }
}
int g2p_tokenize(const unsigned char *pack,unsigned pack_len,
                 const char *text,int *ids,int max_ids,
                 const void *state){
  int n=0;
  if(n<max_ids) ids[n++]=0;
  const char *p=text;
  int first=1;
  while(*p){
    while(*p==' '||*p=='\t'||*p=='\n') p++;
    if(!*p) break;
    if(*p>='0'&&*p<='9'){
      long v=0; int digits=0;
      while(*p>='0'&&*p<='9'&&digits<9){ v=v*10+(*p++-'0'); digits++; }
      int is_pct=0;
      if(*p=='%'){ is_pct=1; p++; }
      n=emit_number(pack,pack_len,v,ids,max_ids,n,&first,state);
      if(n<0) return -1;
      if(is_pct){
        n=emit_word(pack,pack_len,"percent",ids,max_ids,n,&first,state);
        if(n<0) return -1;
      }
    } else if(is_alpha(*p)){
      char word[48]; int wl=0;
      while(is_alpha(*p)&&wl<47) word[wl++]=lower(*p++);
      while(wl>0&&word[wl-1]=='\'') wl--;
      if(!first){ if(n>=max_ids) return -1;
        ids[n++]=16; }
      first=0;
      unsigned char ph[32];
      int pn=g2p_lookup(pack,pack_len,word,wl,ph,state);
      if(pn<0){
        /* OOV: spell letters crudely via single-letter lookup */
        for(int i=0;i<wl;i++){
          pn=g2p_lookup(pack,pack_len,word+i,1,ph,state);
          if(pn>0) for(int j=0;j<pn;j++){
            if(n>=max_ids) return -1;
            ids[n++]=ph[j];
          }
        }
      } else {
        for(int j=0;j<pn;j++){
          if(n>=max_ids) return -1;
            ids[n++]=ph[j];
        }
      }
    } else {
      int id=punct_id(*p++);
      if(id>=0){
        if(!first){ if(n>=max_ids) return -1;
        ids[n++]=16; }
        if(n>=max_ids) return -1;
        ids[n++]=id;
      }
      first=0;
    }
  }
  if(n>=max_ids) return -1;
  ids[n++]=0;
  return n;
}
