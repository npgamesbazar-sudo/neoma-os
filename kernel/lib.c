/* Freestanding libc subset + kprintf. No floating point, no 64-bit division
 * (those would pull in libgcc helpers we deliberately do not link). */
#include "kernel.h"


size_t strlen(const char*s){ size_t n=0; while(s[n]) n++; return n; }
char *strcpy(char*d,const char*s){ char*r=d; while((*d++=*s++)){} return r; }
char *strncpy(char*d,const char*s,size_t n){
    size_t i=0; for(;i<n && s[i];i++) d[i]=s[i];
    for(;i<n;i++) d[i]=0;
    return d;
}
int strcmp(const char*a,const char*b){
    while(*a && *a==*b){ a++; b++; } return (u8)*a-(u8)*b;
}
int tolower(int c){ return (c>='A'&&c<='Z') ? c+32 : c; }
int isspace(int c){ return c==' '||c=='\t'||c=='\n'||c=='\r'; }
int isalpha(int c){ c=tolower(c); return c>='a'&&c<='z'; }
int isdigit(int c){ return c>='0'&&c<='9'; }
int strncmp(const char*a,const char*b,size_t n){
    for(size_t i=0;i<n;i++){ if(a[i]!=b[i]||!a[i]) return (u8)a[i]-(u8)b[i]; } return 0;
}
int strcasecmp(const char*a,const char*b){
    while(*a && tolower((u8)*a)==tolower((u8)*b)){ a++; b++; }
    return tolower((u8)*a)-tolower((u8)*b);
}
int strncasecmp(const char*a,const char*b,size_t n){
    for(size_t i=0;i<n;i++){
        int d=tolower((u8)a[i])-tolower((u8)b[i]);
        if(d||!a[i]) return d;
    }
    return 0;
}
char *strcat(char*d,const char*s){ strcpy(d+strlen(d),s); return d; }
char *strchr(const char*s,int c){ for(;*s;s++) if(*s==c) return (char*)s; return NULL; }
char *strrchr(const char*s,int c){ const char*last=NULL; for(;*s;s++) if(*s==c) last=s; return (char*)last; }
const char *strstr(const char*hay,const char*needle){
    if(!*needle) return hay;
    for(const char*h=hay;*h;h++){
        const char*a=h,*b=needle;
        while(*a&&*b&&*a==*b){ a++; b++; }
        if(!*b) return h;
    }
    return NULL;
}
const char *strcasestr(const char*hay,const char*needle){
    size_t nl=strlen(needle); if(!nl) return hay;
    for(const char*p=hay;*p;p++){
        size_t i=0; while(i<nl && p[i] && tolower((u8)p[i])==tolower((u8)needle[i])) i++;
        if(i==nl) return p;
    }
    return NULL;
}
void *memset(void*d,int v,size_t n){ u8*p=d; while(n--) *p++=(u8)v; return d; }
void *memcpy(void*d,const void*s,size_t n){
    u8*dp=d; const u8*sp=s; while(n--) *dp++=*sp++; return d;
}
void *memmove(void*d,const void*s,size_t n){
    u8*dp=d; const u8*sp=s;
    if(dp<sp){ while(n--) *dp++=*sp++; }
    else { dp+=n; sp+=n; while(n--) *--dp=*--sp; }
    return d;
}
int memcmp(const void*a,const void*b,size_t n){
    const u8*x=a,*y=b; while(n--){ if(*x!=*y) return *x-*y; x++; y++; } return 0;
}
int atoi(const char*s){
    int sign=1,v=0; while(isspace((u8)*s)) s++;
    if(*s=='-'){ sign=-1; s++; } else if(*s=='+') s++;
    while(isdigit((u8)*s)) v=v*10+(*s++-'0');
    return sign*v;
}
u32 fnv1a(const void*data,size_t len){
    const u8*p=data; u32 h=2166136261u;
    for(size_t i=0;i<len;i++){ h^=p[i]; h*=16777619u; }
    return h;
}
static u32 rng_state=0x9E3779B9u;
u32 rand32(void){ /* xorshift32 */
    u32 x=rng_state ^ (ticks+1)*2654435761u;
    x^=x<<13; x^=x>>17; x^=x<<5; rng_state=x; return x;
}

/* ---- formatted output: %d %u %x %X %s %c %% with 0-pad and width ---- */
struct outbuf { char*buf; size_t size; size_t pos; };
static void ob_putc(struct outbuf*o,char c){
    if(o->pos+1<o->size) o->buf[o->pos]=c;
    o->pos++;
}
static void ob_puts(struct outbuf*o,const char*s){ while(*s) ob_putc(o,*s++); }
static void ob_num(struct outbuf*o,u32 v,int base,int upper,int width,int zero,int neg,int left){
    char tmp[12]; int n=0;
    if(v==0) tmp[n++]='0';
    while(v){ u32 d=v%(u32)base; tmp[n++]=(char)(d<10?'0'+d:(upper?'A':'a')+d-10); v/=(u32)base; }
    int len=n+(neg?1:0);
    if(!zero&&!left) for(int i=len;i<width;i++) ob_putc(o,' ');
    if(neg) ob_putc(o,'-');
    if(zero&&!left) for(int i=len;i<width;i++) ob_putc(o,'0');
    while(n--) ob_putc(o,tmp[n]);
    if(left) for(int i=len;i<width;i++) ob_putc(o,' ');
}
int vsnprintf(char*buf,size_t size,const char*fmt,va_list ap){
    struct outbuf o={buf,size,0};
    for(const char*f=fmt;*f;f++){
        if(*f!='%'){ ob_putc(&o,*f); continue; }
        f++;
        int zero=0,width=0,left=0;
        for(;;){
            if(*f=='0'){ zero=1; f++; }
            else if(*f=='-'){ left=1; f++; }
            else break;
        }
        while(isdigit((u8)*f)) width=width*10+(*f++-'0');
        int prec=-1;
        if(*f=='.'){ f++; prec=0;
            while(isdigit((u8)*f)) prec=prec*10+(*f++-'0'); }
        switch(*f){
            case 'd': case 'i': { i32 v=va_arg(ap,i32);
                ob_num(&o, v<0?(u32)(-v):(u32)v,10,0,width,zero,v<0,left); break; }
            case 'u': ob_num(&o,va_arg(ap,u32),10,0,width,zero,0,left); break;
            case 'x': ob_num(&o,va_arg(ap,u32),16,0,width,zero,0,left); break;
            case 'X': ob_num(&o,va_arg(ap,u32),16,1,width,zero,0,left); break;
            case 'p': ob_puts(&o,"0x"); ob_num(&o,(u32)va_arg(ap,void*),16,0,8,1,0,0); break;
            case 's': { const char*s=va_arg(ap,const char*);
                if(!s) s="(null)";
                int len=(int)strlen(s);
                if(prec>=0&&len>prec) len=prec;
                if(!left) for(int i=len;i<width;i++) ob_putc(&o,' ');
                for(int i=0;i<len;i++) ob_putc(&o,s[i]);
                if(left) for(int i=len;i<width;i++) ob_putc(&o,' ');
                break; }
            case 'c': ob_putc(&o,(char)va_arg(ap,int)); break;
            case '%': ob_putc(&o,'%'); break;
            case 0: f--; break;
            default: ob_putc(&o,'%'); ob_putc(&o,*f); break;
        }
    }
    if(size) buf[o.pos<size?o.pos:size-1]=0;
    return (int)o.pos;
}
int snprintf(char*buf,size_t size,const char*fmt,...){
    va_list ap; va_start(ap,fmt);
    int r=vsnprintf(buf,size,fmt,ap); va_end(ap); return r;
}
int kprintf(const char*fmt,...){
    char buf[2048]; va_list ap; va_start(ap,fmt);
    int r=vsnprintf(buf,sizeof buf,fmt,ap); va_end(ap);
    console_puts(buf);
    return r;
}
