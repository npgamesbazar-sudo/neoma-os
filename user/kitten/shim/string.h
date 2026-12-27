#ifndef FS_STRING_H
#define FS_STRING_H
#include <stdint.h>
static __attribute__((unused)) void *memcpy(void *d,const void *s,size_t n){
  unsigned char *dd=d; const unsigned char *ss=s;
  while(n--) *dd++=*ss++;
  return d;
}
static __attribute__((unused)) void *memset(void *d,int c,size_t n){
  unsigned char *dd=d;
  while(n--) *dd++=(unsigned char)c;
  return d;
}
static __attribute__((unused)) int memcmp(const void *a,const void *b,size_t n){
  const unsigned char *aa=a; const unsigned char *bb=b;
  while(n--){ if(*aa!=*bb) return *aa-*bb; aa++; bb++; }
  return 0;
}
#endif
static __attribute__((unused)) void *memmove(void *d,const void *s,size_t n){
  unsigned char *dd=d; const unsigned char *ss=s;
  if(dd<ss){ while(n--) *dd++=*ss++; }
  else { dd+=n; ss+=n; while(n--) *--dd=*--ss; }
  return d;
}
