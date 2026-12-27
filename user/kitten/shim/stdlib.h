#ifndef FS_STDLIB_H
#define FS_STDLIB_H
#include <stdint.h>
/* arena-backed in cell; declared here for compile check */
void *kitten_arena_alloc(size_t n);
static __attribute__((unused)) void *malloc(size_t n){ return kitten_arena_alloc(n); }
static __attribute__((unused)) void *calloc(size_t a,size_t b){
  void *p=kitten_arena_alloc(a*b);
  if(p){ unsigned char *c=p; for(size_t i=0;i<a*b;i++) c[i]=0; }
  return p;
}
static __attribute__((unused)) void free(void *p){ (void)p; }
#endif
