#ifndef NOEMA_SHIM_MALLOC_H
#define NOEMA_SHIM_MALLOC_H
#include <stddef.h>
void *malloc(size_t size);
void *calloc(size_t nmemb, size_t size);
void *realloc(void *ptr, size_t size);
void free(void *ptr);
size_t malloc_usable_size(const void *ptr);
#endif
