#ifndef NOEMA_SHIM_STDDEF_H
#define NOEMA_SHIM_STDDEF_H
/* Freestanding shim for the QuickJS renderer cell (i386). The __x86_64__
   branches exist only so the same sources build in the host smoke test. */
#if defined(__x86_64__)
typedef unsigned long size_t;
typedef long ptrdiff_t;
#else
typedef unsigned int size_t;
typedef int ptrdiff_t;
#endif
typedef int wchar_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
#define offsetof(type, member) __builtin_offsetof(type, member)
#endif
