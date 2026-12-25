#ifndef NOEMA_SHIM_PTHREAD_H
#define NOEMA_SHIM_PTHREAD_H
/* No threads in the renderer cell. Header present only so includes
   resolve; any actual use is a link error by design. */
typedef unsigned int pthread_t;
typedef struct { int __dummy; } pthread_mutex_t;
typedef struct { int __dummy; } pthread_cond_t;
#define PTHREAD_MUTEX_INITIALIZER { 0 }
#endif
