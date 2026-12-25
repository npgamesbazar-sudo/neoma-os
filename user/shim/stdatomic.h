#ifndef NOEMA_SHIM_STDATOMIC_H
#define NOEMA_SHIM_STDATOMIC_H
/* Atomics are disabled in this QuickJS build (CONFIG_ATOMICS off, no
   SharedArrayBuffer/Atomics for page JS). This header exists only so an
   include resolves; it provides plain types + compiler builtins. */
#define _Atomic(T) T
typedef int atomic_int;
typedef unsigned int atomic_uint;
typedef _Bool atomic_bool;
#define atomic_load(p) __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define atomic_store(p, v) __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define atomic_fetch_add(p, v) __atomic_fetch_add((p), (v), __ATOMIC_SEQ_CST)
#define atomic_fetch_sub(p, v) __atomic_fetch_sub((p), (v), __ATOMIC_SEQ_CST)
#define ATOMIC_VAR_INIT(v) (v)
#endif
