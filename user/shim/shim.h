/* Internal interface between user/renderer.c and user/shim/shim.c.
 * Not a libc header: page JS never sees any of this. */
#ifndef NOEMA_SHIM_INTERNAL_H
#define NOEMA_SHIM_INTERNAL_H
#include <stddef.h>

/* Demand-region layout (cell build). The kernel spawns the renderer
 * with a 32 MiB demand quota at USER_DEMAND_VA (0x70000000):
 *   +0x00000  shim state (errno, allocator bookkeeping, stdio buffer)
 *   +0x01000  renderer state (user/renderer.c)
 *   +0x10000  malloc arena (free-list) .. +32 MiB
 * Code pages are read-only, so neither shim nor renderer may use
 * writable globals; all mutable state lives in these demand pages.
 * (QuickJS core itself has exactly 4 bytes of .data, js_class_id_alloc,
 * which is never written because we register no custom JS classes.) */
#define NOEMA_DEMAND_QUOTA   (32u * 1024u * 1024u)
#define NOEMA_DEMAND_RESERVE 0x10000u
#define NOEMA_SHIM_STATE_OFF 0x00000u
#define NOEMA_RENDERER_STATE_OFF 0x01000u

/* Install the malloc arena. Cell: renderer passes
 * USER_DEMAND_VA+NOEMA_DEMAND_RESERVE / quota-reserve.
 * Host test: pass NULL,0 to use a static 32 MiB arena. */
void __noema_shim_init(void *arena_base, size_t arena_size);
size_t __noema_heap_in_use(void);
size_t __noema_heap_peak(void);

/* Platform primitives (int 0x80 in the cell; fd 0/1 line protocol in
 * the host smoke build). */
int noema_plat_ticks(void);              /* 100 Hz since boot */
void noema_plat_sleep(int ticks);
void noema_plat_write(const char *buf, size_t len);
void noema_plat_exit(int code) __attribute__((noreturn));
int noema_plat_ipc_send(int dst_pid, const char *buf, int len);
int noema_plat_ipc_recv(char *buf, int max, int timeout_ticks);

#endif
