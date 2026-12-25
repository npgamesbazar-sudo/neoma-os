#ifndef NOEMA_SHIM_ASSERT_H
#define NOEMA_SHIM_ASSERT_H
/* Asserts stay enabled in the renderer: a failed engine invariant must
   abort the cell (kernel reaps it) rather than continue corrupt. The
   handler writes to SYS_WRITE and exits; it never returns. */
void __noema_assert_fail(const char *expr, const char *file, int line);
#ifdef NDEBUG
#define assert(expr) ((void)0)
#else
#define assert(expr) ((expr) ? (void)0 : __noema_assert_fail(#expr, __FILE__, __LINE__))
#endif
#endif
