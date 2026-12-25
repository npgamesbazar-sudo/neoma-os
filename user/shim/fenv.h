#ifndef NOEMA_SHIM_FENV_H
#define NOEMA_SHIM_FENV_H
/* SSE2 default rounding is round-to-nearest-even; the cell never changes
   MXCSR rounding, so these are honest stubs reporting that mode. */
typedef int fenv_t;
typedef int fexcept_t;
#define FE_INVALID 0x01
#define FE_DIVBYZERO 0x04
#define FE_OVERFLOW 0x08
#define FE_UNDERFLOW 0x10
#define FE_INEXACT 0x20
#define FE_ALL_EXCEPT 0x3d
#define FE_TONEAREST 0
#define FE_DOWNWARD 0x400
#define FE_UPWARD 0x800
#define FE_TOWARDZERO 0xc00
#define FE_DFL_ENV ((const fenv_t *)0)
static inline int fegetround(void) { return FE_TONEAREST; }
static inline int fesetround(int mode) { return mode == FE_TONEAREST ? 0 : -1; }
static inline int fegetenv(fenv_t *env) { *env = 0; return 0; }
static inline int fesetenv(const fenv_t *env) { (void)env; return 0; }
static inline int feclearexcept(int excepts) { (void)excepts; return 0; }
static inline int fetestexcept(int excepts) { (void)excepts; return 0; }
#endif
