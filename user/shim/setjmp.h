#ifndef NOEMA_SHIM_SETJMP_H
#define NOEMA_SHIM_SETJMP_H
/* Minimal i386 setjmp/longjmp (callee-saved regs + esp + eip). QuickJS
   core only includes this header (dtoa.c) and does not call it; provided
   so the include resolves and for completeness. Host x86-64 variant in
   shim.c keeps the host smoke build working. */
#if defined(__x86_64__)
typedef long jmp_buf[8];
#else
typedef long jmp_buf[6];
#endif
int setjmp(jmp_buf env);
void longjmp(jmp_buf env, int val) __attribute__((noreturn));
#endif
