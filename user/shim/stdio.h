#ifndef NOEMA_SHIM_STDIO_H
#define NOEMA_SHIM_STDIO_H
#include <stddef.h>
#include <stdarg.h>
/* No files in the renderer cell. FILE is an opaque sentinel: stdout and
   stderr both route to SYS_WRITE (host test: fd 1). QuickJS only uses
   stdio for diagnostics/dumps, never for page-visible behaviour. */
typedef struct __noema_file FILE;
#define stdin ((FILE *)0x1)
#define stdout ((FILE *)0x2)
#define stderr ((FILE *)0x3)
#define EOF (-1)
#define BUFSIZ 1024
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
int printf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
int fprintf(FILE *stream, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
int vprintf(const char *fmt, va_list ap);
int vfprintf(FILE *stream, const char *fmt, va_list ap);
int snprintf(char *str, size_t size, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
int vsnprintf(char *str, size_t size, const char *fmt, va_list ap);
int sprintf(char *str, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
int vsprintf(char *str, const char *fmt, va_list ap);
size_t fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream);
size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream);
int fputc(int c, FILE *stream);
int putc(int c, FILE *stream);
int putchar(int c);
int fputs(const char *s, FILE *stream);
int puts(const char *s);
int fflush(FILE *stream);
int fclose(FILE *stream);
FILE *fopen(const char *path, const char *mode);
int fseek(FILE *stream, long offset, int whence);
long ftell(FILE *stream);
void perror(const char *s);
#endif
