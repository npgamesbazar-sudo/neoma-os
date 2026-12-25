#ifndef NOEMA_SHIM_TIME_H
#define NOEMA_SHIM_TIME_H
#include <stddef.h>
/* Noema exposes ticks-since-boot (100 Hz), no wall-clock syscall yet.
   time()/gettimeofday()/clock_gettime() therefore report seconds since
   boot as if boot were the Unix epoch; Date.now() is monotonic ms since
   boot. Parent TODO: pass epoch_ms in the preload if/when the kernel
   exposes RTC time to cells. Local timezone is UTC (tm_gmtoff = 0). */
typedef long long time_t;
typedef long long clock_t;
#define CLOCKS_PER_SEC 1000000LL
#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 1
struct timespec { time_t tv_sec; long tv_nsec; };
struct tm {
    int tm_sec, tm_min, tm_hour, tm_mday, tm_mon, tm_year, tm_wday, tm_yday;
    int tm_isdst;
    long tm_gmtoff;
    const char *tm_zone;
};
time_t time(time_t *t);
clock_t clock(void);
int clock_gettime(int clk_id, struct timespec *ts);
struct tm *gmtime(const time_t *timep);
struct tm *gmtime_r(const time_t *timep, struct tm *result);
struct tm *localtime(const time_t *timep);
struct tm *localtime_r(const time_t *timep, struct tm *result);
time_t mktime(struct tm *tm);
double difftime(time_t end, time_t begin);
size_t strftime(char *s, size_t max, const char *fmt, const struct tm *tm);
char *asctime(const struct tm *tm);
char *ctime(const time_t *timep);
#endif
