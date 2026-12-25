/* Host accuracy test for user/shim/libm.c against host libm.
 * Build/run via: tools/build_renderer.sh --test-libm
 * (libm.c is compiled with the shim headers, its symbols renamed nx_*,
 * then linked here against the host -lm as reference.)
 * Error metric: scaled = |got-ref| / (1+|ref|), which behaves as
 * absolute error near zero and relative error for large results.
 * Exit status is non-zero if any scaled error exceeds 1e-12. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* errno cell for the shim libm (normally provided by shim.c) */
static int test_errno;
int *__noema_errno_location(void) { return &test_errno; }

double nx_sin(double), nx_cos(double), nx_tan(double);
double nx_asin(double), nx_acos(double), nx_atan(double), nx_atan2(double, double);
double nx_sinh(double), nx_cosh(double), nx_tanh(double);
double nx_asinh(double), nx_acosh(double), nx_atanh(double);
double nx_exp(double), nx_exp2(double), nx_expm1(double);
double nx_log(double), nx_log2(double), nx_log10(double), nx_log1p(double);
double nx_pow(double, double), nx_sqrt(double), nx_cbrt(double);
double nx_hypot(double, double), nx_fmod(double, double);
double nx_floor(double), nx_ceil(double), nx_trunc(double), nx_round(double);
double nx_nearbyint(double), nx_fabs(double), nx_fmax(double, double);
double nx_fmin(double, double), nx_remainder(double, double);
double nx_modf(double, double *);
long nx_lrint(double);

static double worst_scaled;
static double cur_scaled;
static const char *worst_name;
static double worst_x, worst_y, worst_got, worst_ref;
static int failures;

static void check(const char *name, double x, double y, double got, double ref)
{
    if (isnan(ref) && isnan(got))
        return;
    if (isinf(ref) && isinf(got) && ((ref > 0) == (got > 0)))
        return;
    double scaled = fabs(got - ref) / (1.0 + fabs(ref));
    if (scaled > cur_scaled)
        cur_scaled = scaled;
    if (!(scaled <= worst_scaled)) {
        worst_scaled = scaled;
        worst_name = name;
        worst_x = x; worst_y = y; worst_got = got; worst_ref = ref;
    }
    if (scaled > 1e-12) {
        if (failures < 20)
            printf("FAIL %s(% .17g, % .17g) got %.17g ref %.17g scaled %.3g\n",
                   name, x, y, got, ref, scaled);
        failures++;
    }
}

#define GRID1(name, lo, hi, n) do { \
    cur_scaled = 0; \
    for (int i = 0; i <= (n); i++) { \
        double x = (lo) + ((hi) - (lo)) * i / (n); \
        check(#name, x, 0, nx_##name(x), name(x)); \
    } \
    printf("%-10s [%g, %g] max scaled err %.3g\n", #name, \
           (double)(lo), (double)(hi), cur_scaled); \
} while (0)

int main(void)
{
    GRID1(sin, -100.0, 100.0, 200000);
    GRID1(cos, -100.0, 100.0, 200000);
    GRID1(tan, -100.0, 100.0, 200000);
    GRID1(sin, -1e6, 1e6, 200000);
    GRID1(cos, -1e6, 1e6, 200000);
    GRID1(asin, -1.0, 1.0, 100000);
    GRID1(acos, -1.0, 1.0, 100000);
    GRID1(atan, -1000.0, 1000.0, 100000);
    GRID1(sinh, -700.0, 700.0, 100000);
    GRID1(cosh, -700.0, 700.0, 100000);
    GRID1(tanh, -50.0, 50.0, 100000);
    GRID1(asinh, -1e6, 1e6, 100000);
    GRID1(acosh, 1.0, 1e6, 100000);
    GRID1(atanh, -0.999999, 0.999999, 100000);
    GRID1(exp, -700.0, 700.0, 200000);
    GRID1(exp2, -1000.0, 1000.0, 100000);
    GRID1(expm1, -50.0, 50.0, 100000);
    GRID1(expm1, -1e-8, 1e-8, 1000);
    GRID1(log1p, -0.999999, 100.0, 100000);
    GRID1(cbrt, -1e6, 1e6, 100000);
    GRID1(floor, -1e6, 1e6, 100000);
    GRID1(ceil, -1e6, 1e6, 100000);
    GRID1(trunc, -1e6, 1e6, 100000);
    GRID1(round, -1e6, 1e6, 100000);
    GRID1(nearbyint, -1e6, 1e6, 100000);
    /* log family over exponent range */
    for (int i = 0; i <= 200000; i++) {
        double x = exp(-690.0 + 1380.0 * i / 200000);
        check("log", x, 0, nx_log(x), log(x));
        check("log2", x, 0, nx_log2(x), log2(x));
        check("log10", x, 0, nx_log10(x), log10(x));
        check("sqrt", x, 0, nx_sqrt(x), sqrt(x));
    }
    printf("log/log2/log10/sqrt over [e^-690, e^690] done\n");
    /* two-argument grids */
    for (int i = 0; i <= 400; i++) {
        for (int j = 0; j <= 400; j++) {
            double x = -10.0 + 20.0 * i / 400;
            double y = -10.0 + 20.0 * j / 400;
            check("atan2", y, x, nx_atan2(y, x), atan2(y, x));
            check("hypot", x, y, nx_hypot(x, y), hypot(x, y));
            if (y != 0) {
                check("fmod", x * 37.0, y, nx_fmod(x * 37.0, y), fmod(x * 37.0, y));
                check("remainder", x * 37.0, y, nx_remainder(x * 37.0, y), remainder(x * 37.0, y));
            }
            check("fmax", x, y, nx_fmax(x, y), fmax(x, y));
            check("fmin", x, y, nx_fmin(x, y), fmin(x, y));
        }
    }
    printf("atan2/hypot/fmod/remainder/fmax/fmin grids done\n");
    for (int i = 0; i <= 200; i++) {
        for (int j = 0; j <= 200; j++) {
            double x = exp(-4.6 + 9.2 * i / 200);   /* 0.01 .. 100 */
            double y = -10.0 + 20.0 * j / 200;
            check("pow", x, y, nx_pow(x, y), pow(x, y));
        }
    }
    for (int i = -50; i <= 50; i++) {
        check("pow-int", -2.5, i, nx_pow(-2.5, i), pow(-2.5, i));
        check("pow-int", 0.99, i * 37, nx_pow(0.99, i * 37), pow(0.99, i * 37));
    }
    printf("pow grids done\n");
    /* modf / lrint spot checks */
    for (int i = -10000; i <= 10000; i++) {
        double x = i * 0.37, ip1, ip2;
        double f1 = nx_modf(x, &ip1), f2 = modf(x, &ip2);
        check("modf-frac", x, 0, f1, f2);
        check("modf-int", x, 0, ip1, ip2);
        if (nx_lrint(x) != lrint(x)) {
            printf("FAIL lrint(%g) got %ld ref %ld\n", x, nx_lrint(x), lrint(x));
            failures++;
        }
    }
    printf("worst scaled error: %.3g at %s(% .17g, % .17g) got %.17g ref %.17g\n",
           worst_scaled, worst_name, worst_x, worst_y, worst_got, worst_ref);
    printf("%s (%d failures)\n", failures ? "LIBM TEST FAILED" : "LIBM TEST PASS",
           failures);
    return failures ? 1 : 0;
}
