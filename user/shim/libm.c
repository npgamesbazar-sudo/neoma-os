/* libm subset for the Noema renderer cell (SSE2 doubles, i386).
 *
 * Written for this port (no third-party code): Cody-Waite range
 * reduction with split constants, Taylor/atanh series cores, exact
 * bit-level rounding helpers. Target ~1e-12 relative or better on
 * ordinary ranges; measured against host libm by libm_host_test.c
 * (tools/build_renderer.sh --test-libm). Known limits: sin/cos/tan
 * argument reduction degrades for |x| > ~1e10 (no Payne-Hanek), and
 * pow() via exp2(y*log2(x)) loses relative accuracy roughly in
 * proportion to |y*log2(x)| for non-integer exponents (integer
 * exponents use binary exponentiation instead).
 */
#include <stdint.h>
#include <math.h>
#include <errno.h>

union dbl { double d; uint64_t u; };
static double from_bits(uint64_t u) { union dbl v; v.u = u; return v.d; }
static uint64_t to_bits(double d) { union dbl v; v.d = d; return v.u; }
#define SIGN_BIT 0x8000000000000000ULL
#define EXP_MASK 0x7ff0000000000000ULL
#define FRAC_MASK 0x000fffffffffffffULL

static int is_nan_d(double x) { return x != x; }
static int is_inf_d(double x) { return (to_bits(x) & ~SIGN_BIT) == EXP_MASK; }

/* ---------------- basic ---------------- */
double fabs(double x) { return from_bits(to_bits(x) & ~SIGN_BIT); }
double copysign(double x, double y)
{
    return from_bits((to_bits(x) & ~SIGN_BIT) | (to_bits(y) & SIGN_BIT));
}
double fmax(double x, double y)
{
    if (is_nan_d(x)) return y;
    if (is_nan_d(y)) return x;
    if (x == y) return (to_bits(x) & SIGN_BIT) ? y : x; /* +0 > -0 */
    return x > y ? x : y;
}
double fmin(double x, double y)
{
    if (is_nan_d(x)) return y;
    if (is_nan_d(y)) return x;
    if (x == y) return (to_bits(x) & SIGN_BIT) ? x : y;
    return x < y ? x : y;
}
double fdim(double x, double y)
{
    if (is_nan_d(x) || is_nan_d(y)) return NAN;
    return x > y ? x - y : 0.0;
}
double sqrt(double x)
{
    /* sqrtsd via builtin; -fno-math-errno keeps it a single instruction.
       Negative input yields NaN from the instruction, as required. */
    return __builtin_sqrt(x);
}
double trunc(double x)
{
    uint64_t u = to_bits(x);
    int exp = (int)((u >> 52) & 0x7ff) - 1023;
    if (exp < 0)
        return copysign(0.0, x);
    if (exp >= 52)
        return x; /* already integral (or inf/nan) */
    uint64_t mask = FRAC_MASK >> exp;
    return from_bits(u & ~mask);
}
double floor(double x)
{
    double t = trunc(x);
    if (t != x && x < 0)
        t -= 1.0;
    return t;
}
double ceil(double x)
{
    double t = trunc(x);
    if (t != x && x > 0)
        t += 1.0;
    return t;
}
double round(double x)
{
    if (!isfinite(x) || x == 0)
        return x;
    double t = trunc(x);
    double frac = x - t; /* exact for |x| < 2^52 */
    if (frac >= 0.5) t += 1.0;
    else if (frac <= -0.5) t -= 1.0;
    return t;
}
double nearbyint(double x)
{
    if (!isfinite(x) || x == 0)
        return x;
    double t = trunc(x);
    double frac = fabs(x - t);
    if (frac > 0.5 || (frac == 0.5 && fmod(fabs(t), 2.0) == 1.0))
        t += copysign(1.0, x);
    return t;
}
double rint(double x) { return nearbyint(x); }
long lrint(double x) { return (long)nearbyint(x); }
long long llrint(double x) { return (long long)nearbyint(x); }
long lround(double x) { return (long)round(x); }
long long llround(double x) { return (long long)round(x); }

double frexp(double x, int *exp)
{
    uint64_t u = to_bits(x);
    int e = (int)((u >> 52) & 0x7ff);
    if (e == 0) {
        if ((u & FRAC_MASK) == 0) { *exp = 0; return x; }
        /* subnormal: scale up */
        double y = frexp(x * 18446744073709551616.0 /*2^64*/, exp);
        *exp -= 64;
        return y;
    }
    if (e == 0x7ff) { *exp = 0; return x; }
    *exp = e - 1022;
    return from_bits((u & ~EXP_MASK) | (1022ULL << 52));
}
double ldexp(double x, int exp)
{
    if (x == 0 || !isfinite(x) || exp == 0)
        return x;
    /* scale in steps so intermediate exponents stay in range */
    while (exp > 0) {
        int step = exp > 512 ? 512 : exp;
        x *= from_bits((uint64_t)(1023 + step) << 52);
        exp -= step;
        if (is_inf_d(x))
            break;
    }
    while (exp < 0) {
        int step = exp < -512 ? -512 : exp;
        x *= from_bits((uint64_t)(1023 + step) << 52);
        exp -= step;
        if (x == 0)
            break;
    }
    return x;
}
double scalbn(double x, int n) { return ldexp(x, n); }
double modf(double x, double *iptr)
{
    double t = trunc(x);
    *iptr = t;
    if (!isfinite(x))
        return copysign(0.0, x);
    return x - t;
}
double nextafter(double x, double y)
{
    if (is_nan_d(x) || is_nan_d(y))
        return NAN;
    if (x == y)
        return y;
    uint64_t u = to_bits(x);
    if (x == 0) {
        u = (to_bits(y) & SIGN_BIT) | 1u;
        return from_bits(u);
    }
    if ((y > x) == (x > 0))
        u++;
    else
        u--;
    return from_bits(u);
}
double fmod(double x, double y)
{
    if (is_nan_d(x) || is_nan_d(y) || is_inf_d(x) || y == 0)
        return NAN;
    if (is_inf_d(y))
        return x;
    double r = fabs(x), ay = fabs(y);
    if (r < ay)
        return x;
    /* Subtract ay*2^k (exact by Sterbenz: subtrahend within [r/2, r])
       until r < ay. At most ~2100 iterations for extreme exponents. */
    while (r >= ay) {
        int er, ey;
        frexp(r, &er);
        frexp(ay, &ey);
        int k = er - ey;
        double sub = ldexp(ay, k);
        if (sub > r)
            sub = ldexp(ay, k - 1);
        r -= sub;
    }
    return copysign(r, x);
}
double remainder(double x, double y)
{
    double r = fmod(x, y);
    if (is_nan_d(r) || r == 0)
        return r;
    double ay = fabs(y);
    if (fabs(r) * 2.0 > ay)
        r -= copysign(ay, x);
    else if (fabs(r) * 2.0 == ay) {
        /* tie: choose even quotient */
        double q = trunc(fabs(x) / ay);
        if (fmod(q, 2.0) == 1.0)
            r -= copysign(ay, x);
    }
    return r;
}
double hypot(double x, double y)
{
    if (is_inf_d(x) || is_inf_d(y))
        return INFINITY;
    double ax = fabs(x), ay = fabs(y);
    double hi = ax > ay ? ax : ay;
    double lo = ax > ay ? ay : ax;
    if (hi == 0)
        return 0.0;
    double t = lo / hi;
    return hi * sqrt(1.0 + t * t);
}

/* ---------------- exp / log ---------------- */
#define LN2_HI 0.6931467056274414      /* ln2, low 32 mantissa bits zero */
#define LN2_LO 4.7493250390316726e-07
#define LN2    0.6931471805599453
#define INV_LN2 1.4426950408889634
#define LN10   2.302585092994046
#define LOG10E 0.4342944819032518

/* exp(r) for |r| <= 0.35, Taylor to r^14 (term ~4e-18 relative) */
static double exp_small(double r)
{
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0/6 + r * (1.0/24 +
        r * (1.0/120 + r * (1.0/720 + r * (1.0/5040 + r * (1.0/40320 +
        r * (1.0/362880 + r * (1.0/3628800 + r * (1.0/39916800 +
        r * (1.0/479001600 + r * (1.0/6227020800.0 +
        r * (1.0/87178291200.0))))))))))))));
    return p;
}
double exp(double x)
{
    if (is_nan_d(x)) return x;
    if (x > 709.782712893384) { errno = ERANGE; return INFINITY; }
    if (x < -745.1332191019411) { errno = ERANGE; return 0.0; }
    double kd = round(x * INV_LN2);
    int k = (int)kd;
    double r = (x - kd * LN2_HI) - kd * LN2_LO;
    return ldexp(exp_small(r), k);
}
double exp2(double x)
{
    if (is_nan_d(x)) return x;
    if (x > 1024.0) { errno = ERANGE; return INFINITY; }
    if (x < -1075.0) { errno = ERANGE; return 0.0; }
    double kd = round(x);
    int k = (int)kd;
    double r = (x - kd) * LN2; /* |r| <= 0.347 */
    return ldexp(exp_small(r), k);
}
double expm1(double x)
{
    if (is_nan_d(x)) return x;
    if (x > 709.782712893384) { errno = ERANGE; return INFINITY; }
    if (x < -745.1332191019411) return -1.0;
    if (fabs(x) < 0.5) {
        /* x + x^2/2 + ... to x^18 */
        double p = 1.0 + x * (0.5 + x * (1.0/6 + x * (1.0/24 +
            x * (1.0/120 + x * (1.0/720 + x * (1.0/5040 + x * (1.0/40320 +
            x * (1.0/362880 + x * (1.0/3628800 + x * (1.0/39916800 +
            x * (1.0/479001600 + x * (1.0/6227020800.0 +
            x * (1.0/87178291200.0 + x * (1.0/1307674368000.0 +
            x * (1.0/20922789888000.0 + x * (1.0/355687428096000.0 +
            x * (1.0/6402373705728000.0)))))))))))))))));
        return x * p;
    }
    return exp(x) - 1.0;
}
/* log(m) for m in [sqrt(1/2), sqrt(2)] via atanh series, |s| <= 0.172 */
static double log_mantissa(double m)
{
    double s = (m - 1.0) / (m + 1.0);
    double s2 = s * s;
    double p = 1.0 + s2 * (1.0/3 + s2 * (1.0/5 + s2 * (1.0/7 +
        s2 * (1.0/9 + s2 * (1.0/11 + s2 * (1.0/13 + s2 * (1.0/15 +
        s2 * (1.0/17 + s2 * (1.0/19 + s2 * (1.0/21))))))))));
    return 2.0 * s * p;
}
/* split x = m * 2^e with m in [sqrt(1/2), sqrt(2)] */
static double log_split(double x, int *e_out)
{
    int e;
    double m = frexp(x, &e); /* m in [0.5, 1) */
    m *= 2.0;
    e -= 1;                  /* m in [1, 2) */
    if (m > 1.4142135623730951) {
        m *= 0.5;
        e += 1;
    }
    *e_out = e;
    return m;
}
double log(double x)
{
    if (is_nan_d(x) || x < 0) { errno = EDOM; return NAN; }
    if (x == 0) { errno = ERANGE; return -INFINITY; }
    if (is_inf_d(x)) return INFINITY;
    int e;
    double m = log_split(x, &e);
    return e * LN2_HI + (log_mantissa(m) + e * LN2_LO);
}
double log2(double x)
{
    if (is_nan_d(x) || x < 0) { errno = EDOM; return NAN; }
    if (x == 0) { errno = ERANGE; return -INFINITY; }
    if (is_inf_d(x)) return INFINITY;
    int e;
    double m = log_split(x, &e);
    return e + log_mantissa(m) * INV_LN2;
}
double log10(double x)
{
    if (is_nan_d(x) || x < 0) { errno = EDOM; return NAN; }
    if (x == 0) { errno = ERANGE; return -INFINITY; }
    if (is_inf_d(x)) return INFINITY;
    int e;
    double m = log_split(x, &e);
    return (e * LN2_HI + (log_mantissa(m) + e * LN2_LO)) * LOG10E;
}
double log1p(double x)
{
    if (is_nan_d(x) || x < -1.0) { errno = EDOM; return NAN; }
    if (x == -1.0) { errno = ERANGE; return -INFINITY; }
    if (is_inf_d(x)) return INFINITY;
    if (fabs(x) < 0.5) {
        double s = x / (2.0 + x); /* log1p(x) = 2*atanh(s), |s| <= 0.2 */
        double s2 = s * s;
        double p = 1.0 + s2 * (1.0/3 + s2 * (1.0/5 + s2 * (1.0/7 + s2 * (1.0/9 + s2 * (1.0/11 + s2 * (1.0/13 + s2 * (1.0/15 + s2 * (1.0/17 + s2 * (1.0/19 + s2 * (1.0/21 + s2 * (1.0/23 + s2 * (1.0/25 + s2 * (1.0/27 + s2 * (1.0/29 + s2 * (1.0/31)))))))))))))));
        return 2.0 * s * p;
    }
    return log(1.0 + x);
}
double pow(double x, double y)
{
    if (y == 0) return 1.0;
    if (x == 1.0) return 1.0;
    if (is_nan_d(x) || is_nan_d(y)) return NAN;
    int y_int = (y == trunc(y)) && fabs(y) <= 4096.0;
    int y_odd = y_int && fmod(fabs(y), 2.0) == 1.0;
    if (is_inf_d(y)) {
        double ax = fabs(x);
        if (ax == 1.0) return NAN;
        return (ax > 1.0) == (y > 0) ? INFINITY : 0.0;
    }
    if (is_inf_d(x)) {
        if (x > 0) return y > 0 ? INFINITY : 0.0;
        double r = y > 0 ? INFINITY : 0.0;
        return y_odd ? -r : r;
    }
    if (x == 0) {
        double r = y > 0 ? 0.0 : INFINITY;
        if (y < 0) errno = ERANGE;
        return (y_odd && (to_bits(x) & SIGN_BIT)) ? -r : r;
    }
    if (x < 0 && !y_int) { errno = EDOM; return NAN; }
    if (y_int) {
        /* binary exponentiation: exact-ish, handles negative base */
        long n = (long)y;
        unsigned un = n < 0 ? (unsigned)-n : (unsigned)n;
        double result = 1.0, base = x;
        while (un) {
            if (un & 1u) result *= base;
            un >>= 1;
            if (un) base *= base;
        }
        return n < 0 ? 1.0 / result : result;
    }
    return exp2(y * log2(x));
}
double cbrt(double x)
{
    if (x == 0 || !isfinite(x)) return x;
    double ax = fabs(x);
    double y = exp(log(ax) * (1.0 / 3.0));
    /* two Newton steps: y = (2y + ax/y^2)/3 */
    y = (2.0 * y + ax / (y * y)) * (1.0 / 3.0);
    y = (2.0 * y + ax / (y * y)) * (1.0 / 3.0);
    return copysign(y, x);
}

/* ---------------- trig ---------------- */
/* pi/2 split into 21-bit-mantissa chunks + tail (residual < 1e-31):
   k*p1 and k*p2 are exact for |k| < 2^32, so reduction stays accurate
   for |x| up to ~1e10. */
#define PIO2_1 1.570796012878418
#define PIO2_2 3.139164164167596e-07
#define PIO2_3 6.223372171896613e-14
#define INV_PIO2 0.6366197723675814
#define PI_D 3.141592653589793
#define PIO2_D 1.5707963267948966

/* reduce x to r in [-pi/4, pi/4], return quadrant k mod 4 (0..3) */
static int trig_reduce(double x, double *r_out)
{
    double kd = round(x * INV_PIO2);
    double r = ((x - kd * PIO2_1) - kd * PIO2_2) - kd * PIO2_3;
    *r_out = r;
    long long k = (long long)kd;
    int q = (int)(k & 3LL);
    if (q < 0) q += 4;
    return q;
}
static double sin_small(double r) /* |r| <= pi/4, Taylor to r^19 */
{
    double r2 = r * r;
    double p = 1.0 + r2 * (-1.0/6 + r2 * (1.0/120 + r2 * (-1.0/5040 +
        r2 * (1.0/362880 + r2 * (-1.0/39916800 + r2 * (1.0/6227020800.0 +
        r2 * (-1.0/1307674368000.0 + r2 * (1.0/355687428096000.0 +
        r2 * (-1.0/121645100408832000.0)))))))));
    return r * p;
}
static double cos_small(double r) /* |r| <= pi/4, Taylor to r^18 */
{
    double r2 = r * r;
    return 1.0 + r2 * (-0.5 + r2 * (1.0/24 + r2 * (-1.0/720 +
        r2 * (1.0/40320 + r2 * (-1.0/3628800 + r2 * (1.0/479001600 +
        r2 * (-1.0/87178291200.0 + r2 * (1.0/20922789888000.0 +
        r2 * (-1.0/6402373705728000.0)))))))));
}
void sincos(double x, double *sinp, double *cosp)
{
    if (!isfinite(x)) {
        *sinp = NAN; *cosp = NAN;
        return;
    }
    double r;
    int q = trig_reduce(x, &r);
    double s = sin_small(r), c = cos_small(r);
    switch (q) {
    case 0: *sinp = s;  *cosp = c;  break;
    case 1: *sinp = c;  *cosp = -s; break;
    case 2: *sinp = -s; *cosp = -c; break;
    default: *sinp = -c; *cosp = s; break;
    }
}
double sin(double x)
{
    if (!isfinite(x)) { errno = EDOM; return NAN; }
    double r;
    int q = trig_reduce(x, &r);
    switch (q) {
    case 0: return sin_small(r);
    case 1: return cos_small(r);
    case 2: return -sin_small(r);
    default: return -cos_small(r);
    }
}
double cos(double x)
{
    if (!isfinite(x)) { errno = EDOM; return NAN; }
    double r;
    int q = trig_reduce(x, &r);
    switch (q) {
    case 0: return cos_small(r);
    case 1: return -sin_small(r);
    case 2: return -cos_small(r);
    default: return sin_small(r);
    }
}
double tan(double x)
{
    if (!isfinite(x)) { errno = EDOM; return NAN; }
    double s, c;
    sincos(x, &s, &c);
    return s / c;
}
double atan(double x)
{
    if (is_nan_d(x)) return x;
    if (is_inf_d(x)) return copysign(PIO2_D, x);
    int neg = x < 0;
    double ax = fabs(x);
    double base = 0.0;
    if (ax > 1.0) {
        base = PIO2_D;
        ax = 1.0 / ax;
        /* atan(|x|) = pi/2 - atan(1/|x|) */
        double t = ax;
        /* two half-angle steps: atan(t) = 2*atan(t/(1+sqrt(1+t^2))) */
        t = t / (1.0 + sqrt(1.0 + t * t));
        t = t / (1.0 + sqrt(1.0 + t * t));
        double t2 = t * t;
        double p = 1.0 + t2 * (-1.0/3 + t2 * (1.0/5 + t2 * (-1.0/7 +
            t2 * (1.0/9 + t2 * (-1.0/11 + t2 * (1.0/13 + t2 * (-1.0/15 +
            t2 * (1.0/17 + t2 * (-1.0/19 + t2 * (1.0/21))))))))));
        double v = base - 4.0 * t * p;
        return neg ? -v : v;
    }
    double t = ax;
    t = t / (1.0 + sqrt(1.0 + t * t));
    t = t / (1.0 + sqrt(1.0 + t * t));
    double t2 = t * t;
    double p = 1.0 + t2 * (-1.0/3 + t2 * (1.0/5 + t2 * (-1.0/7 +
        t2 * (1.0/9 + t2 * (-1.0/11 + t2 * (1.0/13 + t2 * (-1.0/15 +
        t2 * (1.0/17 + t2 * (-1.0/19 + t2 * (1.0/21))))))))));
    double v = 4.0 * t * p;
    return neg ? -v : v;
}
double atan2(double y, double x)
{
    if (is_nan_d(x) || is_nan_d(y)) return NAN;
    if (y == 0) {
        if (x >= 0 && !(to_bits(x) & SIGN_BIT))
            return copysign(0.0, y);
        return copysign(PI_D, y);
    }
    if (x == 0)
        return copysign(PIO2_D, y);
    if (is_inf_d(x) && is_inf_d(y)) {
        double v = (x > 0) ? PI_D / 4.0 : 3.0 * PI_D / 4.0;
        return copysign(v, y);
    }
    if (is_inf_d(y))
        return copysign(PIO2_D, y);
    if (is_inf_d(x))
        return x > 0 ? copysign(0.0, y) : copysign(PI_D, y);
    double v = atan(y / x);
    if (x < 0)
        v += (y > 0) ? PI_D : -PI_D;
    return v;
}
double asin(double x)
{
    if (is_nan_d(x) || x > 1.0 || x < -1.0) { errno = EDOM; return NAN; }
    return atan2(x, sqrt((1.0 - x) * (1.0 + x)));
}
double acos(double x)
{
    if (is_nan_d(x) || x > 1.0 || x < -1.0) { errno = EDOM; return NAN; }
    return atan2(sqrt((1.0 - x) * (1.0 + x)), x);
}

/* ---------------- hyperbolic ---------------- */
double sinh(double x)
{
    if (is_nan_d(x) || is_inf_d(x)) return x;
    double ax = fabs(x);
    if (ax > 710.4758600739439) { errno = ERANGE; return copysign(INFINITY, x); }
    double v;
    if (ax < 0.5) {
        double x2 = x * x;
        v = x * (1.0 + x2 * (1.0/6 + x2 * (1.0/120 + x2 * (1.0/5040 +
            x2 * (1.0/362880 + x2 * (1.0/39916800 + x2 * (1.0/6227020800.0 +
            x2 * (1.0/1307674368000.0))))))));
        return v;
    }
    double e = exp(ax);
    v = 0.5 * (e - 1.0 / e);
    return copysign(v, x);
}
double cosh(double x)
{
    if (is_nan_d(x)) return x;
    if (is_inf_d(x)) return INFINITY;
    double ax = fabs(x);
    if (ax > 710.4758600739439) { errno = ERANGE; return INFINITY; }
    if (ax < 0.5) {
        double x2 = x * x;
        return 1.0 + x2 * (0.5 + x2 * (1.0/24 + x2 * (1.0/720 +
            x2 * (1.0/40320 + x2 * (1.0/3628800 + x2 * (1.0/479001600 +
            x2 * (1.0/87178291200.0)))))));
    }
    double e = exp(ax);
    return 0.5 * (e + 1.0 / e);
}
double tanh(double x)
{
    if (is_nan_d(x)) return x;
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    double t = expm1(2.0 * fabs(x));
    double v = t / (t + 2.0);
    return copysign(v, x);
}
double asinh(double x)
{
    if (x == 0 || !isfinite(x)) return x;
    double ax = fabs(x);
    double v;
    if (ax < 0.5)
        v = log1p(ax + ax * ax / (1.0 + sqrt(1.0 + ax * ax)));
    else if (ax > 1e150)
        v = log(ax) + LN2;
    else
        v = log(ax + sqrt(ax * ax + 1.0));
    return copysign(v, x);
}
double acosh(double x)
{
    if (is_nan_d(x) || x < 1.0) { errno = EDOM; return NAN; }
    if (is_inf_d(x)) return INFINITY;
    if (x < 1.5) {
        double t = x - 1.0;
        return log1p(t + sqrt(t * (x + 1.0)));
    }
    if (x > 1e150)
        return log(x) + LN2;
    return log(x + sqrt(x - 1.0) * sqrt(x + 1.0));
}
double atanh(double x)
{
    if (is_nan_d(x) || x > 1.0 || x < -1.0) { errno = EDOM; return NAN; }
    if (x == 1.0) { errno = ERANGE; return INFINITY; }
    if (x == -1.0) { errno = ERANGE; return -INFINITY; }
    double ax = fabs(x);
    double v = 0.5 * log1p(2.0 * ax / (1.0 - ax));
    return copysign(v, x);
}

/* ---------------- float variants ---------------- */
float fabsf(float x) { return (float)fabs(x); }
float floorf(float x) { return (float)floor(x); }
float ceilf(float x) { return (float)ceil(x); }
float sqrtf(float x) { return (float)sqrt(x); }
float expf(float x) { return (float)exp(x); }
float logf(float x) { return (float)log(x); }
float powf(float x, float y) { return (float)pow(x, y); }
float sinf(float x) { return (float)sin(x); }
float cosf(float x) { return (float)cos(x); }
float tanf(float x) { return (float)tan(x); }
