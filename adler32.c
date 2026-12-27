/* adler32.c -- compute the Adler-32 checksum of a data stream
 * Copyright (C) 1995-2011, 2016 Mark Adler
 * For conditions of distribution and use, see copyright notice in zlib.h
 */

/* @(#) $Id$ */

#include "zutil.h"

#define BASE 65521U     /* largest prime smaller than 65536 */
#define NMAX 5552
/* NMAX is the largest n such that 255n(n+1)/2 + (n+1)(BASE-1) <= 2^32-1 */

#define DO1(buf,i)  {adler += (buf)[i]; sum2 += adler;}
#define DO2(buf,i)  DO1(buf,i); DO1(buf,i+1);
#define DO4(buf,i)  DO2(buf,i); DO2(buf,i+2);
#define DO8(buf,i)  DO4(buf,i); DO4(buf,i+4);
#define DO16(buf)   DO8(buf,0); DO8(buf,8);

/* use NO_DIVIDE if your processor does not do division in hardware --
   try it both ways to see which is faster */
#ifdef NO_DIVIDE
/* note that this assumes BASE is 65521, where 65536 % 65521 == 15
   (thank you to John Reiser for pointing this out) */
#  define CHOP(a) \
    do { \
        unsigned long tmp = a >> 16; \
        a &= 0xffffUL; \
        a += (tmp << 4) - tmp; \
    } while (0)
#  define MOD28(a) \
    do { \
        CHOP(a); \
        if (a >= BASE) a -= BASE; \
    } while (0)
#  define MOD(a) \
    do { \
        CHOP(a); \
        MOD28(a); \
    } while (0)
#  define MOD63(a) \
    do { /* this assumes a is not negative */ \
        z_off64_t tmp = a >> 32; \
        a &= 0xffffffffL; \
        a += (tmp << 8) - (tmp << 5) + tmp; \
        tmp = a >> 16; \
        a &= 0xffffL; \
        a += (tmp << 4) - tmp; \
        tmp = a >> 16; \
        a &= 0xffffL; \
        a += (tmp << 4) - tmp; \
        if (a >= BASE) a -= BASE; \
    } while (0)
#else
#  define MOD(a) a %= BASE
#  define MOD28(a) a %= BASE
#  define MOD63(a) a %= BASE
#endif

#include "cpu_features.h"
#if defined(ADLER32_SIMD_SSSE3) || defined(ADLER32_SIMD_NEON) || defined(ADLER32_SIMD_RVV)
#include "adler32_simd.h"
#endif

/* ========================================================================= */
uLong ZEXPORT adler32_z(uLong adler, const Bytef *buf, z_size_t len) {
    unsigned long sum2;
    unsigned n;
    /* TODO(cavalcantii): verify if this lengths are optimal for current CPUs. */
#if defined(ADLER32_SIMD_SSSE3) || defined(ADLER32_SIMD_NEON) \
    || defined(ADLER32_SIMD_RVV)
#if defined(ADLER32_SIMD_SSSE3)
    if (buf != Z_NULL) {
        if (len >= 32) {
            if (x86_cpu_enable_avx512_vnni)
                return adler32_simd_avx512_vnni_(adler, buf, len);
            if (x86_cpu_enable_avx512_bw)
                return adler32_simd_avx512_bw_(adler, buf, len);
            if (x86_cpu_enable_avx2)
                return adler32_simd_avx2_(adler, buf, len);
        }
        if (len >= 64 && x86_cpu_enable_ssse3)
            return adler32_simd_(adler, buf, len);
    }
#elif defined(ADLER32_SIMD_NEON)
    if (buf != Z_NULL && len >= 64)
        return adler32_simd_(adler, buf, len);
#elif defined(ADLER32_SIMD_RVV)
    if (buf != Z_NULL && len >= 32 && riscv_cpu_enable_rvv)
        return adler32_simd_(adler, buf, len);
#endif
#endif

    /* split Adler-32 into component sums */
    sum2 = (adler >> 16) & 0xffff;
    adler &= 0xffff;

    /* in case user likes doing a byte at a time, keep it fast */
    if (len == 1) {
        adler += buf[0];
        if (adler >= BASE)
            adler -= BASE;
        sum2 += adler;
        if (sum2 >= BASE)
            sum2 -= BASE;
        return adler | (sum2 << 16);
    }

#if defined(ADLER32_SIMD_SSSE3) || defined(ADLER32_SIMD_NEON) \
    || defined(RISCV_RVV)
    /*
     * Use SIMD to compute the adler32. Since this function can be
     * freely used, check CPU features here. zlib convention is to
     * call adler32(0, NULL, 0), before making calls to adler32().
     * So this is a good early (and infrequent) place to cache CPU
     * features for those later, more interesting adler32() calls.
     */
    if (buf == Z_NULL) {
        if (!len) /* Assume user is calling adler32(0, NULL, 0); */
            cpu_check_features();
        return 1L;
    }
#else
    /* initial Adler-32 value (deferred check for len == 1 speed) */
    if (buf == Z_NULL)
        return 1L;
#endif

    /* in case short lengths are provided, keep it somewhat fast */
    if (len < 16) {
        while (len--) {
            adler += *buf++;
            sum2 += adler;
        }
        if (adler >= BASE)
            adler -= BASE;
        MOD28(sum2);            /* only added so many BASE's */
        return adler | (sum2 << 16);
    }

    /*
     * Portable 2x-unrolled 32-byte SWAR (SIMD Within A Register) scalar path
     * for 64-bit little-endian targets (zero intrinsics, strict-aliasing and
     * alignment safe via memcpy).
     *
     * Derivation & overflow bounds (Regime A, exact mod BASE = 65521):
     *   - Each 32-byte block is split into 8 x 64-bit lane accumulators
     *     (ev0..od3), each holding 4 x 16-bit byte lanes.
     *   - Batch size n <= 127 blocks (127 * 32 = 4064 <= NMAX = 5552):
     *       max lane sum = 127 * 255 = 32,385 <= 65,535 (no inter-lane carry).
     *   - Per-block byte sum: s = ((a0 + b0) + (a1 + b1)) + ((a2 + b2) + (a3 + b3))
     *     has each 16-bit lane <= 2040, so total <= 8160 < 65536 and
     *     (s * 0x0001000100010001ULL) >> 48 yields the exact 32-byte sum.
     *   - Max sum2 before MOD: 4065 * 65535 + 255 * 4064 * 4065 / 2
     *     = 2,372,499,315 < 2^32 - 1 (fits in 32-bit unsigned long).
     */
#if defined(STDC) && defined(Z_U8) && \
    ((defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
      __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || defined(_WIN32))
    if (len >= 128) {
        z_size_t blocks = len >> 5;
        len &= 31;
        while (blocks) {
            unsigned long s1_start = adler;
            unsigned long s1_run = 0;
            unsigned long ps = 0;
            Z_U8 ev0 = 0, od0 = 0, ev1 = 0, od1 = 0;
            Z_U8 ev2 = 0, od2 = 0, ev3 = 0, od3 = 0;
            unsigned k;
            n = 127U;
            if (n > blocks)
                n = (unsigned)blocks;
            blocks -= n;

            for (k = 0; k < n; k++) {
                Z_U8 w0, w1, w2, w3;
                Z_U8 a0, b0, a1, b1, a2, b2, a3, b3, s;
                memcpy(&w0, buf, 8);
                memcpy(&w1, buf + 8, 8);
                memcpy(&w2, buf + 16, 8);
                memcpy(&w3, buf + 24, 8);
                buf += 32;

                ps += s1_run;
                a0 = w0 & (Z_U8)0x00FF00FF00FF00FFULL;
                b0 = (w0 >> 8) & (Z_U8)0x00FF00FF00FF00FFULL;
                a1 = w1 & (Z_U8)0x00FF00FF00FF00FFULL;
                b1 = (w1 >> 8) & (Z_U8)0x00FF00FF00FF00FFULL;
                a2 = w2 & (Z_U8)0x00FF00FF00FF00FFULL;
                b2 = (w2 >> 8) & (Z_U8)0x00FF00FF00FF00FFULL;
                a3 = w3 & (Z_U8)0x00FF00FF00FF00FFULL;
                b3 = (w3 >> 8) & (Z_U8)0x00FF00FF00FF00FFULL;
                ev0 += a0;
                od0 += b0;
                ev1 += a1;
                od1 += b1;
                ev2 += a2;
                od2 += b2;
                ev3 += a3;
                od3 += b3;
                s = ((a0 + b0) + (a1 + b1)) + ((a2 + b2) + (a3 + b3));
                s1_run += (unsigned long)((s * (Z_U8)0x0001000100010001ULL) >> 48);
            }

            {
                unsigned long sum_w =
                    32UL * (unsigned long)(ev0 & 0xffffU) +
                    31UL * (unsigned long)(od0 & 0xffffU) +
                    30UL * (unsigned long)((ev0 >> 16) & 0xffffU) +
                    29UL * (unsigned long)((od0 >> 16) & 0xffffU) +
                    28UL * (unsigned long)((ev0 >> 32) & 0xffffU) +
                    27UL * (unsigned long)((od0 >> 32) & 0xffffU) +
                    26UL * (unsigned long)(ev0 >> 48) +
                    25UL * (unsigned long)(od0 >> 48) +
                    24UL * (unsigned long)(ev1 & 0xffffU) +
                    23UL * (unsigned long)(od1 & 0xffffU) +
                    22UL * (unsigned long)((ev1 >> 16) & 0xffffU) +
                    21UL * (unsigned long)((od1 >> 16) & 0xffffU) +
                    20UL * (unsigned long)((ev1 >> 32) & 0xffffU) +
                    19UL * (unsigned long)((od1 >> 32) & 0xffffU) +
                    18UL * (unsigned long)(ev1 >> 48) +
                    17UL * (unsigned long)(od1 >> 48) +
                    16UL * (unsigned long)(ev2 & 0xffffU) +
                    15UL * (unsigned long)(od2 & 0xffffU) +
                    14UL * (unsigned long)((ev2 >> 16) & 0xffffU) +
                    13UL * (unsigned long)((od2 >> 16) & 0xffffU) +
                    12UL * (unsigned long)((ev2 >> 32) & 0xffffU) +
                    11UL * (unsigned long)((od2 >> 32) & 0xffffU) +
                    10UL * (unsigned long)(ev2 >> 48) +
                     9UL * (unsigned long)(od2 >> 48) +
                     8UL * (unsigned long)(ev3 & 0xffffU) +
                     7UL * (unsigned long)(od3 & 0xffffU) +
                     6UL * (unsigned long)((ev3 >> 16) & 0xffffU) +
                     5UL * (unsigned long)((od3 >> 16) & 0xffffU) +
                     4UL * (unsigned long)((ev3 >> 32) & 0xffffU) +
                     3UL * (unsigned long)((od3 >> 32) & 0xffffU) +
                     2UL * (unsigned long)(ev3 >> 48) +
                     1UL * (unsigned long)(od3 >> 48);

                adler = s1_start + s1_run;
                sum2 += 32UL * (unsigned long)n * s1_start + 32UL * ps + sum_w;
                MOD(adler);
                MOD(sum2);
            }
        }
        if (len) {
            if (len >= 16) {
                len -= 16;
                DO16(buf);
                buf += 16;
            }
            while (len--) {
                adler += *buf++;
                sum2 += adler;
            }
            if (adler >= BASE)
                adler -= BASE;
            MOD28(sum2);
        }
        return adler | (sum2 << 16);
    }
    if (len >= 32) {
        unsigned long s1_start = adler;
        unsigned long s1_run = 0;
        unsigned long ps = 0;
        Z_U8 ev0 = 0, od0 = 0, ev1 = 0, od1 = 0;
        unsigned k;
        n = (unsigned)(len >> 4); /* 2 <= n <= 7 */
        len &= 15;
        for (k = 0; k < n; k++) {
            Z_U8 w0, w1, a0, b0, a1, b1, s;
            memcpy(&w0, buf, 8);
            memcpy(&w1, buf + 8, 8);
            buf += 16;

            ps += s1_run;
            a0 = w0 & (Z_U8)0x00FF00FF00FF00FFULL;
            b0 = (w0 >> 8) & (Z_U8)0x00FF00FF00FF00FFULL;
            a1 = w1 & (Z_U8)0x00FF00FF00FF00FFULL;
            b1 = (w1 >> 8) & (Z_U8)0x00FF00FF00FF00FFULL;
            ev0 += a0;
            od0 += b0;
            ev1 += a1;
            od1 += b1;
            s = (a0 + b0) + (a1 + b1);
            s1_run += (unsigned long)((s * (Z_U8)0x0001000100010001ULL) >> 48);
        }
        {
            unsigned long sum_w =
                16UL * (unsigned long)(ev0 & 0xffffU) +
                15UL * (unsigned long)(od0 & 0xffffU) +
                14UL * (unsigned long)((ev0 >> 16) & 0xffffU) +
                13UL * (unsigned long)((od0 >> 16) & 0xffffU) +
                12UL * (unsigned long)((ev0 >> 32) & 0xffffU) +
                11UL * (unsigned long)((od0 >> 32) & 0xffffU) +
                10UL * (unsigned long)(ev0 >> 48) +
                 9UL * (unsigned long)(od0 >> 48) +
                 8UL * (unsigned long)(ev1 & 0xffffU) +
                 7UL * (unsigned long)(od1 & 0xffffU) +
                 6UL * (unsigned long)((ev1 >> 16) & 0xffffU) +
                 5UL * (unsigned long)((od1 >> 16) & 0xffffU) +
                 4UL * (unsigned long)((ev1 >> 32) & 0xffffU) +
                 3UL * (unsigned long)((od1 >> 32) & 0xffffU) +
                 2UL * (unsigned long)(ev1 >> 48) +
                 1UL * (unsigned long)(od1 >> 48);

            adler = s1_start + s1_run;
            sum2 += 16UL * (unsigned long)n * s1_start + 16UL * ps + sum_w;
            MOD(adler);
            MOD(sum2);
        }
        if (len) {
            while (len--) {
                adler += *buf++;
                sum2 += adler;
            }
            if (adler >= BASE)
                adler -= BASE;
            MOD28(sum2);
        }
        return adler | (sum2 << 16);
    }
#endif

    /* do length NMAX blocks -- requires just one modulo operation */
    while (len >= NMAX) {
        len -= NMAX;
        n = NMAX / 16;          /* NMAX is divisible by 16 */
        do {
            DO16(buf);          /* 16 sums unrolled */
            buf += 16;
        } while (--n);
        MOD(adler);
        MOD(sum2);
    }

    /* do remaining bytes (less than NMAX, still just one modulo) */
    if (len) {                  /* avoid modulos if none remaining */
        while (len >= 16) {
            len -= 16;
            DO16(buf);
            buf += 16;
        }
        while (len--) {
            adler += *buf++;
            sum2 += adler;
        }
        MOD(adler);
        MOD(sum2);
    }

    /* return recombined sums */
    return adler | (sum2 << 16);
}

/* ========================================================================= */
uLong ZEXPORT adler32(uLong adler, const Bytef *buf, uInt len) {
    return adler32_z(adler, buf, len);
}

/* ========================================================================= */
local uLong adler32_combine_(uLong adler1, uLong adler2, z_off64_t len2) {
    unsigned long sum1;
    unsigned long sum2;
    unsigned rem;

    /* for negative len, return invalid adler32 as a clue for debugging */
    if (len2 < 0)
        return 0xffffffffUL;

    /* the derivation of this formula is left as an exercise for the reader */
    MOD63(len2);                /* assumes len2 >= 0 */
    rem = (unsigned)len2;
    sum1 = adler1 & 0xffff;
    sum2 = rem * sum1;
    MOD(sum2);
    sum1 += (adler2 & 0xffff) + BASE - 1;
    sum2 += ((adler1 >> 16) & 0xffff) + ((adler2 >> 16) & 0xffff) + BASE - rem;
    if (sum1 >= BASE) sum1 -= BASE;
    if (sum1 >= BASE) sum1 -= BASE;
    if (sum2 >= ((unsigned long)BASE << 1)) sum2 -= ((unsigned long)BASE << 1);
    if (sum2 >= BASE) sum2 -= BASE;
    return sum1 | (sum2 << 16);
}

/* ========================================================================= */
uLong ZEXPORT adler32_combine(uLong adler1, uLong adler2, z_off_t len2) {
    return adler32_combine_(adler1, adler2, len2);
}

uLong ZEXPORT adler32_combine64(uLong adler1, uLong adler2, z_off64_t len2) {
    return adler32_combine_(adler1, adler2, len2);
}
