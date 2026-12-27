/* adler32_simd.c
 *
 * Copyright 2017 The Chromium Authors
 * Use of this source code is governed by a BSD-style license that can be
 * found in the Chromium source repository LICENSE file.
 *
 * Per http://en.wikipedia.org/wiki/Adler-32 the adler32 A value (aka s1) is
 * the sum of N input data bytes D1 ... DN,
 *
 *   A = A0 + D1 + D2 + ... + DN
 *
 * where A0 is the initial value.
 *
 * SSE2 _mm_sad_epu8() can be used for byte sums (see http://bit.ly/2wpUOeD,
 * for example) and accumulating the byte sums can use SSE shuffle-adds (see
 * the "Integer" section of http://bit.ly/2erPT8t for details). Arm NEON has
 * similar instructions.
 *
 * The adler32 B value (aka s2) sums the A values from each step:
 *
 *   B0 + (A0 + D1) + (A0 + D1 + D2) + ... + (A0 + D1 + D2 + ... + DN) or
 *
 *       B0 + N.A0 + N.D1 + (N-1).D2 + (N-2).D3 + ... + (N-(N-1)).DN
 *
 * B0 being the initial value. For 32 bytes (ideal for garden-variety SIMD):
 *
 *   B = B0 + 32.A0 + [D1 D2 D3 ... D32] x [32 31 30 ... 1].
 *
 * Adjacent blocks of 32 input bytes can be iterated with the expressions to
 * compute the adler32 s1 s2 of M >> 32 input bytes [1].
 *
 * As M grows, the s1 s2 sums grow. If left unchecked, they would eventually
 * overflow the precision of their integer representation (bad). However, s1
 * and s2 also need to be computed modulo the adler BASE value (reduced). If
 * at most NMAX bytes are processed before a reduce, s1 s2 _cannot_ overflow
 * a uint32_t type (the NMAX constraint) [2].
 *
 * [1] the iterative equations for s2 contain constant factors; these can be
 * hoisted from the n-blocks do loop of the SIMD code.
 *
 * [2] zlib adler32_z() uses this fact to implement NMAX-block-based updates
 * of the adler s1 s2 of uint32_t type (see adler32.c).
 */

#include "adler32_simd.h"

/* Definitions from adler32.c: largest prime smaller than 65536 */
#define BASE 65521U
/* NMAX is the largest n such that 255n(n+1)/2 + (n+1)(BASE-1) <= 2^32-1 */
#define NMAX 5552

#if defined(ADLER32_SIMD_SSSE3)

#include <immintrin.h>

#if defined(__GNUC__)
__attribute__((__target__("ssse3")))
#endif
uint32_t ZLIB_INTERNAL adler32_simd_(  /* SSSE3 */
    uint32_t adler,
    const unsigned char *buf,
    z_size_t len)
{
    /*
     * Split Adler-32 into component sums.
     */
    uint32_t s1 = adler & 0xffff;
    uint32_t s2 = adler >> 16;

    /*
     * Process the data in blocks.
     */
    const unsigned BLOCK_SIZE = 1 << 5;

    z_size_t blocks = len / BLOCK_SIZE;
    len -= blocks * BLOCK_SIZE;

    while (blocks)
    {
        unsigned n = NMAX / BLOCK_SIZE;  /* The NMAX constraint. */
        if (n > blocks)
            n = (unsigned) blocks;
        blocks -= n;

        const __m128i tap1 =
            _mm_setr_epi8(32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17);
        const __m128i tap2 =
            _mm_setr_epi8(16,15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
        const __m128i zero =
            _mm_setr_epi8( 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        const __m128i ones =
            _mm_set_epi16( 1, 1, 1, 1, 1, 1, 1, 1);

        /*
         * Process n blocks of data. At most NMAX data bytes can be
         * processed before s2 must be reduced modulo BASE.
         */
        __m128i v_ps = _mm_set_epi32(0, 0, 0, s1 * n);
        __m128i v_s2 = _mm_set_epi32(0, 0, 0, s2);
        __m128i v_s1 = _mm_set_epi32(0, 0, 0, 0);

        do {
            /*
             * Load 32 input bytes.
             */
            const __m128i bytes1 = _mm_loadu_si128((__m128i*)(buf));
            const __m128i bytes2 = _mm_loadu_si128((__m128i*)(buf + 16));

            /*
             * Add previous block byte sum to v_ps.
             */
            v_ps = _mm_add_epi32(v_ps, v_s1);

            /*
             * Horizontally add the bytes for s1, multiply-adds the
             * bytes by [ 32, 31, 30, ... ] for s2.
             */
            v_s1 = _mm_add_epi32(v_s1, _mm_sad_epu8(bytes1, zero));
            const __m128i mad1 = _mm_maddubs_epi16(bytes1, tap1);
            v_s2 = _mm_add_epi32(v_s2, _mm_madd_epi16(mad1, ones));

            v_s1 = _mm_add_epi32(v_s1, _mm_sad_epu8(bytes2, zero));
            const __m128i mad2 = _mm_maddubs_epi16(bytes2, tap2);
            v_s2 = _mm_add_epi32(v_s2, _mm_madd_epi16(mad2, ones));

            buf += BLOCK_SIZE;

        } while (--n);

        v_s2 = _mm_add_epi32(v_s2, _mm_slli_epi32(v_ps, 5));

        /*
         * Sum epi32 ints v_s1(s2) and accumulate in s1(s2).
         */

#define S23O1 _MM_SHUFFLE(2,3,0,1)  /* A B C D -> B A D C */
#define S1O32 _MM_SHUFFLE(1,0,3,2)  /* A B C D -> C D A B */

        v_s1 = _mm_add_epi32(v_s1, _mm_shuffle_epi32(v_s1, S23O1));
        v_s1 = _mm_add_epi32(v_s1, _mm_shuffle_epi32(v_s1, S1O32));

        s1 += _mm_cvtsi128_si32(v_s1);

        v_s2 = _mm_add_epi32(v_s2, _mm_shuffle_epi32(v_s2, S23O1));
        v_s2 = _mm_add_epi32(v_s2, _mm_shuffle_epi32(v_s2, S1O32));

        s2 = _mm_cvtsi128_si32(v_s2);

#undef S23O1
#undef S1O32

        /*
         * Reduce.
         */
        s1 %= BASE;
        s2 %= BASE;
    }

    /*
     * Handle leftover data.
     */
    if (len) {
        if (len >= 16) {
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            len -= 16;
        }

        while (len--) {
            s2 += (s1 += *buf++);
        }

        if (s1 >= BASE)
            s1 -= BASE;
        s2 %= BASE;
    }

    /*
     * Return the recombined sums.
     */
    return s1 | (s2 << 16);
}

/*
 * AVX2 256-bit Adler-32 kernel (64 bytes/iteration + 32-byte vector tail).
 *
 * Constant & overflow derivations (Regime A, exact mod BASE = 65521):
 *   - BLOCK_SIZE = 64 bytes (two 32-byte AVX2 vectors b1, b2).
 *   - MAX_BLOCKS = NMAX / 64 = 86 (86 * 64 = 5504 <= 5552 = NMAX).
 *   - tap1 = [64, 63, ..., 33]: max _mm256_maddubs_epi16 pair sum is
 *     255 * (64 + 63) = 32385 <= 32767 = INT16_MAX (zero signed saturation).
 *   - tap2 = [32, 31, ..., 1]: max _mm256_maddubs_epi16 pair sum is
 *     255 * (32 + 31) = 16065 <= 32767 = INT16_MAX.
 *   - Per-lane _mm256_madd_epi16 accumulation over 86 blocks is at most
 *     86 * (64260 + 31875) = 8,267,610 << 2^31.
 *   - Even for worst-case unnormalized 16-bit seed (s1 = s2 = 65535) and
 *     86 blocks of 0xFF bytes:
 *       s1_total <= 65535 + 5504 * 255 = 1,469,055 < 2^32,
 *       s2_total <= 5505 * 65535 + 255 * 5504 * 5505 / 2
 *                 = 4,223,854,455 < 2^32 - 1.
 *   - Therefore neither v_s1, v_ps, v_s2, nor final s1/s2 can overflow u32.
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("avx2")))
#endif
uint32_t ZLIB_INTERNAL adler32_simd_avx2_(  /* AVX2 */
    uint32_t adler,
    const unsigned char *buf,
    z_size_t len)
{
    uint32_t s1 = adler & 0xffffU;
    uint32_t s2 = adler >> 16;

    const __m256i tap1 = _mm256_setr_epi8(
        64,63,62,61,60,59,58,57,56,55,54,53,52,51,50,49,
        48,47,46,45,44,43,42,41,40,39,38,37,36,35,34,33);
    const __m256i tap2 = _mm256_setr_epi8(
        32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,
        16,15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);

    const unsigned BLOCK_SIZE = 64U;
    z_size_t blocks = len >> 6;
    len &= (BLOCK_SIZE - 1U);

    while (blocks) {
        unsigned n = NMAX / BLOCK_SIZE; /* 86 blocks = 5504 bytes <= NMAX */
        if (n > blocks)
            n = (unsigned)blocks;
        blocks -= n;

        __m256i v_ps = _mm256_setzero_si256();
        __m256i v_s2 = _mm256_setzero_si256();
        __m256i v_s1 = _mm256_setzero_si256();

        uint32_t s1_start = s1;
        unsigned m = n;

        do {
            const __m256i bytes1 = _mm256_loadu_si256((const __m256i *)(buf));
            const __m256i bytes2 = _mm256_loadu_si256((const __m256i *)(buf + 32));
            buf += BLOCK_SIZE;

            v_ps = _mm256_add_epi32(v_ps, v_s1);

            const __m256i sad1 = _mm256_sad_epu8(bytes1, zero);
            const __m256i sad2 = _mm256_sad_epu8(bytes2, zero);
            v_s1 = _mm256_add_epi32(v_s1, _mm256_add_epi32(sad1, sad2));

            const __m256i mad1 = _mm256_maddubs_epi16(bytes1, tap1);
            const __m256i mad2 = _mm256_maddubs_epi16(bytes2, tap2);
            v_s2 = _mm256_add_epi32(v_s2, _mm256_madd_epi16(mad1, ones));
            v_s2 = _mm256_add_epi32(v_s2, _mm256_madd_epi16(mad2, ones));
        } while (--m);

        v_s2 = _mm256_add_epi32(v_s2, _mm256_slli_epi32(v_ps, 6));

        /* Horizontal reduction of four 64-bit SAD lanes in v_s1. */
        __m128i s1_128 = _mm_add_epi32(_mm256_castsi256_si128(v_s1),
                                       _mm256_extracti128_si256(v_s1, 1));
        s1_128 = _mm_add_epi32(s1_128, _mm_shuffle_epi32(s1_128, _MM_SHUFFLE(1,0,3,2)));
        s1 = s1_start + (uint32_t)_mm_cvtsi128_si32(s1_128);

        /* Horizontal reduction of eight 32-bit lanes in v_s2. */
        __m128i s2_128 = _mm_add_epi32(_mm256_castsi256_si128(v_s2),
                                       _mm256_extracti128_si256(v_s2, 1));
        s2_128 = _mm_add_epi32(s2_128, _mm_shuffle_epi32(s2_128, _MM_SHUFFLE(2,3,0,1)));
        s2_128 = _mm_add_epi32(s2_128, _mm_shuffle_epi32(s2_128, _MM_SHUFFLE(1,0,3,2)));
        s2 += 64U * n * s1_start + (uint32_t)_mm_cvtsi128_si32(s2_128);

        s1 %= BASE;
        s2 %= BASE;
    }

    /* Handle a 32-byte vector tail (also handles inputs of length 32..63). */
    if (len >= 32U) {
        const __m256i bytes1 = _mm256_loadu_si256((const __m256i *)(buf));
        buf += 32;
        len -= 32U;

        const __m256i sad1 = _mm256_sad_epu8(bytes1, zero);
        const __m256i mad1 = _mm256_madd_epi16(_mm256_maddubs_epi16(bytes1, tap2), ones);

        __m128i s1_128 = _mm_add_epi32(_mm256_castsi256_si128(sad1),
                                       _mm256_extracti128_si256(sad1, 1));
        s1_128 = _mm_add_epi32(s1_128, _mm_shuffle_epi32(s1_128, _MM_SHUFFLE(1,0,3,2)));

        __m128i s2_128 = _mm_add_epi32(_mm256_castsi256_si128(mad1),
                                       _mm256_extracti128_si256(mad1, 1));
        s2_128 = _mm_add_epi32(s2_128, _mm_shuffle_epi32(s2_128, _MM_SHUFFLE(2,3,0,1)));
        s2_128 = _mm_add_epi32(s2_128, _mm_shuffle_epi32(s2_128, _MM_SHUFFLE(1,0,3,2)));

        s2 += 32U * s1 + (uint32_t)_mm_cvtsi128_si32(s2_128);
        s1 += (uint32_t)_mm_cvtsi128_si32(s1_128);
        s1 %= BASE;
        s2 %= BASE;
    }

    /* Handle remaining 0..31 bytes. */
    if (len) {
        if (len >= 16U) {
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            len -= 16U;
        }
        while (len--) {
            s2 += (s1 += *buf++);
        }
        if (s1 >= BASE)
            s1 -= BASE;
        s2 %= BASE;
    }

    return s1 | (s2 << 16);
}

/*
 * AVX-512 BW + VNNI helper for small inputs (<512 B) and <256 B tails.
 * Separated as noinline so the 4x 256-byte hot loop keeps a minimal live ZMM
 * working set (zero spills / minimal register moves in GCC and Clang).
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("avx512f,avx512bw,avx512vl,avx512vnni"), noinline))
#endif
static uint32_t adler32_simd_avx512_vnni_tail_(
    uint32_t s1,
    uint32_t s2,
    const unsigned char *buf,
    z_size_t len)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i w64 = _mm512_setr_epi32(
        0x3d3e3f40, 0x393a3b3c, 0x35363738, 0x31323334,
        0x2d2e2f30, 0x292a2b2c, 0x25262728, 0x21222324,
        0x1d1e1f20, 0x191a1b1c, 0x15161718, 0x11121314,
        0x0d0e0f10, 0x090a0b0c, 0x05060708, 0x01020304);

    if (len >= 64U) {
        unsigned n = (unsigned)(len >> 6); /* len < 512 => n <= 7 */
        len &= 63U;
        __m512i v_s1 = zero, v_ps = zero, v_s2 = zero;
        unsigned m = n;
        do {
            const __m512i b = _mm512_loadu_si512((const __m512i *)buf);
            buf += 64;
            v_ps = _mm512_add_epi32(v_ps, v_s1);
            v_s1 = _mm512_dpbusd_epi32(v_s1, b, ones);
            v_s2 = _mm512_dpbusd_epi32(v_s2, b, w64);
        } while (--m);
        v_s2 = _mm512_add_epi32(v_s2, _mm512_slli_epi32(v_ps, 6));
        uint64_t sc = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(v_s1);
        uint64_t sw = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(v_s2);
        s2 = (uint32_t)((s2 + 64ULL * n * s1 + sw) % BASE);
        s1 = (uint32_t)((s1 + sc) % BASE);
    }

    if (len >= 32U) {
        const __m256i ones256 = _mm512_castsi512_si256(ones);
        const __m256i w32 = _mm256_setr_epi32(
            0x1d1e1f20, 0x191a1b1c, 0x15161718, 0x11121314,
            0x0d0e0f10, 0x090a0b0c, 0x05060708, 0x01020304);
        const __m256i b = _mm256_loadu_si256((const __m256i *)buf);
        buf += 32;
        len -= 32U;

        const __m256i v1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), b, ones256);
        const __m256i v2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), b, w32);

        __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(v1),
                                   _mm256_extracti128_si256(v1, 1));
        a1 = _mm_add_epi32(a1, _mm_shuffle_epi32(a1, _MM_SHUFFLE(2,3,0,1)));
        a1 = _mm_add_epi32(a1, _mm_shuffle_epi32(a1, _MM_SHUFFLE(1,0,3,2)));

        __m128i a2 = _mm_add_epi32(_mm256_castsi256_si128(v2),
                                   _mm256_extracti128_si256(v2, 1));
        a2 = _mm_add_epi32(a2, _mm_shuffle_epi32(a2, _MM_SHUFFLE(2,3,0,1)));
        a2 = _mm_add_epi32(a2, _mm_shuffle_epi32(a2, _MM_SHUFFLE(1,0,3,2)));

        s2 += 32U * s1 + (uint32_t)_mm_cvtsi128_si32(a2);
        s1 += (uint32_t)_mm_cvtsi128_si32(a1);
        s1 %= BASE;
        s2 %= BASE;
    }

    if (len) {
        if (len >= 16U) {
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            len -= 16U;
        }
        while (len--) {
            s2 += (s1 += *buf++);
        }
        if (s1 >= BASE)
            s1 -= BASE;
        s2 %= BASE;
    }

    return s1 | (s2 << 16);
}

/*
 * AVX-512 BW + VNNI 512-bit Adler-32 kernel (4x unrolled = 256 bytes/iteration).
 *
 * Constant & overflow derivation (Regime A, exact mod BASE = 65521):
 *   - Uses _mm512_dpbusd_epi32 (uint8 * int8 -> int32 accumulate) with:
 *       ones = [1, 1, ..., 1]         (all int8 weights == 1 <= 127)
 *       w64  = [64, 63, ..., 2, 1]    (all int8 weights <= 64 <= 127)
 *     so zero signed-byte wrap or 16-bit saturation is possible.
 *   - Each iteration processes four 64-byte vectors (b0, b1, b2, b3):
 *       c0..c3 accumulate unweighted byte sums per 64B slot;
 *       p0, p1 accumulate prefix sums of (c0+c2) and (c1+c3);
 *       w0, w1 accumulate weighted byte sums (weights 64..1) across slots.
 *     The intra-256B weight offsets (192*c0 + 128*c1 + 64*c2) are folded once
 *     per batch via v_off = 3*c0 + 2*c1 + c2 shifted left by 6.
 *   - Batch size n <= 256 iterations (256 * 256 = 65,536 bytes):
 *     Even for all-0xFF input with unnormalized seed s1 = s2 = 65535:
 *       * total c_sum across all 16 lanes <= 256 * 256 * 255 = 16,711,680 < 2^25
 *       * total p_sum across all 16 lanes <= 256 * 255 * 256 * 255 / 2
 *                                          = 2,130,739,200 < 2^31
 *       * total w_sum + (v_off << 6) across all 16 lanes
 *             <= 4 * 256 * 2080 * 255 + 64 * 6 * 256 * 64 * 255
 *              = 543,129,600 + 1,604,321,280 = 2,147,450,880 < 2^31 (2,147,483,648)
 *       * final s2 update in uint64_t: <= 5.52e11 << 2^64.
 *     Every 32-bit lane and every 32-bit horizontal reduction stays strictly
 *     below INT32_MAX (zero signed or unsigned 32-bit overflow).
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("avx512f,avx512bw,avx512vl,avx512vnni")))
#endif
uint32_t ZLIB_INTERNAL adler32_simd_avx512_vnni_(  /* AVX-512 BW + VNNI */
    uint32_t adler,
    const unsigned char *buf,
    z_size_t len)
{
    uint32_t s1 = adler & 0xffffU;
    uint32_t s2 = adler >> 16;

    if (len < 512U)
        return adler32_simd_avx512_vnni_tail_(s1, s2, buf, len);

    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i w64 = _mm512_setr_epi32(
        0x3d3e3f40, 0x393a3b3c, 0x35363738, 0x31323334,
        0x2d2e2f30, 0x292a2b2c, 0x25262728, 0x21222324,
        0x1d1e1f20, 0x191a1b1c, 0x15161718, 0x11121314,
        0x0d0e0f10, 0x090a0b0c, 0x05060708, 0x01020304);

    z_size_t blocks4 = len >> 8;
    len &= 255U;

    while (blocks4) {
        unsigned n = 256U;
        if (n > blocks4)
            n = (unsigned)blocks4;
        blocks4 -= n;

        __m512i c0 = zero, c1 = zero, c2 = zero, c3 = zero;
        __m512i p0 = zero, p1 = zero;
        __m512i w0 = zero, w1 = zero;

        unsigned m = n;
        do {
            const __m512i b0 = _mm512_loadu_si512((const __m512i *)(buf + 0));
            const __m512i b1 = _mm512_loadu_si512((const __m512i *)(buf + 64));
            const __m512i b2 = _mm512_loadu_si512((const __m512i *)(buf + 128));
            const __m512i b3 = _mm512_loadu_si512((const __m512i *)(buf + 192));
            buf += 256;

            p0 = _mm512_add_epi32(p0, _mm512_add_epi32(c0, c2));
            p1 = _mm512_add_epi32(p1, _mm512_add_epi32(c1, c3));

            c0 = _mm512_dpbusd_epi32(c0, b0, ones);
            w0 = _mm512_dpbusd_epi32(w0, b0, w64);
            c1 = _mm512_dpbusd_epi32(c1, b1, ones);
            w1 = _mm512_dpbusd_epi32(w1, b1, w64);
            c2 = _mm512_dpbusd_epi32(c2, b2, ones);
            w0 = _mm512_dpbusd_epi32(w0, b2, w64);
            c3 = _mm512_dpbusd_epi32(c3, b3, ones);
            w1 = _mm512_dpbusd_epi32(w1, b3, w64);
        } while (--m);

        const __m512i c01 = _mm512_add_epi32(c0, c1);
        const __m512i c23 = _mm512_add_epi32(c2, c3);
        const __m512i c_sum = _mm512_add_epi32(c01, c23);
        const __m512i p_sum = _mm512_add_epi32(p0, p1);
        /* v_off = 3*c0 + 2*c1 + c2 = 2*(c0 + c1) + (c0 + c2) */
        const __m512i v_off = _mm512_add_epi32(_mm512_add_epi32(c01, c01),
                                               _mm512_add_epi32(c0, c2));
        const __m512i w_sum = _mm512_add_epi32(_mm512_add_epi32(w0, w1),
                                               _mm512_slli_epi32(v_off, 6));

        const uint64_t sc = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(c_sum);
        const uint64_t sp = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(p_sum);
        const uint64_t sw = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(w_sum);

        s2 = (uint32_t)((s2 + 256ULL * n * s1 + 256ULL * sp + sw) % BASE);
        s1 = (uint32_t)((s1 + sc) % BASE);
    }

    if (!len)
        return s1 | (s2 << 16);
    return adler32_simd_avx512_vnni_tail_(s1, s2, buf, len);
}

/*
 * AVX-512F/BW/VL (non-VNNI) 512-bit Adler-32 fallback (2x unrolled = 128 B/iter).
 * Used on AVX-512 CPUs without AVX512VNNI (e.g., Skylake-X / Cannon Lake).
 * Uses _mm512_maddubs_epi16 (max pair = 255*(64+63) = 32,385 <= INT16_MAX) +
 * _mm512_madd_epi16 + _mm512_sad_epu8 with batch n <= 256 (32 KB), keeping
 * every 32-bit lane and horizontal reduction strictly below INT32_MAX.
 */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("avx512f,avx512bw,avx512vl")))
#endif
uint32_t ZLIB_INTERNAL adler32_simd_avx512_bw_(  /* AVX-512 BW (non-VNNI) */
    uint32_t adler,
    const unsigned char *buf,
    z_size_t len)
{
    uint32_t s1 = adler & 0xffffU;
    uint32_t s2 = adler >> 16;

    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i w64 = _mm512_setr_epi32(
        0x3d3e3f40, 0x393a3b3c, 0x35363738, 0x31323334,
        0x2d2e2f30, 0x292a2b2c, 0x25262728, 0x21222324,
        0x1d1e1f20, 0x191a1b1c, 0x15161718, 0x11121314,
        0x0d0e0f10, 0x090a0b0c, 0x05060708, 0x01020304);

    z_size_t blocks2 = len >> 7;
    len &= 127U;

    while (blocks2) {
        unsigned n = 256U;
        if (n > blocks2)
            n = (unsigned)blocks2;
        blocks2 -= n;

        __m512i c0 = zero, c1 = zero;
        __m512i p0 = zero, p1 = zero;
        __m512i w0 = zero, w1 = zero;

        unsigned m = n;
        do {
            const __m512i b0 = _mm512_loadu_si512((const __m512i *)(buf + 0));
            const __m512i b1 = _mm512_loadu_si512((const __m512i *)(buf + 64));
            buf += 128;

            p0 = _mm512_add_epi32(p0, c0);
            p1 = _mm512_add_epi32(p1, c1);
            c0 = _mm512_add_epi32(c0, _mm512_sad_epu8(b0, zero));
            c1 = _mm512_add_epi32(c1, _mm512_sad_epu8(b1, zero));

            const __m512i m0 = _mm512_maddubs_epi16(b0, w64);
            const __m512i m1 = _mm512_maddubs_epi16(b1, w64);
            w0 = _mm512_add_epi32(w0, _mm512_madd_epi16(m0, ones16));
            w1 = _mm512_add_epi32(w1, _mm512_madd_epi16(m1, ones16));
        } while (--m);

        const uint64_t sc0 = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(c0);
        const uint64_t sc1 = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(c1);
        const uint64_t sp = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(
            _mm512_add_epi32(p0, p1));
        const uint64_t sw = (uint64_t)(uint32_t)_mm512_reduce_add_epi32(
            _mm512_add_epi32(w0, w1));

        s2 = (uint32_t)((s2 + 128ULL * n * s1 + 128ULL * sp + 64ULL * sc0 + sw) % BASE);
        s1 = (uint32_t)((s1 + sc0 + sc1) % BASE);
    }

    if (len >= 64U) {
        const __m512i b = _mm512_loadu_si512((const __m512i *)buf);
        buf += 64;
        len -= 64U;
        const uint32_t sc = (uint32_t)_mm512_reduce_add_epi32(_mm512_sad_epu8(b, zero));
        const uint32_t sw = (uint32_t)_mm512_reduce_add_epi32(
            _mm512_madd_epi16(_mm512_maddubs_epi16(b, w64), ones16));
        s2 = (s2 + 64U * s1 + sw) % BASE;
        s1 = (s1 + sc) % BASE;
    }

    if (len >= 32U) {
        const __m256i zero256 = _mm512_castsi512_si256(zero);
        const __m256i ones256 = _mm512_castsi512_si256(ones16);
        const __m256i w32 = _mm256_setr_epi32(
            0x1d1e1f20, 0x191a1b1c, 0x15161718, 0x11121314,
            0x0d0e0f10, 0x090a0b0c, 0x05060708, 0x01020304);
        const __m256i b = _mm256_loadu_si256((const __m256i *)buf);
        buf += 32;
        len -= 32U;

        const __m256i sad = _mm256_sad_epu8(b, zero256);
        const __m256i mad = _mm256_madd_epi16(_mm256_maddubs_epi16(b, w32), ones256);

        __m128i a1 = _mm_add_epi32(_mm256_castsi256_si128(sad),
                                   _mm256_extracti128_si256(sad, 1));
        a1 = _mm_add_epi32(a1, _mm_shuffle_epi32(a1, _MM_SHUFFLE(1,0,3,2)));

        __m128i a2 = _mm_add_epi32(_mm256_castsi256_si128(mad),
                                   _mm256_extracti128_si256(mad, 1));
        a2 = _mm_add_epi32(a2, _mm_shuffle_epi32(a2, _MM_SHUFFLE(2,3,0,1)));
        a2 = _mm_add_epi32(a2, _mm_shuffle_epi32(a2, _MM_SHUFFLE(1,0,3,2)));

        s2 += 32U * s1 + (uint32_t)_mm_cvtsi128_si32(a2);
        s1 += (uint32_t)_mm_cvtsi128_si32(a1);
        s1 %= BASE;
        s2 %= BASE;
    }

    if (len) {
        if (len >= 16U) {
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            s2 += (s1 += *buf++); s2 += (s1 += *buf++);
            len -= 16U;
        }
        while (len--) {
            s2 += (s1 += *buf++);
        }
        if (s1 >= BASE)
            s1 -= BASE;
        s2 %= BASE;
    }

    return s1 | (s2 << 16);
}

#elif defined(ADLER32_SIMD_NEON)

#include <arm_neon.h>

uint32_t ZLIB_INTERNAL adler32_simd_(  /* NEON */
    uint32_t adler,
    const unsigned char *buf,
    z_size_t len)
{
    /*
     * Split Adler-32 into component sums.
     */
    uint32_t s1 = adler & 0xffff;
    uint32_t s2 = adler >> 16;

    /*
     * Serially compute s1 & s2, until the data is 16-byte aligned.
     */
    if ((uintptr_t)buf & 15) {
        while ((uintptr_t)buf & 15) {
            s2 += (s1 += *buf++);
            --len;
        }

        if (s1 >= BASE)
            s1 -= BASE;
        s2 %= BASE;
    }

    /*
     * Process the data in blocks.
     */
    const unsigned BLOCK_SIZE = 1 << 5;

    z_size_t blocks = len / BLOCK_SIZE;
    len -= blocks * BLOCK_SIZE;

    while (blocks)
    {
        unsigned n = NMAX / BLOCK_SIZE;  /* The NMAX constraint. */
        if (n > blocks)
            n = (unsigned) blocks;
        blocks -= n;

        /*
         * Process n blocks of data. At most NMAX data bytes can be
         * processed before s2 must be reduced modulo BASE.
         */
        uint32x4_t v_s2 = (uint32x4_t) { 0, 0, 0, s1 * n };
        uint32x4_t v_s1 = (uint32x4_t) { 0, 0, 0, 0 };

        uint16x8_t v_column_sum_1 = vdupq_n_u16(0);
        uint16x8_t v_column_sum_2 = vdupq_n_u16(0);
        uint16x8_t v_column_sum_3 = vdupq_n_u16(0);
        uint16x8_t v_column_sum_4 = vdupq_n_u16(0);

        do {
            /*
             * Load 32 input bytes.
             */
            const uint8x16_t bytes1 = vld1q_u8((uint8_t*)(buf));
            const uint8x16_t bytes2 = vld1q_u8((uint8_t*)(buf + 16));

            /*
             * Add previous block byte sum to v_s2.
             */
            v_s2 = vaddq_u32(v_s2, v_s1);

            /*
             * Horizontally add the bytes for s1.
             */
            v_s1 = vpadalq_u16(v_s1, vpadalq_u8(vpaddlq_u8(bytes1), bytes2));

            /*
             * Vertically add the bytes for s2.
             */
            v_column_sum_1 = vaddw_u8(v_column_sum_1, vget_low_u8 (bytes1));
            v_column_sum_2 = vaddw_u8(v_column_sum_2, vget_high_u8(bytes1));
            v_column_sum_3 = vaddw_u8(v_column_sum_3, vget_low_u8 (bytes2));
            v_column_sum_4 = vaddw_u8(v_column_sum_4, vget_high_u8(bytes2));

            buf += BLOCK_SIZE;

        } while (--n);

        v_s2 = vshlq_n_u32(v_s2, 5);

        /*
         * Multiply-add bytes by [ 32, 31, 30, ... ] for s2.
         */
        v_s2 = vmlal_u16(v_s2, vget_low_u16 (v_column_sum_1),
            (uint16x4_t) { 32, 31, 30, 29 });
        v_s2 = vmlal_u16(v_s2, vget_high_u16(v_column_sum_1),
            (uint16x4_t) { 28, 27, 26, 25 });
        v_s2 = vmlal_u16(v_s2, vget_low_u16 (v_column_sum_2),
            (uint16x4_t) { 24, 23, 22, 21 });
        v_s2 = vmlal_u16(v_s2, vget_high_u16(v_column_sum_2),
            (uint16x4_t) { 20, 19, 18, 17 });
        v_s2 = vmlal_u16(v_s2, vget_low_u16 (v_column_sum_3),
            (uint16x4_t) { 16, 15, 14, 13 });
        v_s2 = vmlal_u16(v_s2, vget_high_u16(v_column_sum_3),
            (uint16x4_t) { 12, 11, 10,  9 });
        v_s2 = vmlal_u16(v_s2, vget_low_u16 (v_column_sum_4),
            (uint16x4_t) {  8,  7,  6,  5 });
        v_s2 = vmlal_u16(v_s2, vget_high_u16(v_column_sum_4),
            (uint16x4_t) {  4,  3,  2,  1 });

        /*
         * Sum epi32 ints v_s1(s2) and accumulate in s1(s2).
         */
        uint32x2_t sum1 = vpadd_u32(vget_low_u32(v_s1), vget_high_u32(v_s1));
        uint32x2_t sum2 = vpadd_u32(vget_low_u32(v_s2), vget_high_u32(v_s2));
        uint32x2_t s1s2 = vpadd_u32(sum1, sum2);

        s1 += vget_lane_u32(s1s2, 0);
        s2 += vget_lane_u32(s1s2, 1);

        /*
         * Reduce.
         */
        s1 %= BASE;
        s2 %= BASE;
    }

    /*
     * Handle leftover data.
     */
    if (len) {
        if (len >= 16) {
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);
            s2 += (s1 += *buf++);

            len -= 16;
        }

        while (len--) {
            s2 += (s1 += *buf++);
        }

        if (s1 >= BASE)
            s1 -= BASE;
        s2 %= BASE;
    }

    /*
     * Return the recombined sums.
     */
    return s1 | (s2 << 16);
}

#elif defined(ADLER32_SIMD_RVV)
#include <riscv_vector.h>

/*
 * Patch by Simon Hosie, from:
 *    https://github.com/cloudflare/zlib/pull/55
 */

uint32_t ZLIB_INTERNAL adler32_simd_(  /* RVV */
    uint32_t adler,
    const unsigned char *buf,
    unsigned long len)
{
  size_t vl = __riscv_vsetvlmax_e8m2();
  const vuint16m4_t zero16 = __riscv_vmv_v_x_u16m4(0, vl);
  vuint16m4_t a_sum = zero16;
  vuint32m8_t b_sum = __riscv_vmv_v_x_u32m8(0, vl);

  /* Deal with the part which is not a multiple of vl first; because it's
   * easier to zero-stuff the beginning of the checksum than it is to tweak the
   * multipliers and sums for odd lengths afterwards.
   */
  size_t head = len & (vl - 1);
  if (head > 0) {
    vuint8m2_t zero8 = __riscv_vmv_v_x_u8m2(0, vl);
    vuint8m2_t in = __riscv_vle8_v_u8m2(buf, vl);
    in = __riscv_vslideup(zero8, in, vl - head, vl);
    vuint16m4_t in16 = __riscv_vwcvtu_x(in, vl);
    a_sum = in16;
    buf += head;
  }

  /* We have a 32-bit accumulator, and in each iteration we add 22-times a
   * 16-bit value, plus another 16-bit value.  We periodically subtract up to
   * 65535 times BASE to avoid overflow.  b_overflow estimates how often we
   * need to do this subtraction.
   */
  const int b_overflow = BASE / 23;
  int fixup = b_overflow;
  ssize_t iters = (len - head) / vl;
  while (iters > 0) {
    const vuint16m4_t a_overflow = __riscv_vrsub(a_sum, BASE, vl);
    int batch = iters < 22 ? iters : 22;
    iters -= batch;
    b_sum = __riscv_vwmaccu(b_sum, batch, a_sum, vl);
    vuint16m4_t a_batch = zero16, b_batch = zero16;

    /* Do a short batch, where neither a_sum nor b_sum can overflow a 16-bit
     * register.  Then add them back into the main accumulators.
     */
    while (batch-- > 0) {
      vuint8m2_t in8 = __riscv_vle8_v_u8m2(buf, vl);
      buf += vl;
      b_batch = __riscv_vadd(b_batch, a_batch, vl);
      a_batch = __riscv_vwaddu_wv(a_batch, in8, vl);
    }
    vbool4_t ov = __riscv_vmsgeu(a_batch, a_overflow, vl);
    a_sum = __riscv_vadd(a_sum, a_batch, vl);
    a_sum = __riscv_vadd_mu(ov, a_sum, a_sum, 65536 - BASE, vl);
    b_sum = __riscv_vwaddu_wv(b_sum, b_batch, vl);
    if (--fixup <= 0) {
      b_sum = __riscv_vnmsac(b_sum, BASE, __riscv_vsrl(b_sum, 16, vl), vl);
      fixup = b_overflow;
    }
  }
  /* Adjust per-lane sums to have appropriate offsets from the end of the
   * buffer.
   */
  const vuint16m4_t off = __riscv_vrsub(__riscv_vid_v_u16m4(vl), vl, vl);
  vuint16m4_t bsum16 = __riscv_vncvt_x(__riscv_vremu(b_sum, BASE, vl), vl);
  b_sum = __riscv_vadd(__riscv_vwmulu(a_sum, off, vl),
                       __riscv_vwmulu(bsum16, vl, vl), vl);
  bsum16 = __riscv_vncvt_x(__riscv_vremu(b_sum, BASE, vl), vl);

  /* And finally, do a horizontal sum across the registers for the final
   * result.
   */
  uint32_t a = adler & 0xffff;
  uint32_t b = ((adler >> 16) + a * (len % BASE)) % BASE;
  vuint32m1_t sca = __riscv_vmv_v_x_u32m1(a, 1);
  vuint32m1_t scb = __riscv_vmv_v_x_u32m1(b, 1);
  sca = __riscv_vwredsumu(a_sum, sca, vl);
  scb = __riscv_vwredsumu(bsum16, scb, vl);
  a = __riscv_vmv_x(sca);
  b = __riscv_vmv_x(scb);
  a %= BASE;
  b %= BASE;
  return (b << 16) | a;
}

#endif  /* ADLER32_SIMD_SSSE3 */
