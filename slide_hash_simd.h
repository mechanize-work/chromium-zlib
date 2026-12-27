/* slide_hash_simd.h
 *
 * Copyright 2022 The Chromium Authors
 * Use of this source code is governed by a BSD-style license that can be
 * found in the Chromium source repository LICENSE file.
 */

#ifndef SLIDE_HASH_SIMD_H
#define SLIDE_HASH_SIMD_H

#include "deflate.h"

#ifndef INLINE
#if defined(_MSC_VER) && !defined(__clang__)
#define INLINE __inline
#else
#define INLINE inline
#endif
#endif

#if defined(CPU_NO_SIMD)

#error SIMD has been disabled for your build target

#elif defined(DEFLATE_SLIDE_HASH_SSE2)

#include <immintrin.h>  /* SSE2 / AVX2 */
#include "cpu_features.h"

#define Z_SLIDE_INIT_SIMD(wsize) _mm_set1_epi16((ush)(wsize))

#define Z_SLIDE_HASH_SIMD(table, size, vector_wsize) \
    for (const Posf* const end = table + size; table != end;) { \
        __m128i vO = _mm_loadu_si128((__m128i *)(table + 0)); \
        vO = _mm_subs_epu16(vO, vector_wsize); \
        _mm_storeu_si128((__m128i *)(table + 0), vO); \
        table += 8; \
    }

#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("avx2")))
#endif
local void slide_hash_avx2(
    Posf *head, Posf *prev, const uInt w_size, const uInt hash_size) {
    const __m256i vec_wsize = _mm256_set1_epi16((short)(ush)(w_size));
    const Posf *end;
    for (end = head + hash_size; head + 32 <= end; head += 32) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(head + 0));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(head + 16));
        v0 = _mm256_subs_epu16(v0, vec_wsize);
        v1 = _mm256_subs_epu16(v1, vec_wsize);
        _mm256_storeu_si256((__m256i *)(head + 0), v0);
        _mm256_storeu_si256((__m256i *)(head + 16), v1);
    }
    for (; head < end; head += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)head);
        v = _mm256_subs_epu16(v, vec_wsize);
        _mm256_storeu_si256((__m256i *)head, v);
    }
#ifndef FASTEST
    for (end = prev + w_size; prev + 32 <= end; prev += 32) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(prev + 0));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(prev + 16));
        v0 = _mm256_subs_epu16(v0, vec_wsize);
        v1 = _mm256_subs_epu16(v1, vec_wsize);
        _mm256_storeu_si256((__m256i *)(prev + 0), v0);
        _mm256_storeu_si256((__m256i *)(prev + 16), v1);
    }
    for (; prev < end; prev += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)prev);
        v = _mm256_subs_epu16(v, vec_wsize);
        _mm256_storeu_si256((__m256i *)prev, v);
    }
#else
    (void)prev;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("avx512f,avx512bw,avx512vl")))
#endif
local void slide_hash_avx512(
    Posf *head, Posf *prev, const uInt w_size, const uInt hash_size) {
    const __m512i vec_wsize = _mm512_set1_epi16((short)(ush)(w_size));
    const Posf *end;
    for (end = head + hash_size; head + 128 <= end; head += 128) {
        __m512i v0 = _mm512_loadu_si512((const __m512i *)(head + 0));
        __m512i v1 = _mm512_loadu_si512((const __m512i *)(head + 32));
        __m512i v2 = _mm512_loadu_si512((const __m512i *)(head + 64));
        __m512i v3 = _mm512_loadu_si512((const __m512i *)(head + 96));
        v0 = _mm512_subs_epu16(v0, vec_wsize);
        v1 = _mm512_subs_epu16(v1, vec_wsize);
        v2 = _mm512_subs_epu16(v2, vec_wsize);
        v3 = _mm512_subs_epu16(v3, vec_wsize);
        _mm512_storeu_si512((__m512i *)(head + 0), v0);
        _mm512_storeu_si512((__m512i *)(head + 32), v1);
        _mm512_storeu_si512((__m512i *)(head + 64), v2);
        _mm512_storeu_si512((__m512i *)(head + 96), v3);
    }
    for (; head + 32 <= end; head += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i *)head);
        v = _mm512_subs_epu16(v, vec_wsize);
        _mm512_storeu_si512((__m512i *)head, v);
    }
    if (head < end) {
        const __m256i vw256 = _mm512_castsi512_si256(vec_wsize);
        __m256i v = _mm256_loadu_si256((const __m256i *)head);
        v = _mm256_subs_epu16(v, vw256);
        _mm256_storeu_si256((__m256i *)head, v);
    }
#ifndef FASTEST
    for (end = prev + w_size; prev + 128 <= end; prev += 128) {
        __m512i v0 = _mm512_loadu_si512((const __m512i *)(prev + 0));
        __m512i v1 = _mm512_loadu_si512((const __m512i *)(prev + 32));
        __m512i v2 = _mm512_loadu_si512((const __m512i *)(prev + 64));
        __m512i v3 = _mm512_loadu_si512((const __m512i *)(prev + 96));
        v0 = _mm512_subs_epu16(v0, vec_wsize);
        v1 = _mm512_subs_epu16(v1, vec_wsize);
        v2 = _mm512_subs_epu16(v2, vec_wsize);
        v3 = _mm512_subs_epu16(v3, vec_wsize);
        _mm512_storeu_si512((__m512i *)(prev + 0), v0);
        _mm512_storeu_si512((__m512i *)(prev + 32), v1);
        _mm512_storeu_si512((__m512i *)(prev + 64), v2);
        _mm512_storeu_si512((__m512i *)(prev + 96), v3);
    }
    for (; prev + 32 <= end; prev += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i *)prev);
        v = _mm512_subs_epu16(v, vec_wsize);
        _mm512_storeu_si512((__m512i *)prev, v);
    }
    if (prev < end) {
        const __m256i vw256 = _mm512_castsi512_si256(vec_wsize);
        __m256i v = _mm256_loadu_si256((const __m256i *)prev);
        v = _mm256_subs_epu16(v, vw256);
        _mm256_storeu_si256((__m256i *)prev, v);
    }
#else
    (void)prev;
#endif
}

typedef __m128i z_vec128i_u16x8_t;

#elif defined(DEFLATE_SLIDE_HASH_NEON)

#include <arm_neon.h>  /* NEON */

#define Z_SLIDE_INIT_SIMD(wsize) vdupq_n_u16((ush)(wsize))

#define Z_SLIDE_HASH_SIMD(table, size, vector_wsize) \
    for (const Posf* const end = table + size; table != end;) { \
        uint16x8_t vO = vld1q_u16(table + 0); \
        uint16x8_t v8 = vld1q_u16(table + 8); \
        vO = vqsubq_u16(vO, vector_wsize); \
        v8 = vqsubq_u16(v8, vector_wsize); \
        vst1q_u16(table + 0, vO); \
        vst1q_u16(table + 8, v8); \
        table += 8 + 8; \
    }

typedef uint16x8_t z_vec128i_u16x8_t;

#else

#error slide_hash_simd is not defined for your build target

#endif

/* ===========================================================================
 * Slide the hash table when sliding the window down (could be avoided with 32
 * bit values at the expense of memory usage). We slide even when level == 0 to
 * keep the hash table consistent if we switch back to level > 0 later.
 */
local INLINE void slide_hash_simd(
    Posf *head, Posf *prev, const uInt w_size, const uInt hash_size) {
    /*
     * The SIMD implementation of the hash table slider assumes:
     *
     * 1. hash chain offset is 2 bytes. Should be true as Pos is "ush" type.
     */
    Assert(sizeof(Pos) == 2, "Pos type size error: should be 2 bytes");
    Assert(sizeof(ush) == 2, "ush type size error: should be 2 bytes");

    Assert(hash_size <= (1 << 16), "Hash table maximum size error");
    Assert(hash_size >= (1 << 8), "Hash table minimum size error");
    Assert(w_size == (ush)w_size, "Prev table size error");

    /*
     * 2. The hash & prev table sizes are a multiple of 32 bytes (256 bits),
     * since the NEON table slider moves two 128-bit items per loop (loop is
     * unrolled on NEON for performance, see http://crbug.com/863257).
     */
    Assert(!((hash_size * sizeof(head[0])) & (32 - 1)),
        "Hash table size error: should be a multiple of 32 bytes");
    Assert(!((w_size * sizeof(prev[0])) & (32 - 1)),
        "Prev table size error: should be a multiple of 32 bytes");

#if defined(DEFLATE_SLIDE_HASH_SSE2)
    if (x86_cpu_enable_avx512_bw) {
        slide_hash_avx512(head, prev, w_size, hash_size);
        return;
    }
    if (x86_cpu_enable_avx2) {
        slide_hash_avx2(head, prev, w_size, hash_size);
        return;
    }
#endif

    /*
     * Duplicate (ush)w_size in each uint16_t component of a 128-bit vector.
     */
    const z_vec128i_u16x8_t vec_wsize = Z_SLIDE_INIT_SIMD(w_size);

    /*
     * Slide {head,prev} hash chain values: subtracts (ush)w_size from every
     * value with a saturating SIMD subtract, to clamp the result to 0(NIL),
     * to implement slide_hash() `(m >= wsize ? m - wsize : NIL);` code.
     */
    Z_SLIDE_HASH_SIMD(head, hash_size, vec_wsize);
#ifndef FASTEST
    Z_SLIDE_HASH_SIMD(prev, w_size, vec_wsize);
#endif

}

#undef z_vec128i_u16x8_t
#undef Z_SLIDE_HASH_SIMD
#undef Z_SLIDE_INIT_SIMD

#endif  /* SLIDE_HASH_SIMD_H */
