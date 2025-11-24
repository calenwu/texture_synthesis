#include "impl/gemv_avx512/match.hpp"

#include "simde/x86/avx2.h"
#include "simde/x86/avx512.h"

namespace gemv_avx512 {

size_t u8_gemv_argmin_36(const uint8_t *A, const uint32_t *y, const size_t N) {
  size_t argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  const __m256i zero = _mm256_setzero_si256();

  // If A[63] == x[63] = 0, we can pretend to work on 64 elements.
  gemv::n_vec.data[63] = 0;

  const __m256i xu8_0 = _mm256_load_si256(
      reinterpret_cast<const __m256i *>(&gemv::n_vec.data[0]));  //  0-31
  const uint8_t x32 = static_cast<int32_t>(gemv::n_vec.data[32]);
  const uint8_t x33 = static_cast<int32_t>(gemv::n_vec.data[33]);
  const uint8_t x34 = static_cast<int32_t>(gemv::n_vec.data[34]);
  const uint8_t x35 = static_cast<int32_t>(gemv::n_vec.data[35]);

  // implicitly zero-extend by unpacking 0
  const __m256i xi16_0 = _mm256_unpacklo_epi8(xu8_0, zero);  // 0,2,4...30 (16)
  const __m256i xi16_1 = _mm256_unpackhi_epi8(xu8_0, zero);  // 1,3,5...31 (16)

  for (size_t i = 0; i < N; ++i) {
    const __m256i Au8_0 =
        _mm256_load_si256(reinterpret_cast<const __m256i *>(&A[0]));  //  0-31
    const uint8_t A32 = static_cast<int32_t>(A[32]);
    const uint8_t A33 = static_cast<int32_t>(A[33]);
    const uint8_t A34 = static_cast<int32_t>(A[34]);
    const uint8_t A35 = static_cast<int32_t>(A[35]);

    const __m256i Ai16_0 =
        _mm256_unpacklo_epi8(Au8_0, zero);  // 0,2,4...30 (16)
    const __m256i Ai16_1 =
        _mm256_unpackhi_epi8(Au8_0, zero);  // 1,3,5...31 (16)

    // Compute dot product
    const __m256i dot16_0 = _mm256_mullo_epi16(Ai16_0, xi16_0);
    const __m256i dot16_1 = _mm256_mullo_epi16(Ai16_1, xi16_1);

    const __m256i dot32_0 =
        _mm256_unpacklo_epi16(dot16_0, zero);  // 0,4,8...28 (8)
    const __m256i dot32_1 =
        _mm256_unpackhi_epi16(dot16_0, zero);  // 1,5,9...29 (8)
    const __m256i dot32_2 =
        _mm256_unpacklo_epi16(dot16_1, zero);  // 2,6,10...30 (8)
    const __m256i dot32_3 =
        _mm256_unpackhi_epi16(dot16_1, zero);  // 3,7,11...31 (8)

    // Tree-style sum
    const __m256i sum32_0 = _mm256_add_epi32(dot32_0, dot32_1);
    const __m256i sum32_1 = _mm256_add_epi32(dot32_2, dot32_3);
    const __m256i _dot = _mm256_add_epi32(sum32_0, sum32_1);

    // 8-way sum reduction
    const __m128i lo = _mm256_castsi256_si128(_dot);       // [3,2,1,0]
    const __m128i hi = _mm256_extracti128_si256(_dot, 1);  // [7,6,5,4]
    const __m128i dot128 = _mm_add_epi32(lo, hi);  // [3+7, 2+6, 1+5, 0+4]
    const __m128i shuf1 = _mm_shuffle_epi32(dot128, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128i dot64 =
        _mm_add_epi32(dot128, shuf1);  // [3+7+1+5, 2+6+0+4, 3+7+1+5, 2+6+0+4]
    const __m128i shuf2 = _mm_shuffle_epi32(dot64, _MM_SHUFFLE(2, 3, 0, 1));
    const __m128i dot32 =
        _mm_add_epi32(dot64, shuf2);  // [3+7+1+5+2+6+0+4, ...]
    int32_t dot = _mm_cvtsi128_si32(dot32);

    const int32_t mult32 = A32 * x32, mult33 = A33 * x33;
    const int32_t mult34 = A34 * x34, mult35 = A35 * x35;
    dot += mult32 + mult33 + mult34 + mult35;

    const int32_t square_diff = y[i] - 2 * dot;
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    A += 64;
  }

  return argmin;
}

size_t u8_gemv_argmin_63(const uint8_t *A, const uint32_t *y, const size_t N) {
  size_t argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  const __m512i zero = _mm512_setzero_si512();

  // If A[63] == x[63] = 0, we can pretend to work on 64 elements.
  gemv::n_vec.data[63] = 0;

  const __m512i xu8 = _mm512_load_si512(
      reinterpret_cast<const __m512i *>(gemv::n_vec.data));  //  0-63

  // implicitly zero-extend by unpacking 0
  const __m512i xi16_0 = _mm512_unpacklo_epi8(xu8, zero);  // 0,2,4...62 (32)
  const __m512i xi16_1 = _mm512_unpackhi_epi8(xu8, zero);  // 1,3,5...63 (32)

  for (size_t i = 0; i < N; ++i) {
    const __m512i Au8 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(A));  //  0-63

    const __m512i Ai16_0 = _mm512_unpacklo_epi8(Au8, zero);  // 0,2,4...30 (32)
    const __m512i Ai16_1 = _mm512_unpackhi_epi8(Au8, zero);  // 1,3,5...31 (32)

    // Compute dot product
    const __m512i dot16_0 = _mm512_mullo_epi16(Ai16_0, xi16_0);
    const __m512i dot16_1 = _mm512_mullo_epi16(Ai16_1, xi16_1);

    const __m512i dot32_0 =
        _mm512_unpacklo_epi16(dot16_0, zero);  // 0,4,8....60 (16)
    const __m512i dot32_1 =
        _mm512_unpackhi_epi16(dot16_0, zero);  // 1,5,9....61 (16)
    const __m512i dot32_2 =
        _mm512_unpacklo_epi16(dot16_1, zero);  // 2,6,10...62 (16)
    const __m512i dot32_3 =
        _mm512_unpackhi_epi16(dot16_1, zero);  // 3,7,11...63 (16)

    // Tree-style sum
    const __m512i sum01 = _mm512_add_epi32(dot32_0, dot32_1);
    const __m512i sum23 = _mm512_add_epi32(dot32_2, dot32_3);
    const __m512i sum = _mm512_add_epi32(sum01, sum23);

    const int32_t dot = static_cast<int32_t>(_mm512_reduce_add_epi32(sum));
    const int32_t square_diff = y[i] - 2 * dot;
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    A += 64;
  }

  return argmin;
}

}  // namespace gemv_avx512