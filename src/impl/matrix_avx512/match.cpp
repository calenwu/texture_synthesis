#include "impl/matrix_avx512/match.hpp"

#include "simde/x86/avx2.h"
#include "simde/x86/avx512.h"

namespace matrix_avx512 {

size_t u8_pd_argmin_36(const uint8_t *A, const size_t N) {
  size_t argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();
  const __m256i zero = _mm256_setzero_si256();

  // If A[63] == x[63] = 0, we can pretend to work on 64 elements.
  matrix::n_vec.data[63] = 0;

  const __m256i xu8_0 = _mm256_load_si256(
      reinterpret_cast<const __m256i *>(&matrix::n_vec.data[0]));  //  0-31
  const uint8_t x32 = static_cast<int32_t>(matrix::n_vec.data[32]);
  const uint8_t x33 = static_cast<int32_t>(matrix::n_vec.data[33]);
  const uint8_t x34 = static_cast<int32_t>(matrix::n_vec.data[34]);
  const uint8_t x35 = static_cast<int32_t>(matrix::n_vec.data[35]);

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

    // Compute abs to again do zero-extend trick and unpack
    const __m256i di16_0 = _mm256_abs_epi16(_mm256_sub_epi16(Ai16_0, xi16_0));
    const __m256i di16_1 = _mm256_abs_epi16(_mm256_sub_epi16(Ai16_1, xi16_1));

    const __m256i di32_0 =
        _mm256_unpacklo_epi16(di16_0, zero);  // 0,4,8...28 (8)
    const __m256i di32_1 =
        _mm256_unpackhi_epi16(di16_0, zero);  // 1,5,9...29 (8)
    const __m256i di32_2 =
        _mm256_unpacklo_epi16(di16_1, zero);  // 2,6,10...30 (8)
    const __m256i di32_3 =
        _mm256_unpackhi_epi16(di16_1, zero);  // 3,7,11...31 (8)

    // Square the differences
    const __m256i si32_0 = _mm256_mullo_epi32(di32_0, di32_0);
    const __m256i si32_1 = _mm256_mullo_epi32(di32_1, di32_1);
    const __m256i si32_2 = _mm256_mullo_epi32(di32_2, di32_2);
    const __m256i si32_3 = _mm256_mullo_epi32(di32_3, di32_3);

    // Tree-style sum
    const __m256i sum01 = _mm256_add_epi32(si32_0, si32_1);
    const __m256i sum23 = _mm256_add_epi32(si32_2, si32_3);
    const __m256i sum = _mm256_add_epi32(sum01, sum23);

    // 8-way sum reduction
    const __m128i lo = _mm256_castsi256_si128(sum);       // [3,2,1,0]
    const __m128i hi = _mm256_extracti128_si256(sum, 1);  // [7,6,5,4]
    const __m128i sum128 = _mm_add_epi32(lo, hi);  // [3+7, 2+6, 1+5, 0+4]
    const __m128i shuf1 = _mm_shuffle_epi32(sum128, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128i sum64 =
        _mm_add_epi32(sum128, shuf1);  // [3+7+1+5, 2+6+0+4, 3+7+1+5, 2+6+0+4]
    const __m128i shuf2 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    const __m128i sum32 =
        _mm_add_epi32(sum64, shuf2);  // [3+7+1+5+2+6+0+4, ...]
    int32_t square_diff = _mm_cvtsi128_si32(sum32);

    const int32_t diff32 = A32 - x32, diff33 = A33 - x33;
    const int32_t diff34 = A34 - x34, diff35 = A35 - x35;
    const int32_t sq32 = diff32 * diff32;
    const int32_t sq33 = diff33 * diff33;
    const int32_t sq34 = diff34 * diff34;
    const int32_t sq35 = diff35 * diff35;
    square_diff += sq32 + sq33 + sq34 + sq35;

    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    A += 64;
  }

  return argmin;
}

size_t u8_pd_argmin_63(const uint8_t *A, const size_t N) {
  size_t argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();
  const __m512i zero = _mm512_setzero_si512();

  // If A[63] == x[63] = 0, we can pretend to work on 64 elements.
  matrix::n_vec.data[63] = 0;

  const __m512i xu8 = _mm512_load_si512(
      reinterpret_cast<const __m512i *>(matrix::n_vec.data));  //  0-63

  // implicitly zero-extend by unpacking 0
  const __m512i xi16_0 = _mm512_unpacklo_epi8(xu8, zero);  // 0,2,4...62 (32)
  const __m512i xi16_1 = _mm512_unpackhi_epi8(xu8, zero);  // 1,3,5...63 (32)

  for (size_t i = 0; i < N; ++i) {
    const __m512i Au8 =
        _mm512_load_si512(reinterpret_cast<const __m512i *>(A));  //  0-63

    const __m512i Ai16_0 = _mm512_unpacklo_epi8(Au8, zero);  // 0,2,4...62 (32)
    const __m512i Ai16_1 = _mm512_unpackhi_epi8(Au8, zero);  // 1,3,5...63 (32)

    // Compute abs to again do zero-extend trick and unpack
    const __m512i di16_0 = _mm512_abs_epi16(_mm512_sub_epi16(Ai16_0, xi16_0));
    const __m512i di16_1 = _mm512_abs_epi16(_mm512_sub_epi16(Ai16_1, xi16_1));

    const __m512i di32_0 =
        _mm512_unpacklo_epi16(di16_0, zero);  // 0,4,8....60 (16)
    const __m512i di32_1 =
        _mm512_unpackhi_epi16(di16_0, zero);  // 1,5,9....61 (16)
    const __m512i di32_2 =
        _mm512_unpacklo_epi16(di16_1, zero);  // 2,6,10...62 (16)
    const __m512i di32_3 =
        _mm512_unpackhi_epi16(di16_1, zero);  // 3,7,11...63 (16)

    // Square the differences
    const __m512i si32_0 = _mm512_mullo_epi32(di32_0, di32_0);
    const __m512i si32_1 = _mm512_mullo_epi32(di32_1, di32_1);
    const __m512i si32_2 = _mm512_mullo_epi32(di32_2, di32_2);
    const __m512i si32_3 = _mm512_mullo_epi32(di32_3, di32_3);

    // Tree-style sum
    const __m512i sum01 = _mm512_add_epi32(si32_0, si32_1);
    const __m512i sum23 = _mm512_add_epi32(si32_2, si32_3);
    const __m512i sum = _mm512_add_epi32(sum01, sum23);

    const int32_t square_diff =
        static_cast<int32_t>(_mm512_reduce_add_epi32(sum));
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    A += 64;
  }

  return argmin;
}

}  // namespace matrix_avx512