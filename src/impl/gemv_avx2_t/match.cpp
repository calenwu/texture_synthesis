#include "impl/gemv_avx2_t/match.hpp"

#include <x86gprintrin.h>

#include "simde/x86/avx2.h"

namespace gemv_avx2_t {

// clang-format off
size_t u8_gemv_argmin_36(const uint8_t *A, const uint8_t *x, const int32_t *y,
                         const size_t N, const size_t Nld) {
  const uint8_t *A_ptr = A;
  const int32_t *y_ptr = y;
  size_t i = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  const __m256i zero = _mm256_setzero_si256();

  const size_t unroll_iter = Nld > N ? Nld - STRIDE : N;
  for (; i < unroll_iter; i += STRIDE) {
    const uint8_t *A_blk = A_ptr;

    __m256i A_u8[BN];
    for (size_t k = 0; k < BN; ++k) {
      A_u8[k] = _mm256_load_si256(reinterpret_cast<const __m256i *>(A_blk + k * 32));
    }

    __m256i x_i16 = _mm256_set1_epi16(static_cast<int16_t>(x[0]));

    __m256i A_i16[2 * BN];
    for (size_t k = 0; k < BN; ++k) {
      A_i16[2 * k + 0] = _mm256_unpacklo_epi8(A_u8[k], zero);
      A_i16[2 * k + 1] = _mm256_unpackhi_epi8(A_u8[k], zero);
    }

    __m256i dot_i16[2 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      dot_i16[k] = _mm256_mullo_epi16(A_i16[k], x_i16);
    }

    __m256i sum_i32[4 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      sum_i32[2 * k + 0] = _mm256_unpacklo_epi16(dot_i16[k], zero);
      sum_i32[2 * k + 1] = _mm256_unpackhi_epi16(dot_i16[k], zero);
    }

    for (size_t j = 1; j < 36; ++j) {
      A_blk += Nld;
      for (size_t k = 0; k < BN; ++k) {
        A_u8[k] = _mm256_load_si256(reinterpret_cast<const __m256i *>(A_blk + k * 32));
      }
      x_i16 = _mm256_set1_epi16(static_cast<int16_t>(x[j]));

      for (size_t k = 0; k < BN; ++k) {
        A_i16[2 * k + 0] = _mm256_unpacklo_epi8(A_u8[k], zero);
        A_i16[2 * k + 1] = _mm256_unpackhi_epi8(A_u8[k], zero);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        dot_i16[k] = _mm256_mullo_epi16(A_i16[k], x_i16);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        sum_i32[2 * k + 0] = _mm256_add_epi32(sum_i32[2 * k + 0], _mm256_unpacklo_epi16(dot_i16[k], zero));
        sum_i32[2 * k + 1] = _mm256_add_epi32(sum_i32[2 * k + 1], _mm256_unpackhi_epi16(dot_i16[k], zero));
      }
    }
    
    __m256i y_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      y_i32[k] = _mm256_load_si256(reinterpret_cast<const __m256i *>(y_ptr + 8 * k));
    }

    __m256i tot_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      tot_i32[k] = _mm256_sub_epi32(y_i32[k], _mm256_slli_epi32(sum_i32[k], 1));
    }
    
    __m256i min_i32 = tot_i32[0];
    for (size_t k = 1; k < 4 * BN; ++k) {
      min_i32 = _mm256_min_epi32(min_i32, tot_i32[k]);
    }

    __m256i t1 = _mm256_permute2x128_si256(min_i32, min_i32, 1);
    min_i32 = _mm256_min_epi32(min_i32, t1);
    t1 = _mm256_shuffle_epi32(min_i32, _MM_SHUFFLE(1, 0, 3, 2)); 
    min_i32 = _mm256_min_epi32(min_i32, t1);
    t1 = _mm256_shuffle_epi32(min_i32, _MM_SHUFFLE(2, 3, 0, 1));
    min_i32 = _mm256_min_epi32(min_i32, t1);
    int32_t block_min = _mm256_extract_epi32(min_i32, 0);

    if (block_min < min) {
      __m256i min_vec = _mm256_set1_epi32(block_min);
      size_t block_argmin = 0;
      for (size_t k = 0; k < 4 * BN; ++k) {
        __mmask8 mask = _mm256_cmpeq_epi32_mask(tot_i32[k], min_vec);
        if (mask != 0) {
          block_argmin = k * 8 + _tzcnt_u32(mask);
          break;
        }
      }

      min = block_min;
      argmin = i + unshuffle[block_argmin];
    }

    A_ptr += STRIDE;
    y_ptr += STRIDE;
  }

  A_ptr = A + i;
  y_ptr = y + i;
  for (size_t j = 0; i + j < N; ++j) {
    const uint8_t *A_blk = A_ptr + j;
    int32_t dot = 0;

    for (size_t k = 0; k < 36; ++k) {
      dot += static_cast<int32_t>(A_blk[k * Nld]) * static_cast<int32_t>(x[k]);
    }

    const int32_t square_diff = y_ptr[shuffle[j]] - 2 * dot;
    if (square_diff < min) {
      min = square_diff;
      argmin = i + j;
    }
  }

  return argmin;
}

size_t u8_gemv_argmin_63(const uint8_t *A, const uint8_t *x, const int32_t *y,
                         const size_t N, const size_t Nld) {
  const uint8_t *A_ptr = A;
  const int32_t *y_ptr = y;
  size_t i = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  const __m256i zero = _mm256_setzero_si256();

  const size_t unroll_iter = Nld > N ? Nld - STRIDE : N;
  for (; i < unroll_iter; i += STRIDE) {
    const uint8_t *A_blk = A_ptr;

    __m256i A_u8[BN];
    for (size_t k = 0; k < BN; ++k) {
      A_u8[k] = _mm256_load_si256(reinterpret_cast<const __m256i *>(A_blk + k * 32));
    }

    __m256i x_i16 = _mm256_set1_epi16(static_cast<int16_t>(x[0]));

    __m256i A_i16[2 * BN];
    for (size_t k = 0; k < BN; ++k) {
      A_i16[2 * k + 0] = _mm256_unpacklo_epi8(A_u8[k], zero);
      A_i16[2 * k + 1] = _mm256_unpackhi_epi8(A_u8[k], zero);
    }

    __m256i dot_i16[2 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      dot_i16[k] = _mm256_mullo_epi16(A_i16[k], x_i16);
    }

    __m256i sum_i32[4 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      sum_i32[2 * k + 0] = _mm256_unpacklo_epi16(dot_i16[k], zero);
      sum_i32[2 * k + 1] = _mm256_unpackhi_epi16(dot_i16[k], zero);
    }

    for (size_t j = 1; j < 63; ++j) {
      A_blk += Nld;
      for (size_t k = 0; k < BN; ++k) {
        A_u8[k] = _mm256_load_si256(reinterpret_cast<const __m256i *>(A_blk + k * 32));
      }
      x_i16 = _mm256_set1_epi16(static_cast<int16_t>(x[j]));

      for (size_t k = 0; k < BN; ++k) {
        A_i16[2 * k + 0] = _mm256_unpacklo_epi8(A_u8[k], zero);
        A_i16[2 * k + 1] = _mm256_unpackhi_epi8(A_u8[k], zero);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        dot_i16[k] = _mm256_mullo_epi16(A_i16[k], x_i16);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        sum_i32[2 * k + 0] = _mm256_add_epi32(sum_i32[2 * k + 0], _mm256_unpacklo_epi16(dot_i16[k], zero));
        sum_i32[2 * k + 1] = _mm256_add_epi32(sum_i32[2 * k + 1], _mm256_unpackhi_epi16(dot_i16[k], zero));
      }
    }
    
    __m256i y_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      y_i32[k] = _mm256_load_si256(reinterpret_cast<const __m256i *>(y_ptr + 8 * k));
    }

    __m256i tot_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      tot_i32[k] = _mm256_sub_epi32(y_i32[k], _mm256_slli_epi32(sum_i32[k], 1));
    }
    
    __m256i min_i32 = tot_i32[0];
    for (size_t k = 1; k < 4 * BN; ++k) {
      min_i32 = _mm256_min_epi32(min_i32, tot_i32[k]);
    }
    
    __m256i t1 = _mm256_permute2x128_si256(min_i32, min_i32, 1);
    min_i32 = _mm256_min_epi32(min_i32, t1);
    t1 = _mm256_shuffle_epi32(min_i32, _MM_SHUFFLE(1, 0, 3, 2)); 
    min_i32 = _mm256_min_epi32(min_i32, t1);
    t1 = _mm256_shuffle_epi32(min_i32, _MM_SHUFFLE(2, 3, 0, 1));
    min_i32 = _mm256_min_epi32(min_i32, t1);
    int32_t block_min = _mm256_extract_epi32(min_i32, 0);

    if (block_min < min) {
      __m256i min_vec = _mm256_set1_epi32(block_min);
      size_t block_argmin = 0;
      for (size_t k = 0; k < 4 * BN; ++k) {
        __mmask8 mask = _mm256_cmpeq_epi32_mask(tot_i32[k], min_vec);
        if (mask != 0) {
          block_argmin = k * 8 + _tzcnt_u32(mask);
          break;
        }
      }

      min = block_min;
      argmin = i + unshuffle[block_argmin];
    }

    A_ptr += STRIDE;
    y_ptr += STRIDE;
  }

  A_ptr = A + i;
  y_ptr = y + i;
  for (size_t j = 0; i + j < N; ++j) {
    const uint8_t *A_blk = A_ptr + j;
    int32_t dot = 0;

    for (size_t k = 0; k < 63; ++k) {
      dot += static_cast<int32_t>(A_blk[k * Nld]) * static_cast<int32_t>(x[k]);
    }

    const int32_t square_diff = y_ptr[shuffle[j]] - 2 * dot;
    if (square_diff < min) {
      min = square_diff;
      argmin = i + j;
    }
  }

  return argmin;
}
// clang-format on

}  // namespace gemv_avx2_t