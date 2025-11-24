#include "impl/gemv_avx512_t/match.hpp"

#include <x86gprintrin.h>

#include "simde/x86/avx2.h"
#include "simde/x86/avx512.h"

namespace gemv_avx512_t {

// clang-format off
size_t u8_gemv_argmin_36(const uint8_t *A, const uint8_t *x, const int32_t *y,
                         const size_t N, const size_t Nld) {
  const uint8_t *A_ptr = A;
  const int32_t *y_ptr = y;
  size_t i = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  const __m512i zero = _mm512_setzero_si512();

  const size_t unroll_iter = Nld > N ? Nld - STRIDE : N;
  for (; i < unroll_iter; i += STRIDE) {
    const uint8_t *A_blk = A_ptr;

    __m512i A_u8[BN];
    for (size_t k = 0; k < BN; ++k) {
      A_u8[k] = _mm512_load_si512(reinterpret_cast<const __m512i *>(A_blk + k * 64));
    }

    __m512i x_i16 = _mm512_set1_epi16(static_cast<int16_t>(x[0]));

    __m512i A_i16[2 * BN];
    for (size_t k = 0; k < BN; ++k) {
      A_i16[2 * k + 0] = _mm512_unpacklo_epi8(A_u8[k], zero);
      A_i16[2 * k + 1] = _mm512_unpackhi_epi8(A_u8[k], zero);
    }

    __m512i dot_i16[2 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      dot_i16[k] = _mm512_mullo_epi16(A_i16[k], x_i16);
    }

    __m512i sum_i32[4 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      sum_i32[2 * k + 0] = _mm512_unpacklo_epi16(dot_i16[k], zero);
      sum_i32[2 * k + 1] = _mm512_unpackhi_epi16(dot_i16[k], zero);
    }

    for (size_t j = 1; j < 36; ++j) {
      A_blk += Nld;
      for (size_t k = 0; k < BN; ++k) {
        A_u8[k] = _mm512_load_si512(reinterpret_cast<const __m512i *>(A_blk + k * 64));
      }
      x_i16 = _mm512_set1_epi16(static_cast<int16_t>(x[j]));

      for (size_t k = 0; k < BN; ++k) {
        A_i16[2 * k + 0] = _mm512_unpacklo_epi8(A_u8[k], zero);
        A_i16[2 * k + 1] = _mm512_unpackhi_epi8(A_u8[k], zero);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        dot_i16[k] = _mm512_mullo_epi16(A_i16[k], x_i16);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        sum_i32[2 * k + 0] = _mm512_add_epi32(sum_i32[2 * k + 0], _mm512_unpacklo_epi16(dot_i16[k], zero));
        sum_i32[2 * k + 1] = _mm512_add_epi32(sum_i32[2 * k + 1], _mm512_unpackhi_epi16(dot_i16[k], zero));
      }
    }

    __m512i y_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      y_i32[k] = _mm512_load_si512(reinterpret_cast<const __m512i *>(y_ptr + 16 * k));
    }

    __m512i tot_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      tot_i32[k] = _mm512_sub_epi32(y_i32[k], _mm512_slli_epi32(sum_i32[k], 1));
    }

    __m512i min_i32 = tot_i32[0];
    for (size_t k = 1; k < 4 * BN; ++k) {
      min_i32 = _mm512_min_epi32(min_i32, tot_i32[k]);
    }

    int32_t block_min = _mm512_reduce_min_epi32(min_i32);

    if (block_min < min) {
      const __m512i min_vec = _mm512_set1_epi32(block_min);
      size_t block_argmin = 0;
      for (size_t k = 0; k < 4 * BN; ++k) {
        __mmask16 mask = _mm512_cmpeq_epi32_mask(tot_i32[k], min_vec);
        if (mask != 0) {
          block_argmin = k * 16 + _tzcnt_u32(mask);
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

  const __m512i zero = _mm512_setzero_si512();

  const size_t unroll_iter = Nld > N ? Nld - STRIDE : N;
  for (; i < unroll_iter; i += STRIDE) {
    const uint8_t *A_blk = A_ptr;

    __m512i A_u8[BN];
    for (size_t k = 0; k < BN; ++k) {
      A_u8[k] = _mm512_load_si512(reinterpret_cast<const __m512i *>(A_blk + k * 64));
    }

    __m512i x_i16 = _mm512_set1_epi16(static_cast<int16_t>(x[0]));

    __m512i A_i16[2 * BN];
    for (size_t k = 0; k < BN; ++k) {
      A_i16[2 * k + 0] = _mm512_unpacklo_epi8(A_u8[k], zero);
      A_i16[2 * k + 1] = _mm512_unpackhi_epi8(A_u8[k], zero);
    }

    __m512i dot_i16[2 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      dot_i16[k] = _mm512_mullo_epi16(A_i16[k], x_i16);
    }

    __m512i sum_i32[4 * BN];
    for (size_t k = 0; k < 2 * BN; ++k) {
      sum_i32[2 * k + 0] = _mm512_unpacklo_epi16(dot_i16[k], zero);
      sum_i32[2 * k + 1] = _mm512_unpackhi_epi16(dot_i16[k], zero);
    }

    for (size_t j = 1; j < 63; ++j) {
      A_blk += Nld;
      for (size_t k = 0; k < BN; ++k) {
        A_u8[k] = _mm512_load_si512(reinterpret_cast<const __m512i *>(A_blk + k * 64));
      }
      x_i16 = _mm512_set1_epi16(static_cast<int16_t>(x[j]));

      for (size_t k = 0; k < BN; ++k) {
        A_i16[2 * k + 0] = _mm512_unpacklo_epi8(A_u8[k], zero);
        A_i16[2 * k + 1] = _mm512_unpackhi_epi8(A_u8[k], zero);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        dot_i16[k] = _mm512_mullo_epi16(A_i16[k], x_i16);
      }

      for (size_t k = 0; k < 2 * BN; ++k) {
        sum_i32[2 * k + 0] = _mm512_add_epi32(sum_i32[2 * k + 0], _mm512_unpacklo_epi16(dot_i16[k], zero));
        sum_i32[2 * k + 1] = _mm512_add_epi32(sum_i32[2 * k + 1], _mm512_unpackhi_epi16(dot_i16[k], zero));
      }
    }

    __m512i y_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      y_i32[k] = _mm512_load_si512(reinterpret_cast<const __m512i *>(y_ptr + 16 * k));
    }

    __m512i tot_i32[4 * BN];
    for (size_t k = 0; k < 4 * BN; ++k) {
      tot_i32[k] = _mm512_sub_epi32(y_i32[k], _mm512_slli_epi32(sum_i32[k], 1));
    }

    __m512i min_i32 = tot_i32[0];
    for (size_t k = 1; k < 4 * BN; ++k) {
      min_i32 = _mm512_min_epi32(min_i32, tot_i32[k]);
    }

    int32_t block_min = _mm512_reduce_min_epi32(min_i32);

    if (block_min < min) {
      const __m512i min_vec = _mm512_set1_epi32(block_min);
      size_t block_argmin = 0;
      for (size_t k = 0; k < 4 * BN; ++k) {
        __mmask16 mask = _mm512_cmpeq_epi32_mask(tot_i32[k], min_vec);
        if (mask != 0) {
          block_argmin = k * 16 + _tzcnt_u32(mask);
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

}  // namespace gemv_avx512_t