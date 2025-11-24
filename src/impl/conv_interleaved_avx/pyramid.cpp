#include "impl/baseline/pyramid.hpp"

#include "allocator.hpp"
#include "logger.hpp"

#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx.h>
#include <simde/x86/avx512.h>
#include <simde/x86/fma.h>
#include <simde/x86/sse3.h>

#define __AVX512F

namespace conv_interleaved_avx {

static inline double add_conv2d_row_wrap(const double* row_ptr, int j0, int c,
                                         const double kernel_row[5],
                                         size_t input_w) {
  double sum = 0.0;
  for (int k = -2; k <= 2; ++k) {
    sum += row_ptr[WRAP(j0 + k, input_w) * 3 + c] * kernel_row[k + 2];
  }
  return sum;
}

static inline double reduce256_pd(simde__m256d v) {
  simde__m128d lo = simde_mm256_castpd256_pd128(v);
  simde__m128d hi = simde_mm256_extractf128_pd(v, 1);
  simde__m128d x = simde_mm_add_pd(lo, hi);
  x = simde_mm_hadd_pd(x, x);
  return simde_mm_cvtsd_f64(x);
}

static inline double reduce512_pd(simde__m512d v) {
  simde__m256d lo = simde_mm512_castpd512_pd256(v);
  simde__m256d hi = simde_mm512_extractf64x4_pd(v, 1);
  return reduce256_pd(simde_mm256_add_pd(lo, hi));
}

void conv2d(const data::texture_double* input, data::texture_double* output) {
  log_event(Event::CONV, EventType::START);
  const __mmask8 mR0 = 0b01001001;           // 0,3,6
  const __mmask8 mR1 = 0b00010010;           // 1,4
  const __mmask8 mG0 = 0b10010010;           // 1,4,7
  const __mmask8 mG1 = 0b00100100;           // 2,5
  const __mmask8 mB0 = 0b00100100;           // 2,5
  const __mmask8 mB1 = 0b01001001;           // 0,3,6
  const __mmask8 insert_mask2 = 0b00011000;  // bit 3 and 4 set
  const __mmask8 insert_mask3 = 0b00011100;  // bit 3 and 4 set
  static const simde__m512i perm34 =
      simde_mm512_set_epi64(-1, -1, -1, 1, 0, -1, -1, -1);
  static const simde__m512i perm234 =
      simde_mm512_set_epi64(-1, -1, -1, 2, 1, 0, -1, -1);
  simde__m512d k512[5];

  for (int r = 0; r < 5; ++r) {
    k512[r] = simde_mm512_set_pd(
        0.0, 0.0, 0.0, baseline::kernel[r][4], baseline::kernel[r][3],
        baseline::kernel[r][2], baseline::kernel[r][1], baseline::kernel[r][0]);
  }

  const size_t input_w = input->w;
  const size_t in_w = input->w * 3;
  const size_t input_h = input->h;
  const int output_w = (int)output->w;
  const int output_h = (int)output->h;
  const double* in = input->data;

  // Interior region: no wrap required
  for (int i1 = 1; i1 < output_h - 1; ++i1) {
    int i0 = i1 * 2;
    const double* row_ptrs[5] = {
        in + (i0 - 2) * in_w, in + (i0 - 1) * in_w, in + (i0 + 0) * in_w,
        in + (i0 + 1) * in_w, in + (i0 + 2) * in_w,
    };
    for (int j1 = 1; j1 < output_w - 1; ++j1) {
      int j0 = j1 * 2;
      simde__m512d accR = simde_mm512_setzero_pd();
      simde__m512d accG = simde_mm512_setzero_pd();
      simde__m512d accB = simde_mm512_setzero_pd();
      for (int kr = 0; kr < 5; ++kr) {
        const double* rp = row_ptrs[kr];
        const double* base = rp + (j0 - 2) * 3;  // first double we need
        simde__m512d v0 = simde_mm512_loadu_pd(base);
        simde__m512d v1 = simde_mm512_loadu_pd(base + 8);

        simde__m512d r0 = simde_mm512_maskz_compress_pd(mR0, v0);  // R-2 R-1 R0
        simde__m512d r1 = simde_mm512_maskz_compress_pd(mR1, v1);  // R+1 R+2
        simde__m512d r1_shifted = simde_mm512_permutexvar_pd(perm34, r1);
        r0 = simde_mm512_mask_blend_pd(insert_mask2, r0, r1_shifted);

        simde__m512d g0 = simde_mm512_maskz_compress_pd(mG0, v0);
        simde__m512d g1 = simde_mm512_maskz_compress_pd(mG1, v1);
        simde__m512d g1_shifted = simde_mm512_permutexvar_pd(perm34, g1);
        g0 = simde_mm512_mask_blend_pd(insert_mask2, g0, g1_shifted);

        simde__m512d b0 = simde_mm512_maskz_compress_pd(mB0, v0);
        simde__m512d b1 = simde_mm512_maskz_compress_pd(mB1, v1);
        simde__m512d b1_shifted = simde_mm512_permutexvar_pd(perm234, b1);
        b0 = simde_mm512_mask_blend_pd(insert_mask3, b0, b1_shifted);

        // 3. FMA with the kernel row that is current in the outer loop
        accR = simde_mm512_fmadd_pd(r0, k512[kr], accR);
        accG = simde_mm512_fmadd_pd(g0, k512[kr], accG);
        accB = simde_mm512_fmadd_pd(b0, k512[kr], accB);
      }
      GET(output, j1, i1, 0) = reduce512_pd(accR);
      GET(output, j1, i1, 1) = reduce512_pd(accG);
      GET(output, j1, i1, 2) = reduce512_pd(accB);
    }
  }

  // Top border row i1 = 0
  if (input_h >= 1) {
    int i0 = 0, i1 = 0;
    for (int j0 = 0; j0 < (int)input_w; j0 += 2) {
      int j1 = j0 / 2;
      for (int c = 0; c < 3; ++c) {
        double temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&in[rr * input_w * 3], j0, c,
                                      baseline::kernel[kr], input_w);
        }
        GET(output, j1, i1, c) = temp;
      }
    }
  }

  // Bottom border row i1 = out_h - 1
  if (input_h >= 3) {
    int i0 = input_h - 2, i1 = i0 / 2;
    for (int j0 = 0; j0 < (int)input_w; j0 += 2) {
      int j1 = j0 / 2;
      for (int c = 0; c < 3; ++c) {
        double temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&in[rr * input_w * 3], j0, c,
                                      baseline::kernel[kr], input_w);
        }
        GET(output, j1, i1, c) = temp;
      }
    }
  }

  // Left and right borders for interior rows
  for (int i0 = 2; i0 + 2 < (int)input_h; i0 += 2) {
    int i1 = i0 / 2;
    for (int c = 0; c < 3; ++c) {
      // Left border j0 = 0
      {
        int j0 = 0, j1 = 0;
        double temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&in[rr * input_w * 3], j0, c,
                                      baseline::kernel[kr], input_w);
        }
        GET(output, j1, i1, c) = temp;
      }
      // Right border j0 = input_w - 2
      {
        int j0 = input_w - 2, j1 = j0 / 2;
        double temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&in[rr * input_w * 3], j0, c,
                                      baseline::kernel[kr], input_w);
        }
        GET(output, j1, i1, c) = temp;
      }
    }
  }

  log_event(Event::CONV, EventType::END);
}

data::texture_uint8* gauss_pyramid(const data::texture_uint8* input,
                                   const size_t n_layers) {
  log_event(Event::PYRAMID, EventType::START);
  data::texture_uint8* pyramid =
      allocator::alloc<data::texture_uint8>(n_layers);
  std::memcpy(pyramid, input, sizeof(data::texture_uint8));

  // Need heap allocs to avoid stack overflow
  data::texture_double curr = {
      .data = allocator::alloc<double>(3 * input->h * input->w),
      .h = input->h,
      .w = input->w,
  };
  data::texture_double next = {
      .data = allocator::alloc<double>(3 * input->h * input->w)};

  for (size_t i = 0; i < 3 * input->h * input->w; i++) {
    curr.data[i] = (double)input->data[i];
  }

  for (size_t i = 1; i < n_layers; i++) {
    next.h = curr.h / 2;
    next.w = curr.w / 2;

    conv2d(&curr, &next);

    pyramid[i] = {
        .data = allocator::alloc<uint8_t>(3 * next.h * next.w),
        .h = next.h,
        .w = next.w,
    };

    for (size_t j = 0; j < 3 * next.h * next.w; j++) {
      pyramid[i].data[j] = (uint8_t)next.data[j];
    }

    std::swap(curr.data, next.data);
    curr.h = next.h;
    curr.w = next.w;
  }

  std::free(curr.data);
  std::free(next.data);
  log_event(Event::PYRAMID, EventType::END);
  return pyramid;
}

}  // namespace conv_interleaved_avx