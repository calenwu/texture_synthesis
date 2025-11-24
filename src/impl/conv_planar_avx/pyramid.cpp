#include "impl/baseline/pyramid.hpp"

#include "allocator.hpp"
#include "logger.hpp"

#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx.h>
#include <simde/x86/avx512.h>
#include <simde/x86/fma.h>
#include <simde/x86/sse3.h>

#define __AVX512F
#define ALIGNR_PD(hi, lo, imm)                                     \
  _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(hi), \
                                          _mm512_castpd_si512(lo), (imm)))

namespace conv_planar_avx {

// Helper for non-AVX convolution: sum one kernel row
static inline double add_conv2d_row_wrap(const double* row_ptr, int j0, int c,
                                         const double kernel_row[5],
                                         size_t input_w) {
  double sum = 0.0;
  for (int k = -2; k <= 2; ++k) {
    sum += row_ptr[WRAP(j0 + k, input_w) * 3 + c] * kernel_row[k + 2];
  }
  return sum;
}

static inline double add_conv2d_row_nowrap(const double* row_ptr, int j0, int c,
                                           const double kernel_row[5],
                                           size_t input_w) {
  double sum = 0.0;
  for (int k = -2; k <= 2; ++k) {
    sum += row_ptr[(j0 + k) * 3 + c] * kernel_row[k + 2];
  }
  return sum;
}

static inline double add_conv2d_row_wrap_planar(const double* row_ptr, int j0,
                                                const double kernel_row[5],
                                                size_t input_w) {
  double sum = 0.0;
  for (int k = -2; k <= 2; ++k) {
    sum += row_ptr[WRAP(j0 + k, input_w)] * kernel_row[k + 2];
  }
  return sum;
}

static inline double hsum4_pd(__m256d v) {
  /* step 1: add the two 128-bit halves */
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d sum128 = _mm_add_pd(lo, hi);  // [a0+a2 , a1+a3]
  /* step 2: add the two remaining doubles */
  __m128d swapped = _mm_unpackhi_pd(sum128, sum128);  // [a1+a3, a1+a3]
  __m128d sum64 = _mm_add_sd(sum128, swapped);        // [total ,  ... ]
  return _mm_cvtsd_f64(sum64);                        // scalar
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

static void conv2d_planar_avx_helper(const double* in, double* out, size_t in_h,
                                     size_t in_w, size_t out_h, size_t out_w,
                                     const simde__m256d kernel_vecs[5],
                                     const double kernel_fifths[5], int c) {
  alignas(64) static const int64_t fifth_offs[8] = {2, 4, 6, 8, 10, 12, 14, 16};
  const simde__m512i v_offs = simde_mm512_load_si512(fifth_offs);
  simde__m512d k512[5];
  simde__m512d k5_vec[5];
  for (int r = 0; r < 5; ++r) {
    k512[r] = simde_mm512_broadcast_f64x4(kernel_vecs[r]);
    k5_vec[r] = simde_mm512_set1_pd(kernel_fifths[r]);
  }
  // Interior region (no wrapping required)
  for (size_t i1 = 1; i1 < out_h - 1; ++i1) {
    size_t i0 = 2 * i1;
    const double* row_ptrs[5] = {
        in + (i0 - 2) * in_w, in + (i0 - 1) * in_w, in + (i0)*in_w,
        in + (i0 + 1) * in_w, in + (i0 + 2) * in_w,
    };
    size_t j1 = 1;
    for (; j1 + 7 < out_w; j1 += 8) {
      const std::size_t j0b = 2 * j1;
      const simde__m512i idx =
          simde_mm512_add_epi64(v_offs, simde_mm512_set1_epi64((int64_t)j0b));
      simde__m512d acc02 = simde_mm512_setzero_pd();
      simde__m512d acc13 = simde_mm512_setzero_pd();
      simde__m512d acc46 = simde_mm512_setzero_pd();
      simde__m512d acc57 = simde_mm512_setzero_pd();
      simde__m512d f_vec = simde_mm512_setzero_pd();

      for (int kr = 0; kr < 5; ++kr) {
        const double* rp = row_ptrs[kr];
        simde__m512d v0 = simde_mm512_loadu_pd(rp + j0b - 2);
        simde__m512d v1 = simde_mm512_loadu_pd(rp + j0b + 6);
        simde__m512d v2 = simde_mm512_loadu_pd(rp + j0b + 14);
        simde__m512d v5 = simde_mm512_i64gather_pd(idx, rp, 8);

        acc02 = simde_mm512_fmadd_pd(v0, k512[kr], acc02);
        acc13 = simde_mm512_fmadd_pd(ALIGNR_PD(v1, v0, 2), k512[kr], acc13);
        acc46 = simde_mm512_fmadd_pd(v1, k512[kr], acc46);
        acc57 = simde_mm512_fmadd_pd(ALIGNR_PD(v2, v1, 2), k512[kr], acc57);
        f_vec = simde_mm512_fmadd_pd(v5, k5_vec[kr], f_vec);
      }

      simde__m512d sums =
          simde_mm512_set_pd(hsum4_pd(simde_mm512_extractf64x4_pd(acc57, 1)),
                             hsum4_pd(simde_mm512_extractf64x4_pd(acc46, 1)),
                             hsum4_pd(simde_mm512_castpd512_pd256(acc57)),
                             hsum4_pd(simde_mm512_castpd512_pd256(acc46)),
                             hsum4_pd(simde_mm512_extractf64x4_pd(acc13, 1)),
                             hsum4_pd(simde_mm512_extractf64x4_pd(acc02, 1)),
                             hsum4_pd(simde_mm512_castpd512_pd256(acc13)),
                             hsum4_pd(simde_mm512_castpd512_pd256(acc02)));

      sums = simde_mm512_add_pd(sums, f_vec);
      simde_mm512_storeu_pd(out + (i1 * out_w + j1), sums);
    }

    for (; j1 < out_w - 1; ++j1) {
      size_t j0 = 2 * j1;
      simde__m256d acc = simde_mm256_setzero_pd();
      double fifth_sum = 0.0;
      // Unrolled 5-row FMA loop
      for (int kr = 0; kr < 5; ++kr) {
        simde__m256d iv = simde_mm256_loadu_pd(row_ptrs[kr] + j0 - 2);
        acc = simde_mm256_fmadd_pd(iv, kernel_vecs[kr], acc);
        fifth_sum += row_ptrs[kr][j0 + 2] * kernel_fifths[kr];
      }
      // horizontal sum of acc vector
      simde__m128d lo = simde_mm256_castpd256_pd128(acc);
      simde__m128d hi = simde_mm256_extractf128_pd(acc, 1);
      simde__m128d sum2 = simde_mm_add_pd(lo, hi);
      sum2 = simde_mm_hadd_pd(sum2, sum2);
      double vecsum = simde_mm_cvtsd_f64(sum2);
      out[i1 * out_w + j1] = vecsum + fifth_sum;
    }
  }

  // Top border row i1 = 0
  if (in_h >= 1) {
    for (int x = 0; x < (int)out_w; ++x) {
      int j0 = x * 2;
      double temp = 0.0;
      for (int kr = 0; kr < 5; ++kr) {
        int row = kr - 2;
        size_t rr = WRAP(row, in_h);
        temp += add_conv2d_row_wrap_planar(&in[rr * in_w], j0,
                                           baseline::kernel[kr], in_w);
      }
      out[x] = temp;
    }
  }

  // Bottom border row i1 = out_h - 1
  if (in_h >= 3) {
    int i1 = out_h - 1;
    int i0 = i1 * 2;
    for (int x = 0; x < (int)out_w; ++x) {
      int j0 = x * 2;
      double temp = 0.0;
      for (int kr = 0; kr < 5; ++kr) {
        int row = i0 + kr - 2;
        size_t rr = WRAP(row, in_h);
        temp += add_conv2d_row_wrap_planar(&in[rr * in_w], j0,
                                           baseline::kernel[kr], in_w);
      }
      out[i1 * out_w + x] = temp;
    }
  }

  // Left and right borders for interior rows
  for (int i0 = 2; i0 + 2 < (int)in_h; i0 += 2) {
    int i1 = i0 / 2;
    // Left border j0 = 0
    {
      int j0 = 0, j1 = 0;
      double temp = 0.0;
      for (int kr = 0; kr < 5; ++kr) {
        int row = i0 + kr - 2;
        size_t rr = WRAP(row, in_h);
        temp += add_conv2d_row_wrap_planar(&in[rr * in_w], j0,
                                           baseline::kernel[kr], in_w);
      }
      out[i1 * out_w + j1] = temp;
    }
    // Right border j0 = input_w - 2
    {
      int j0 = in_w - 2, j1 = j0 / 2;
      double temp = 0.0;
      for (int kr = 0; kr < 5; ++kr) {
        int row = i0 + kr - 2;
        size_t rr = WRAP(row, in_h);
        temp += add_conv2d_row_wrap_planar(&in[rr * in_w], j0,
                                           baseline::kernel[kr], in_w);
      }
      out[i1 * out_w + j1] = temp;
    }
  }

  // AVX version
  // // Top row
  // if (out_h > 0) {
  //   size_t i1 = 0, i0 = 0;
  //   for (size_t j1 = 0; j1 < out_w; ++j1) {
  //     size_t j0 = 2 * j1;
  //     simde__m256d acc = simde_mm256_setzero_pd();
  //     double fifth_sum = 0.0;
  //     for (int kr = 0; kr < 5; ++kr) {
  //       int row = (int)i0 + kr - 2;
  //       size_t rr = WRAP(row, in_h);
  //       const double* row_ptr = in + rr * in_w;
  //       int cm2 = WRAP((int)j0 - 2, in_w);
  //       int cm1 = WRAP((int)j0 - 1, in_w);
  //       int cp1 = WRAP((int)j0 + 1, in_w);
  //       int cp2 = WRAP((int)j0 + 2, in_w);
  //       double chunk[4] = {row_ptr[cm2], row_ptr[cm1], row_ptr[j0],
  //       row_ptr[cp1]}; simde__m256d iv = simde_mm256_loadu_pd(chunk); acc =
  //       simde_mm256_fmadd_pd(iv, kernel_vecs[kr], acc); fifth_sum +=
  //       row_ptr[cp2] * kernel_fifths[kr];
  //     }
  //     simde__m128d lo_b = simde_mm256_castpd256_pd128(acc);
  //     simde__m128d hi_b = simde_mm256_extractf128_pd(acc, 1);
  //     simde__m128d sum2_b = simde_mm_add_pd(lo_b, hi_b);
  //     sum2_b = simde_mm_hadd_pd(sum2_b, sum2_b);
  //     double vecsum_b = simde_mm_cvtsd_f64(sum2_b);
  //     out[i1 * out_w + j1] = vecsum_b + fifth_sum;
  //   }
  // }
  // // Bottom row
  // if (out_h > 1) {
  //   size_t i1 = out_h - 1, i0 = 2 * i1;
  //   for (size_t j1 = 0; j1 < out_w; ++j1) {
  //     size_t j0 = 2 * j1;
  //     simde__m256d acc = simde_mm256_setzero_pd();
  //     double fifth_sum = 0.0;
  //     for (int kr = 0; kr < 5; ++kr) {
  //       int row = (int)i0 + kr - 2;
  //       size_t rr = WRAP(row, in_h);
  //       const double* row_ptr = in + rr * in_w;
  //       int cm2 = WRAP((int)j0 - 2, in_w);
  //       int cm1 = WRAP((int)j0 - 1, in_w);
  //       int cp1 = WRAP((int)j0 + 1, in_w);
  //       int cp2 = WRAP((int)j0 + 2, in_w);
  //       double chunk[4] = {row_ptr[cm2], row_ptr[cm1], row_ptr[j0],
  //       row_ptr[cp1]}; simde__m256d iv = simde_mm256_loadu_pd(chunk); acc =
  //       simde_mm256_fmadd_pd(iv, kernel_vecs[kr], acc); fifth_sum +=
  //       row_ptr[cp2] * kernel_fifths[kr];
  //     }
  //     simde__m128d lo_b = simde_mm256_castpd256_pd128(acc);
  //     simde__m128d hi_b = simde_mm256_extractf128_pd(acc, 1);
  //     simde__m128d sum2_b = simde_mm_add_pd(lo_b, hi_b);
  //     sum2_b = simde_mm_hadd_pd(sum2_b, sum2_b);
  //     double vecsum_b = simde_mm_cvtsd_f64(sum2_b);
  //     out[i1 * out_w + j1] = vecsum_b + fifth_sum;
  //   }
  // }
  // // Left and right columns
  // for (size_t i1 = 1; i1 + 1 < out_h; ++i1) {
  //   size_t i0 = 2 * i1;
  //   for (size_t side = 0; side < 2; ++side) {
  //     size_t j1 = side == 0 ? 0 : out_w - 1;
  //     size_t j0 = 2 * j1;
  //     simde__m256d acc = simde_mm256_setzero_pd();
  //     double fifth_sum = 0.0;
  //     for (int kr = 0; kr < 5; ++kr) {
  //       int row = (int)i0 + kr - 2;
  //       size_t rr = WRAP(row, in_h);
  //       const double* row_ptr = in + rr * in_w;
  //       int cm2 = WRAP((int)j0 - 2, in_w);
  //       int cm1 = WRAP((int)j0 - 1, in_w);
  //       int cp1 = WRAP((int)j0 + 1, in_w);
  //       int cp2 = WRAP((int)j0 + 2, in_w);
  //       double chunk[4] = {row_ptr[cm2], row_ptr[cm1], row_ptr[j0],
  //       row_ptr[cp1]}; simde__m256d iv = simde_mm256_loadu_pd(chunk); acc =
  //       simde_mm256_fmadd_pd(iv, kernel_vecs[kr], acc); fifth_sum +=
  //       row_ptr[cp2] * kernel_fifths[kr];
  //     }
  //     simde__m128d lo_b = simde_mm256_castpd256_pd128(acc);
  //     simde__m128d hi_b = simde_mm256_extractf128_pd(acc, 1);
  //     simde__m128d sum2_b = simde_mm_add_pd(lo_b, hi_b);
  //     sum2_b = simde_mm_hadd_pd(sum2_b, sum2_b);
  //     double vecsum_b = simde_mm_cvtsd_f64(sum2_b);
  //     out[i1 * out_w + j1] = vecsum_b + fifth_sum;
  //   }
  // }
}

void conv2d(const data::texture_double* input, data::texture_double* output) {
  log_event(Event::CONV, EventType::START);
  size_t in_h = input->h;
  size_t in_w = input->w;
  size_t out_h = output->h;
  size_t out_w = output->w;
  // precompute kernel vectors and fifth elements once
  simde__m256d kernel_vecs[5];
  double kernel_fifths[5];
  for (int r = 0; r < 5; ++r) {
    kernel_vecs[r] = simde_mm256_loadu_pd(&baseline::kernel[r][0]);
    kernel_fifths[r] = baseline::kernel[r][4];
  }
  // allocate planar buffers for each channel
  double* in0 = allocator::alloc<double>(in_h * in_w);
  double* in1 = allocator::alloc<double>(in_h * in_w);
  double* in2 = allocator::alloc<double>(in_h * in_w);
  for (size_t idx = 0; idx < in_h * in_w; ++idx) {
    in0[idx] = input->data[idx * 3 + 0];
    in1[idx] = input->data[idx * 3 + 1];
    in2[idx] = input->data[idx * 3 + 2];
  }
  double* out0 = allocator::alloc<double>(out_h * out_w);
  double* out1 = allocator::alloc<double>(out_h * out_w);
  double* out2 = allocator::alloc<double>(out_h * out_w);

  conv2d_planar_avx_helper(in0, out0, in_h, in_w, out_h, out_w, kernel_vecs,
                           kernel_fifths, 0);
  conv2d_planar_avx_helper(in1, out1, in_h, in_w, out_h, out_w, kernel_vecs,
                           kernel_fifths, 1);
  conv2d_planar_avx_helper(in2, out2, in_h, in_w, out_h, out_w, kernel_vecs,
                           kernel_fifths, 2);
  // write back interleaved
  for (size_t idx = 0; idx < out_h * out_w; ++idx) {
    output->data[idx * 3 + 0] = out0[idx];
    output->data[idx * 3 + 1] = out1[idx];
    output->data[idx * 3 + 2] = out2[idx];
  }
  std::free(in0);
  std::free(in1);
  std::free(in2);
  std::free(out0);
  std::free(out1);
  std::free(out2);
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

}  // namespace conv_planar_avx