#include "impl/gemv_ilp/match.hpp"

namespace gemv_ilp {

size_t u8_gemv_argmin_36(const uint8_t *A, const uint32_t *y, const size_t N) {
  size_t idx = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  for (size_t i = 0; i < N; ++i) {
    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    const uint8_t *a_ptr = A + idx;
    const uint8_t *x_ptr = gemv::n_vec.data;

    for (size_t j = 0; j < 36; j += 4) {
      acc0 += static_cast<int32_t>(a_ptr[j + 0]) *
              static_cast<int32_t>(x_ptr[j + 0]);
      acc1 += static_cast<int32_t>(a_ptr[j + 1]) *
              static_cast<int32_t>(x_ptr[j + 1]);
      acc2 += static_cast<int32_t>(a_ptr[j + 2]) *
              static_cast<int32_t>(x_ptr[j + 2]);
      acc3 += static_cast<int32_t>(a_ptr[j + 3]) *
              static_cast<int32_t>(x_ptr[j + 3]);
    }

    const int32_t dot = acc0 + acc1 + acc2 + acc3;
    const int32_t square_diff = y[i] - 2 * dot;
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    idx += 64;
  }

  return argmin;
}

size_t u8_gemv_argmin_63(const uint8_t *A, const uint32_t *y, const size_t N) {
  size_t idx = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  for (size_t i = 0; i < N; ++i) {
    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    const uint8_t *a_ptr = A + idx;
    const uint8_t *x_ptr = gemv::n_vec.data;

    for (size_t j = 0; j < 60; j += 4) {
      acc0 += static_cast<int32_t>(a_ptr[j + 0]) *
              static_cast<int32_t>(x_ptr[j + 0]);
      acc1 += static_cast<int32_t>(a_ptr[j + 1]) *
              static_cast<int32_t>(x_ptr[j + 1]);
      acc2 += static_cast<int32_t>(a_ptr[j + 2]) *
              static_cast<int32_t>(x_ptr[j + 2]);
      acc3 += static_cast<int32_t>(a_ptr[j + 3]) *
              static_cast<int32_t>(x_ptr[j + 3]);
    }

    acc0 += static_cast<int32_t>(a_ptr[60]) * static_cast<int32_t>(x_ptr[60]);
    acc1 += static_cast<int32_t>(a_ptr[61]) * static_cast<int32_t>(x_ptr[61]);
    acc2 += static_cast<int32_t>(a_ptr[62]) * static_cast<int32_t>(x_ptr[62]);

    const int32_t dot = acc0 + acc1 + acc2 + acc3;
    const int32_t square_diff = y[i] - 2 * dot;
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    idx += 64;
  }

  return argmin;
}

}  // namespace gemv_ilp