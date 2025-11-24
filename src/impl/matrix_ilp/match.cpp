#include "impl/matrix_ilp/match.hpp"

namespace matrix_ilp {

size_t u8_pd_argmin_36(const uint8_t *A, const size_t N) {
  size_t idx = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  for (size_t i = 0; i < N; ++i) {
    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    const uint8_t *a_ptr = A + idx;
    const uint8_t *x_ptr = matrix::n_vec.data;

    for (size_t j = 0; j < 36; j += 4) {
      int32_t d0 = static_cast<int32_t>(a_ptr[j + 0]) -
                   static_cast<int32_t>(x_ptr[j + 0]);
      int32_t d1 = static_cast<int32_t>(a_ptr[j + 1]) -
                   static_cast<int32_t>(x_ptr[j + 1]);
      int32_t d2 = static_cast<int32_t>(a_ptr[j + 2]) -
                   static_cast<int32_t>(x_ptr[j + 2]);
      int32_t d3 = static_cast<int32_t>(a_ptr[j + 3]) -
                   static_cast<int32_t>(x_ptr[j + 3]);

      acc0 += d0 * d0;
      acc1 += d1 * d1;
      acc2 += d2 * d2;
      acc3 += d3 * d3;
    }

    const int32_t square_diff = acc0 + acc1 + acc2 + acc3;
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    idx += 64;
  }

  return argmin;
}

size_t u8_pd_argmin_63(const uint8_t *A, const size_t N) {
  size_t idx = 0, argmin = 0;
  int32_t min = std::numeric_limits<int32_t>::max();

  for (size_t i = 0; i < N; ++i) {
    int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    const uint8_t *a_ptr = A + idx;
    const uint8_t *x_ptr = matrix::n_vec.data;

    for (size_t j = 0; j < 60; j += 4) {
      int32_t d0 = static_cast<int32_t>(a_ptr[j + 0]) -
                   static_cast<int32_t>(x_ptr[j + 0]);
      int32_t d1 = static_cast<int32_t>(a_ptr[j + 1]) -
                   static_cast<int32_t>(x_ptr[j + 1]);
      int32_t d2 = static_cast<int32_t>(a_ptr[j + 2]) -
                   static_cast<int32_t>(x_ptr[j + 2]);
      int32_t d3 = static_cast<int32_t>(a_ptr[j + 3]) -
                   static_cast<int32_t>(x_ptr[j + 3]);

      acc0 += d0 * d0;
      acc1 += d1 * d1;
      acc2 += d2 * d2;
      acc3 += d3 * d3;
    }

    int32_t d0 =
        static_cast<int32_t>(a_ptr[60]) - static_cast<int32_t>(x_ptr[60]);
    int32_t d1 =
        static_cast<int32_t>(a_ptr[61]) - static_cast<int32_t>(x_ptr[61]);
    int32_t d2 =
        static_cast<int32_t>(a_ptr[62]) - static_cast<int32_t>(x_ptr[62]);

    acc0 += d0 * d0;
    acc1 += d1 * d1;
    acc2 += d2 * d2;

    const int32_t square_diff = acc0 + acc1 + acc2 + acc3;
    if (square_diff < min) {
      min = square_diff;
      argmin = i;
    }

    idx += 64;
  }

  return argmin;
}

}  // namespace matrix_ilp