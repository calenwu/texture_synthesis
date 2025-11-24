#include "impl/analysis/matrix/match.hpp"

#include "logger.hpp"

namespace matrix_analysis {

size_t u8_pd_argmin_36(const uint8_t *A, const size_t N) {
  // size_t idx = 0, argmin = 0;
  // int32_t min = std::numeric_limits<int32_t>::max();

  // for (size_t i = 0; i < N; ++i) {
  //   const uint8_t *a_ptr = A + idx;
  //   const uint8_t *x_ptr = n_vec.data;
  //   int32_t square_diff = 0;

  //   for (size_t j = 0; j < 36; ++j) {
  //     int32_t d =
  //         static_cast<int32_t>(a_ptr[j]) - static_cast<int32_t>(x_ptr[j]);
  //     square_diff += d * d;
  //   }

  //   if (square_diff < min) {
  //     min = square_diff;
  //     argmin = i;
  //   }

  //   idx += 64;
  // }
  log_ops(3*36*N);

  // return argmin;
  return 0;
}

size_t u8_pd_argmin_63(const uint8_t *A, const size_t N) {
  // size_t idx = 0, argmin = 0;
  // int32_t min = std::numeric_limits<int32_t>::max();

  // for (size_t i = 0; i < N; ++i) {
  //   const uint8_t *a_ptr = A + idx;
  //   const uint8_t *x_ptr = n_vec.data;
  //   int32_t square_diff = 0;

  //   for (size_t j = 0; j < 63; ++j) {
  //     int32_t d =
  //         static_cast<int32_t>(a_ptr[j]) - static_cast<int32_t>(x_ptr[j]);
  //     square_diff += d * d;
  //   }

  //   if (square_diff < min) {
  //     min = square_diff;
  //     argmin = i;
  //   }

  //   idx += 64;
  // }
  log_ops(3*63*N);

  // return argmin;
  return 0;
}

}  // namespace matrix_analysis