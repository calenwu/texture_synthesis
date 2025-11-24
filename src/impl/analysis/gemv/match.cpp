#include "impl/analysis/gemv/match.hpp"

#include "logger.hpp"

namespace gemv_analysis {

size_t u8_gemv_argmin_36(const uint8_t *A, const uint32_t *y, const size_t N) {
  // size_t idx = 0, argmin = 0;
  // int32_t min = std::numeric_limits<int32_t>::max();

  // for (size_t i = 0; i < N; ++i) {
    // const uint8_t *a_ptr = A + idx;
    // const uint8_t *x_ptr = n_vec.data;
    // int32_t dot = 0;

    // for (size_t j = 0; j < 36; ++j) {
    //   dot += static_cast<int32_t>(a_ptr[j]) * static_cast<int32_t>(x_ptr[j]);
    // }
    
    // const int32_t square_diff = y[i] - 2 * dot;
    // if (square_diff < min) {
      //   min = square_diff;
      //   argmin = i;
      // }
      
      // idx += 64;
  // }
  log_ops(2*36*N);
  log_ops(2*N);

  // return argmin;
  return 0;
}

size_t u8_gemv_argmin_63(const uint8_t *A, const uint32_t *y, const size_t N) {
  // size_t idx = 0, argmin = 0;
  // int32_t min = std::numeric_limits<int32_t>::max();

  // for (size_t i = 0; i < N; ++i) {
  //   const uint8_t *a_ptr = A + idx;
  //   const uint8_t *x_ptr = n_vec.data;
  //   int32_t dot = 0;

  //   for (size_t j = 0; j < 63; ++j) {
  //     dot += static_cast<int32_t>(a_ptr[j]) * static_cast<int32_t>(x_ptr[j]);
  //     log_ops(2);
  //   }

  //   const int32_t square_diff = y[i] - 2 * dot;
  //   log_ops(2);
  //   if (square_diff < min) {
  //     min = square_diff;
  //     argmin = i;
  //   }

  //   idx += 64;
  // }
  log_ops(2*63*N);
  log_ops(2*N);

  // return argmin;
  return 0;
}

}  // namespace gemv_analysis