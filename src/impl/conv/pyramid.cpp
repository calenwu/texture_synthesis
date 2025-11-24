#include "impl/baseline/pyramid.hpp"

#include "allocator.hpp"
#include "logger.hpp"

#define SIMDE_ENABLE_NATIVE_ALIASES

namespace conv {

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

void conv2d(const data::texture_double* input, data::texture_double* output) {
  log_event(Event::CONV, EventType::START);

  const size_t input_w = input->w;
  const size_t input_h = input->h;
  const size_t output_w = output->w;
  const size_t output_h = output->h;

  double temp;

  // Interior region: no wrap required
  for (int i1 = 1; i1 < (int)output_h - 1; ++i1) {
    int i0 = i1 * 2;
    int j0 = 0;
    for (int j1 = 1; j1 < (int)output_w - 1; ++j1) {
      j0 += 2;
      for (int c = 0; c < 3; ++c) {
        temp = 0.0;
        temp += add_conv2d_row_nowrap(&input->data[(i0 - 2) * input_w * 3], j0,
                                      c, baseline::kernel[0], input_w);
        temp += add_conv2d_row_nowrap(&input->data[(i0 - 1) * input_w * 3], j0,
                                      c, baseline::kernel[1], input_w);
        temp += add_conv2d_row_nowrap(&input->data[(i0)*input_w * 3], j0, c,
                                      baseline::kernel[2], input_w);
        temp += add_conv2d_row_nowrap(&input->data[(i0 + 1) * input_w * 3], j0,
                                      c, baseline::kernel[3], input_w);
        temp += add_conv2d_row_nowrap(&input->data[(i0 + 2) * input_w * 3], j0,
                                      c, baseline::kernel[4], input_w);
        // This is slower dafaq?
        // for (int k = -2; k <= 2; ++k) {
        //   temp += input->data[(i0 - 2) * input_w * 3 + (j0 + k) * 3 + c] *
        //   baseline::kernel[0][k+2]; temp += input->data[(i0 - 1) * input_w *
        //   3 + (j0 + k) * 3 + c] * baseline::kernel[1][k+2]; temp +=
        //   input->data[(i0)*input_w * 3 + (j0 + k) * 3 + c] *
        //   baseline::kernel[2][k+2]; temp += input->data[(i0 + 1) * input_w *
        //   3 + (j0 + k) * 3 + c] * baseline::kernel[3][k+2]; temp +=
        //   input->data[(i0 + 2) * input_w * 3 + (j0 + k) * 3 + c] *
        //   baseline::kernel[4][k+2];
        // }
        GET(output, j1, i1, c) = temp;
      }
    }
  }

  // Top border row i1 = 0
  if (input_h >= 1) {
    int j0 = -2;
    for (int j1 = 0; j1 < (int)output_w; ++j1) {
      j0 += 2;
      for (int c = 0; c < 3; ++c) {
        double temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&input->data[rr * input_w * 3], j0, c,
                                      baseline::kernel[kr], input_w);
        }
        GET(output, j1, 0, c) = temp;
      }
    }
  }

  // Bottom border row i1 = out_h - 1
  if (input_h >= 3) {
    int i1 = output_h - 1, i0 = 2 * output_h - 2;
    int j0 = -2;
    for (int j1 = 0; j1 < (int)output_w; ++j1) {
      j0 += 2;
      for (int c = 0; c < 3; ++c) {
        temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&input->data[rr * input_w * 3], j0, c,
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
        temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&input->data[rr * input_w * 3], j0, c,
                                      baseline::kernel[kr], input_w);
        }
        GET(output, j1, i1, c) = temp;
      }
      // Right border j0 = input_w - 2
      {
        int j0 = input_w - 2, j1 = j0 / 2;
        temp = 0.0;
        for (int kr = 0; kr < 5; ++kr) {
          int row = i0 + kr - 2;
          size_t rr = WRAP(row, input_h);
          temp += add_conv2d_row_wrap(&input->data[rr * input_w * 3], j0, c,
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

}  // namespace conv