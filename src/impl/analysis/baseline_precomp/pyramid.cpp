#include "impl/analysis/baseline_precomp/pyramid.hpp"

#include "allocator.hpp"
#include "logger.hpp"

namespace baseline_precomp_analysis {

void conv2d(const data::texture_double *input, data::texture_double *output) {
  log_event(Event::CONV, EventType::START);
  for (size_t i0 = 0; i0 < input->h; i0 += 2) {
    for (size_t j0 = 0; j0 < input->w; j0 += 2) {
      for (int c = 0; c < 3; c++) {
        size_t i1 = i0 / 2, j1 = j0 / 2;
        GET(output, j1, i1, c) = 0.0;

        for (int k0 = -2; k0 < 3; k0++) {
          for (int k1 = -2; k1 < 3; k1++) {
            int i = (int)i0 + k0, j = (int)j0 + k1;

            GET(output, j1, i1, c) +=
                GET_WRAP(input, j, i, c) * kernel[k0 + 2][k1 + 2];
            log_ops(2);
          }
        }
      }
    }
  }
  log_event(Event::CONV, EventType::END);
}

data::texture_uint8 *gauss_pyramid(const data::texture_uint8 *input,
                                   const size_t n_layers) {
  log_event(Event::PYRAMID, EventType::START);
  data::texture_uint8 *pyramid =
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

}  // namespace baseline_precomp_analysis