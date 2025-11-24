#pragma once

#include <random>

#include "allocator.hpp"
#include "common.hpp"

#define GET(t, x, y, c) t->data[(y) * (t)->w * 3 + (x) * 3 + (c)]
#define WRAP(v, max) (((v) % (max) + (max)) % (max))
#define GET_WRAP(t, x, y, c) GET((t), WRAP((x), (t)->w), WRAP((y), (t)->h), (c))
#define IDX(w, x, y, c) (y) * (w) * 3 + (x) * 3 + (c)
#define IDX_WRAP(h, w, x, y, c) IDX((w), WRAP((x), (w)), WRAP((y), (h)), (c))
#define GET_ZERO(t, x, y, c)                                        \
  (((x) >= 0 && (x) < (int)(t)->w && (y) >= 0 && (y) < (int)(t)->h) \
       ? GET((t), (size_t)(x), (size_t)(y), (c))                    \
       : 0)
// #define ALIGN

namespace data {

using params_t = struct params {
  size_t input_h;
  size_t input_w;

  size_t output_h;
  size_t output_w;

  size_t n_layers;

  std::mt19937 rd;
  std::uniform_int_distribution<uint8_t> dis;
};

using param_list = std::vector<std::pair<std::string, params_t>>;

using texture_uint8 = struct texture_uint8 {
  uint8_t *data;
  size_t h;
  size_t w;
};
void print_uint8(const texture_uint8 *texture);

using texture_double = struct texture_double {
  double *data;
  size_t h;
  size_t w;
};
void print_double(const texture_double *texture);

using data_t = struct data {
  texture_uint8 input;
  texture_uint8 output;

  size_t n_layers;
};

template <typename T>
T *rand_alloc(size_t n, params_t &params) {
  T *vec = allocator::alloc<T>(n);
  for (size_t i = 0; i < n; i++) {
    vec[i] = static_cast<T>(params.dis(params.rd));
  }
  return vec;
}

data_t *random(params_t &params);

void free(data_t *data);

}  // namespace data
