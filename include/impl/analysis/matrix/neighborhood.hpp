#pragma once

#include "common.hpp"
#include "data.hpp"

namespace matrix_analysis {

const size_t NEIGH_COUNT = 12;
const size_t UPPER_COUNT = 9;
static const int neigh_dx[NEIGH_COUNT]{-2, -1, 0, 1, 2,  -2,
                                       -1, 0,  1, 2, -2, -1};
static const int neigh_dy[NEIGH_COUNT]{-2, -2, -2, -2, -2, -1,
                                       -1, -1, -1, -1, 0,  0};
static const int upper_dx[UPPER_COUNT]{-1, 0, 1, -1, 0, 1, -1, 0, 1};
static const int upper_dy[UPPER_COUNT]{-1, -1, -1, 0, 0, 0, 1, 1, 1};

using neighbor_mat_t = uint8_t *;

struct alignas(64) neighbor_vec_t {
  uint8_t data[64];
};
inline neighbor_vec_t n_vec;

template <bool BASE, bool EDGE>
inline void build_neighborhood(uint8_t *data, const data::texture_uint8 layer,
                               const data::texture_uint8 upper, const int x,
                               const int y) {
  const size_t w = layer.w, h = layer.h;
  assert(EDGE != (x >= 2 && x < (int)w - 2 && y >= 2 && y < (int)h - 2));

  for (size_t k = 0; k < NEIGH_COUNT; ++k) {
    for (size_t c = 0; c < 3; ++c) {
      if constexpr (EDGE) {
        *data++ =
            layer.data[IDX_WRAP(h, w, x + neigh_dx[k], y + neigh_dy[k], c)];
      } else {
        *data++ = layer.data[IDX(w, x + neigh_dx[k], y + neigh_dy[k], c)];
      }
    }
  }

  if constexpr (!BASE) {
    const size_t w = upper.w, h = upper.h;
    const int px = x / 2, py = y / 2;

    for (size_t k = 0; k < UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        if constexpr (EDGE) {
          *data++ =
              upper.data[IDX_WRAP(h, w, px + upper_dx[k], py + upper_dy[k], c)];
        } else {
          *data++ = upper.data[IDX(w, px + upper_dx[k], py + upper_dy[k], c)];
        }
      }
    }
  }
}
template <bool BASE>
inline neighbor_mat_t build_neighborhood_mat(data::texture_uint8 layer,
                                             data::texture_uint8 upper) {
  const size_t w = layer.w, h = layer.h;

  neighbor_mat_t n = allocator::alloc<uint8_t>(h * w * 64);

  for (int y = 2; y < (int)h - 2; ++y) {
    for (int x = 2; x < (int)w - 2; ++x) {
      uint8_t *data = &n[(y * w + x) * 64];
      build_neighborhood<false, false>(data, layer, upper, x, y);
    }
  }

  for (int y = 0; y < (int)h; ++y) {
    for (int x = 0; x < 2; ++x) {
      const int x_back = w - 1 - x;
      uint8_t *data = &n[(y * w + x) * 64],
              *data_back = &n[(y * w + x_back) * 64];
      build_neighborhood<false, true>(data, layer, upper, x, y);
      build_neighborhood<false, true>(data_back, layer, upper, x_back, y);
    }
  }
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < (int)w; ++x) {
      const int y_back = h - 1 - y;
      uint8_t *data = &n[(y * w + x) * 64],
              *data_back = &n[(y_back * w + x) * 64];
      build_neighborhood<false, true>(data, layer, upper, x, y);
      build_neighborhood<false, true>(data_back, layer, upper, x, y_back);
    }
  }

  return n;
}

neighbor_mat_t *precompute_neighborhoods(const data::texture_uint8 *pyramid,
                                         const size_t n_layers);

}  // namespace matrix_analysis