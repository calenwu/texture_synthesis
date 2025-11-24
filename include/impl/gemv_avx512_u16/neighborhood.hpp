#pragma once

#include "common.hpp"
#include "data.hpp"

namespace gemv_avx512_u16 {

const size_t NEIGH_COUNT = 12;
const size_t UPPER_COUNT = 9;
static const int neigh_dx[NEIGH_COUNT]{-2, -1, 0, 1, 2,  -2,
                                       -1, 0,  1, 2, -2, -1};
static const int neigh_dy[NEIGH_COUNT]{-2, -2, -2, -2, -2, -1,
                                       -1, -1, -1, -1, 0,  0};
static const int upper_dx[UPPER_COUNT]{-1, 0, 1, -1, 0, 1, -1, 0, 1};
static const int upper_dy[UPPER_COUNT]{-1, -1, -1, 0, 0, 0, 1, 1, 1};

typedef struct neighbor_mat {
  uint16_t *data;
  uint32_t *norms;
} neighbor_mat_t;

struct alignas(64) neighbor_vec_t {
  uint16_t data[64];
};
inline neighbor_vec_t n_vec;

template <bool BASE, bool EDGE, bool NORM>
inline uint32_t build_neighborhood(uint16_t *data,
                                   const data::texture_uint8 layer,
                                   const data::texture_uint8 upper, const int x,
                                   const int y) {
  const size_t w = layer.w, h = layer.h;
  assert(EDGE != (x >= 2 && x < (int)w - 2 && y >= 2 && y < (int)h - 2));
  uint32_t norm = 0;

  uint16_t t;
  for (size_t k = 0; k < NEIGH_COUNT; ++k) {
    for (size_t c = 0; c < 3; ++c) {
      if constexpr (EDGE) {
        t = static_cast<uint16_t>(
            layer.data[IDX_WRAP(h, w, x + neigh_dx[k], y + neigh_dy[k], c)]);
      } else {
        t = static_cast<uint16_t>(
            layer.data[IDX(w, x + neigh_dx[k], y + neigh_dy[k], c)]);
      }
      if constexpr (NORM) {
        norm += t * t;
      }
      *data++ = t;
    }
  }

  if constexpr (!BASE) {
    const size_t w = upper.w, h = upper.h;
    const int px = x / 2, py = y / 2;

    for (size_t k = 0; k < UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        if constexpr (EDGE) {
          t = upper.data[IDX_WRAP(h, w, px + upper_dx[k], py + upper_dy[k], c)];
        } else {
          t = upper.data[IDX(w, px + upper_dx[k], py + upper_dy[k], c)];
        }
        if constexpr (NORM) {
          norm += t * t;
        }
        *data++ = t;
      }
    }
  }

  return norm;
}

template <bool BASE>
inline neighbor_mat_t build_neighborhood_mat(const data::texture_uint8 layer,
                                             const data::texture_uint8 upper) {
  const size_t w = layer.w, h = layer.h;

  uint16_t *n = allocator::calloc<uint16_t>(h * w * 64);
  uint32_t *norm = allocator::calloc<uint32_t>(h * w);

  for (int y = 2; y < (int)h - 2; ++y) {
    for (int x = 2; x < (int)w - 2; ++x) {
      size_t idx = y * w + x;
      norm[idx] = build_neighborhood<BASE, false, true>(&n[idx * 64], layer,
                                                        upper, x, y);
    }
  }

  for (int y = 0; y < (int)h; ++y) {
    for (int x = 0; x < 2; ++x) {
      const int x_back = w - 1 - x;
      size_t idx = y * w + x, idx_back = y * w + x_back;
      norm[idx] = build_neighborhood<BASE, true, true>(&n[idx * 64], layer,
                                                       upper, x, y);
      norm[idx_back] = build_neighborhood<BASE, true, true>(
          &n[idx_back * 64], layer, upper, x_back, y);
    }
  }
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < (int)w; ++x) {
      const int y_back = h - 1 - y;
      size_t idx = y * w + x, idx_back = y_back * w + x;
      norm[idx] = build_neighborhood<BASE, true, true>(&n[idx * 64], layer,
                                                       upper, x, y);
      norm[idx_back] = build_neighborhood<BASE, true, true>(
          &n[idx_back * 64], layer, upper, x, y_back);
    }
  }

  return {n, norm};
}

neighbor_mat_t *precompute_neighborhoods(const data::texture_uint8 *pyramid,
                                         const size_t n_layers);

}  // namespace gemv_avx512_u16