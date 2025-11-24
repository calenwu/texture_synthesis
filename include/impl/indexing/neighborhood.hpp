#pragma once

#include "common.hpp"
#include "data.hpp"

namespace indexing {

const size_t NEIGH_COUNT = 12;
const size_t UPPER_COUNT = 9;
static const int neigh_dx[NEIGH_COUNT]{-2, -1, 0, 1, 2,  -2,
                                       -1, 0,  1, 2, -2, -1};
static const int neigh_dy[NEIGH_COUNT]{-2, -2, -2, -2, -2, -1,
                                       -1, -1, -1, -1, 0,  0};
static const int upper_dx[UPPER_COUNT]{-1, 0, 1, -1, 0, 1, -1, 0, 1};
static const int upper_dy[UPPER_COUNT]{-1, -1, -1, 0, 0, 0, 1, 1, 1};

struct neighborhood_t {
  uint8_t data[3 * (NEIGH_COUNT + UPPER_COUNT)];
  size_t size;
};

struct pixel_t {
  uint8_t r;
  uint8_t g;
  uint8_t b;
};

neighborhood_t build_neighborhood_inner(const data::texture_uint8 *pyramid,
                                        const size_t n_layers, const size_t L,
                                        const int x, const int y);

neighborhood_t build_neighborhood_edge(const data::texture_uint8 *pyramid,
                                       const size_t n_layers, const size_t L,
                                       const int x, const int y);

inline neighborhood_t build_neighborhood(const data::texture_uint8 *pyramid,
                                         const size_t n_layers, const size_t L,
                                         const int x, const int y) {
  if (x >= 2 && x < (int)pyramid[L].w - 2 && y >= 2 &&
      y < (int)pyramid[L].h - 2) {
    return build_neighborhood_inner(pyramid, n_layers, L, x, y);
  } else {
    return build_neighborhood_edge(pyramid, n_layers, L, x, y);
  }
}

neighborhood_t **precompute_neighborhoods(const data::texture_uint8 *pyramid,
                                          const size_t n_layers);

}  // namespace indexing