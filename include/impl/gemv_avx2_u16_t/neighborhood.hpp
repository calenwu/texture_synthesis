#pragma once

#include <array>

#include "common.hpp"
#include "data.hpp"

namespace gemv_avx2_u16_t {

const size_t NEIGH_COUNT = 12;
const size_t UPPER_COUNT = 9;
static const int neigh_dx[NEIGH_COUNT]{-2, -1, 0, 1, 2,  -2,
                                       -1, 0,  1, 2, -2, -1};
static const int neigh_dy[NEIGH_COUNT]{-2, -2, -2, -2, -2, -1,
                                       -1, -1, -1, -1, 0,  0};
static const int upper_dx[UPPER_COUNT]{-1, 0, 1, -1, 0, 1, -1, 0, 1};
static const int upper_dy[UPPER_COUNT]{-1, -1, -1, 0, 0, 0, 1, 1, 1};

const size_t BN = 8;
const size_t STRIDE = 16 * BN;

constexpr std::array<size_t, STRIDE> make_unshuffle() {
  std::array<size_t, STRIDE> table{};

  for (size_t block = 0; block < BN; ++block) {
    size_t base = block * 16;
    for (size_t group = 0; group < 2; ++group) {
      for (size_t i = 0; i < 8; ++i) {
        size_t row = i / 4, col = group * 4 + i % 4;
        size_t src = base + row * 8 + col;
        size_t dst = base + group * 8 + i;
        table[dst] = src;
      }
    }
  }
  return table;
}

constexpr auto unshuffle = make_unshuffle();

constexpr std::array<size_t, STRIDE> make_shuffle() {
  std::array<size_t, STRIDE> table{};
  for (size_t i = 0; i < STRIDE; ++i) {
    table[unshuffle[i]] = i;
  }
  return table;
}
constexpr auto shuffle = make_shuffle();

inline constexpr size_t unshuffle_idx(size_t i) {
  return (i / STRIDE) * STRIDE + unshuffle[i % STRIDE];
}
inline constexpr size_t shuffle_idx(size_t i) {
  return (i / STRIDE) * STRIDE + shuffle[i % STRIDE];
}

typedef struct neighbor_mat {
  uint16_t *data;
  int32_t *norms;
  size_t Nld;
} neighbor_mat_t;

struct alignas(64) neighbor_vec_t {
  uint16_t data[64];
};
inline neighbor_vec_t n_vec;

template <bool BASE, bool EDGE, bool NORM>
inline int32_t build_neighborhood(uint16_t *data,
                                  const data::texture_uint8 layer,
                                  const data::texture_uint8 upper, const int x,
                                  const int y, const size_t Nld) {
  const size_t w = layer.w, h = layer.h;
  assert(EDGE != (x >= 2 && x < (int)w - 2 && y >= 2 && y < (int)h - 2));
  int32_t norm = 0;

  uint8_t t;
  size_t idx;
  for (size_t k = 0; k < NEIGH_COUNT; ++k) {
    for (size_t c = 0; c < 3; ++c) {
      if constexpr (EDGE) {
        idx = IDX_WRAP(h, w, x + neigh_dx[k], y + neigh_dy[k], c);
      } else {
        idx = IDX(w, x + neigh_dx[k], y + neigh_dy[k], c);
      }
      t = static_cast<uint16_t>(layer.data[idx]);
      *data = t;

      if constexpr (NORM) {
        norm += t * t;
        data += Nld;
      } else {
        data++;
      }
    }
  }

  if constexpr (!BASE) {
    const size_t w = upper.w, h = upper.h;
    const int px = x / 2, py = y / 2;

    for (size_t k = 0; k < UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        if constexpr (EDGE) {
          idx = IDX_WRAP(h, w, px + upper_dx[k], py + upper_dy[k], c);
        } else {
          idx = IDX(w, px + upper_dx[k], py + upper_dy[k], c);
        }
        t = static_cast<uint16_t>(upper.data[idx]);
        *data = t;

        if constexpr (NORM) {
          norm += t * t;
          data += Nld;
        } else {
          data++;
        }
      }
    }
  }

  return norm;
}

template <bool BASE>
inline neighbor_mat_t build_neighborhood_mat(const data::texture_uint8 layer,
                                             const data::texture_uint8 upper) {
  const size_t w = layer.w, h = layer.h;
  const size_t N = h * w, Nld = ((N + STRIDE - 1) / STRIDE) * STRIDE;
  constexpr size_t d = BASE ? 36 : 63;

  uint16_t *n = allocator::alloc<uint16_t>(Nld * d);
  int32_t *norm = allocator::alloc<int32_t>(Nld);

  for (int y = 2; y < (int)h - 2; ++y) {
    for (int x = 2; x < (int)w - 2; ++x) {
      const size_t idx = y * w + x;
      norm[shuffle_idx(idx)] = build_neighborhood<BASE, false, true>(
          &n[idx], layer, upper, x, y, Nld);
    }
  }

  for (int y = 0; y < (int)h; ++y) {
    for (int x = 0; x < 2; ++x) {
      const int x_back = w - 1 - x;
      const size_t idx = y * w + x, idx_back = y * w + x_back;
      norm[shuffle_idx(idx)] = build_neighborhood<BASE, true, true>(
          &n[idx], layer, upper, x, y, Nld);
      norm[shuffle_idx(idx_back)] = build_neighborhood<BASE, true, true>(
          &n[idx_back], layer, upper, x_back, y, Nld);
    }
  }
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < (int)w; ++x) {
      const int y_back = h - 1 - y;
      const size_t idx = y * w + x, idx_back = y_back * w + x;
      norm[shuffle_idx(idx)] = build_neighborhood<BASE, true, true>(
          &n[idx], layer, upper, x, y, Nld);
      norm[shuffle_idx(idx_back)] = build_neighborhood<BASE, true, true>(
          &n[idx_back], layer, upper, x, y_back, Nld);
    }
  }

  return {n, norm, Nld};
}

neighbor_mat_t *precompute_neighborhoods(const data::texture_uint8 *pyramid,
                                         const size_t n_layers);

}  // namespace gemv_avx2_u16_t