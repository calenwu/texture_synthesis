#include "impl/indexing/neighborhood.hpp"

#include <limits>

#include "allocator.hpp"
#include "logger.hpp"

namespace indexing {

neighborhood_t build_neighborhood_inner(const data::texture_uint8 *pyramid,
                                        const size_t n_layers, const size_t L,
                                        const int x, const int y) {
  assert(x >= 2 && x < (int)pyramid[L].w - 2);
  assert(y >= 2 && y < (int)pyramid[L].h - 2);
  const data::texture_uint8 *layer = &pyramid[L];
  neighborhood_t neighborhood = {
      .data = {0},
      .size = 3 * (NEIGH_COUNT + (L < n_layers - 1 ? UPPER_COUNT : 0)),
  };

  size_t idx = 0;
  for (size_t k = 0; k < NEIGH_COUNT; ++k) {
    for (size_t c = 0; c < 3; ++c) {
      neighborhood.data[idx++] =
          GET(layer, x + neigh_dx[k], y + neigh_dy[k], c);
    }
  }

  if (L < n_layers - 1) {
    const data::texture_uint8 *upper = &pyramid[L + 1];
    const int px = x / 2, py = y / 2;
    for (size_t k = 0; k < UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        neighborhood.data[idx++] =
            GET(upper, px + upper_dx[k], py + upper_dy[k], c);
      }
    }
  }

  return neighborhood;
}

neighborhood_t build_neighborhood_edge(const data::texture_uint8 *pyramid,
                                       const size_t n_layers, const size_t L,
                                       const int x, const int y) {
  const data::texture_uint8 *layer = &pyramid[L];
  neighborhood_t neighborhood = {
      .data = {0},
      .size = 3 * (NEIGH_COUNT + (L < n_layers - 1 ? UPPER_COUNT : 0)),
  };

  size_t idx = 0;
  for (size_t k = 0; k < NEIGH_COUNT; ++k) {
    for (size_t c = 0; c < 3; ++c) {
      neighborhood.data[idx++] =
          GET_WRAP(layer, x + neigh_dx[k], y + neigh_dy[k], c);
    }
  }

  if (L < n_layers - 1) {
    const data::texture_uint8 *upper = &pyramid[L + 1];
    const int px = x / 2, py = y / 2;
    for (size_t k = 0; k < UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        neighborhood.data[idx++] =
            GET_WRAP(upper, px + upper_dx[k], py + upper_dy[k], c);
      }
    }
  }

  return neighborhood;
}

neighborhood_t **precompute_neighborhoods(const data::texture_uint8 *pyramid,
                                          const size_t n_layers) {
  log_event(Event::PRECOMPUTE, EventType::START);
  neighborhood_t **neighborhoods = allocator::alloc<neighborhood_t *>(n_layers);

  for (size_t L = 0; L < n_layers; ++L) {
    const size_t w = pyramid[L].w, h = pyramid[L].h;

    neighborhoods[L] = allocator::alloc<neighborhood_t>(h * w);
    for (size_t y = 2; y < h - 2; ++y) {
      for (size_t x = 2; x < w - 2; ++x) {
        neighborhoods[L][y * w + x] =
            build_neighborhood_inner(pyramid, n_layers, L, (int)x, (int)y);
      }
    }

    for (size_t y = 0; y < h; ++y) {
      for (size_t x = 0; x < 2; ++x) {
        const int x_back = w - 1 - x;
        neighborhoods[L][y * w + x] =
            build_neighborhood_edge(pyramid, n_layers, L, (int)x, (int)y);
        neighborhoods[L][y * w + x_back] =
            build_neighborhood_edge(pyramid, n_layers, L, (int)x_back, (int)y);
      }
    }
    for (size_t y = 0; y < 2; ++y) {
      for (size_t x = 0; x < w; ++x) {
        const int y_back = h - 1 - y;
        neighborhoods[L][y * w + x] =
            build_neighborhood_edge(pyramid, n_layers, L, (int)x, (int)y);
        neighborhoods[L][y_back * w + x] =
            build_neighborhood_edge(pyramid, n_layers, L, (int)x, (int)y_back);
      }
    }
  }
  log_event(Event::PRECOMPUTE, EventType::END);

  return neighborhoods;
}

}  // namespace indexing