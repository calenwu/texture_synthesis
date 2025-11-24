#include "impl/analysis/baseline_precomp/neighborhood.hpp"

#include <limits>

#include "allocator.hpp"
#include "logger.hpp"

namespace baseline_precomp_analysis {

neighborhood_t build_neighborhood(const data::texture_uint8 *pyramid,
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
    const data::texture_uint8 *layer = &pyramid[L + 1];
    const int px = x / 2, py = y / 2;
    for (size_t k = 0; k < (int)UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        neighborhood.data[idx++] =
            GET_WRAP(layer, px + upper_dx[k], py + upper_dy[k], c);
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
    for (size_t y = 0; y < h; ++y) {
      for (size_t x = 0; x < w; ++x) {
        neighborhoods[L][y * w + x] =
            build_neighborhood(pyramid, n_layers, L, (int)x, (int)y);
      }
    }
  }
  log_event(Event::PRECOMPUTE, EventType::END);

  return neighborhoods;
}

}  // namespace baseline_precomp_analysis