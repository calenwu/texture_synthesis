#include "impl/baseline/neighborhood.hpp"

namespace baseline {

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
    for (size_t k = 0; k < UPPER_COUNT; ++k) {
      for (size_t c = 0; c < 3; ++c) {
        neighborhood.data[idx++] =
            GET_WRAP(layer, px + upper_dx[k], py + upper_dy[k], c);
      }
    }
  }

  return neighborhood;
}

}  // namespace baseline