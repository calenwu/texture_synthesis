#include "impl/ilp/match.hpp"

namespace ilp {

uint32_t match_neighborhood(
    const baseline_precomp::neighborhood_t *neighborhood,
    const baseline_precomp::neighborhood_t *neighborhood_s) {
  assert(neighborhood->size == neighborhood_s->size);
  const size_t s = neighborhood->size, n_acc = 8;
  uint32_t d_acc[n_acc] = {0};

  size_t i = 0;
  for (; i <= s - n_acc; i += n_acc) {
    for (size_t j = 0; j < n_acc; ++j) {
      const uint32_t diff = static_cast<uint32_t>(neighborhood->data[i + j]) -
                            static_cast<uint32_t>(neighborhood_s->data[i + j]);
      d_acc[j] += diff * diff;
    }
  }

  for (size_t j = 0; i + j < s; ++j) {
    const uint32_t diff = static_cast<uint32_t>(neighborhood->data[i + j]) -
                          static_cast<uint32_t>(neighborhood_s->data[i + j]);
    d_acc[j] += diff * diff;
  }

  uint32_t distance = 0;
  for (size_t j = 0; j < n_acc; ++j) {
    distance += d_acc[j];
  }

  return distance;
}

baseline_precomp::pixel_t find_best_match(
    baseline_precomp::neighborhood_t **neighborhoods,
    const data::texture_uint8 *pyramid, const data::texture_uint8 *pyramid_s,
    const size_t n_layers, const size_t L, const int xs, const int ys) {
  const data::texture_uint8 *layer = &pyramid[L];
  const size_t w = layer->w, h = layer->h;
  uint32_t best_distance = std::numeric_limits<uint32_t>::max();
  baseline_precomp::pixel_t best_match;

  const baseline_precomp::neighborhood_t Ns =
      baseline_precomp::build_neighborhood(pyramid_s, n_layers, L, xs, ys);
  for (size_t y = 0; y < h; ++y) {
    for (size_t x = 0; x < w; ++x) {
      const baseline_precomp::neighborhood_t *Na = &neighborhoods[L][y * w + x];
      const uint32_t distance = match_neighborhood(Na, &Ns);

      if (distance < best_distance) {
        best_distance = distance;
        best_match.r = GET(layer, x, y, 0);
        best_match.g = GET(layer, x, y, 1);
        best_match.b = GET(layer, x, y, 2);
      }
    }
  }

  return best_match;
}

}  // namespace ilp