#include "impl/analysis/baseline_precomp/match.hpp"

#include "logger.hpp"

namespace baseline_precomp_analysis {

double match_neighborhood(const neighborhood_t *neighborhood,
                          const neighborhood_t *neighborhood_s) {
  assert(neighborhood->size == neighborhood_s->size);

  // double distance = 0.0;
  // for (size_t i = 0; i < neighborhood->size; ++i) {
  //   const double diff = static_cast<double>(neighborhood->data[i]) -
  //                       static_cast<double>(neighborhood_s->data[i]);
  //   distance += diff * diff;
  // }
  log_ops((size_t) 3*neighborhood->size);

  // return distance;
  return 0.0;
}

pixel_t find_best_match(neighborhood_t **neighborhoods,
                        const data::texture_uint8 *pyramid,
                        const data::texture_uint8 *pyramid_s,
                        const size_t n_layers, const size_t L, const int xs,
                        const int ys) {
  const data::texture_uint8 *layer = &pyramid[L];
  const size_t w = layer->w, h = layer->h;
  double best_distance = std::numeric_limits<double>::max();
  pixel_t best_match;

  const neighborhood_t Ns = build_neighborhood(pyramid_s, n_layers, L, xs, ys);
  for (size_t y = 0; y < h; ++y) {
    for (size_t x = 0; x < w; ++x) {
      const neighborhood_t *Na = &neighborhoods[L][y * w + x];
      const double distance = match_neighborhood(Na, &Ns);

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

}  // namespace baseline_precomp_analysis