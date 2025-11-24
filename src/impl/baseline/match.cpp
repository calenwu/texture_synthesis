#include "impl/baseline/match.hpp"

namespace baseline {

double match_neighborhood(const neighborhood_t *neighborhood,
                          const neighborhood_t *neighborhood_s) {
  assert(neighborhood->size == neighborhood_s->size);

  double distance = 0.0;
  for (size_t i = 0; i < neighborhood->size; ++i) {
    const double diff = static_cast<double>(neighborhood->data[i]) -
                        static_cast<double>(neighborhood_s->data[i]);
    distance += diff * diff;
  }

  return distance;
}

pixel_t find_best_match(const data::texture_uint8 *pyramid,
                        const data::texture_uint8 *pyramid_s,
                        const size_t n_layers, const size_t L, const int xs,
                        const int ys) {
  const data::texture_uint8 *layer = &pyramid[L];
  double best_distance = std::numeric_limits<double>::max();
  pixel_t best_match;

  const neighborhood_t Ns = build_neighborhood(pyramid_s, n_layers, L, xs, ys);
  for (size_t y = 0; y < layer->h; ++y) {
    for (size_t x = 0; x < layer->w; ++x) {
      const neighborhood_t Na =
          build_neighborhood(pyramid, n_layers, L, (int)x, (int)y);
      const double distance = match_neighborhood(&Na, &Ns);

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

}  // namespace baseline