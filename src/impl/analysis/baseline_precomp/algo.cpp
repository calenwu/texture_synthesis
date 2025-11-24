#include "impl/analysis/baseline_precomp/algo.hpp"

#include "allocator.hpp"
#include "image/image.hpp"
#include "impl/analysis/baseline_precomp/match.hpp"
#include "impl/analysis/baseline_precomp/neighborhood.hpp"
#include "impl/analysis/baseline_precomp/pyramid.hpp"
#include "logger.hpp"

namespace baseline_precomp_analysis {

void run(data::data_t *data) {
  log_event(Event::SYNTHESIS, EventType::START);
  data::texture_uint8 *in =
      baseline_precomp_analysis::gauss_pyramid(&data->input, data->n_layers);
  data::texture_uint8 *out =
      baseline_precomp_analysis::gauss_pyramid(&data->output, data->n_layers);

  neighborhood_t **neighborhoods = precompute_neighborhoods(in, data->n_layers);

  log_event(Event::MATCH, EventType::START);
  for (size_t l = data->n_layers; l-- > 0;) {
    const data::texture_uint8 *layer = &out[l];
    for (size_t y = 0; y < out[l].h; ++y) {
      for (size_t x = 0; x < out[l].w; ++x) {
        const pixel_t best_match = find_best_match(
            neighborhoods, in, out, data->n_layers, l, (int)x, (int)y);
        GET(layer, x, y, 0) = best_match.r;
        GET(layer, x, y, 1) = best_match.g;
        GET(layer, x, y, 2) = best_match.b;
      }
    }
  }
  log_event(Event::MATCH, EventType::END);
  log_event(Event::SYNTHESIS, EventType::END);

  log_event(Event::FREE, EventType::START);
  for (size_t i = 0; i < data->n_layers; ++i) {
    std::free(neighborhoods[i]);
  }
  std::free(neighborhoods);

  for (size_t i = 1; i < data->n_layers; ++i) {
    std::free(in[i].data);
    std::free(out[i].data);
  }
  free(in);
  free(out);
  log_event(Event::FREE, EventType::END);
}

}  // namespace baseline_precomp_analysis