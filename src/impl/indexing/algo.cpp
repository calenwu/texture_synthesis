#include "impl/indexing/algo.hpp"

#include "allocator.hpp"
#include "image/image.hpp"
#include "impl/conv/pyramid.hpp"
#include "impl/indexing/match.hpp"
#include "impl/indexing/neighborhood.hpp"
#include "logger.hpp"

namespace indexing {

void run(data::data_t *data) {
  log_event(Event::SYNTHESIS, EventType::START);
  data::texture_uint8 *in = conv::gauss_pyramid(&data->input, data->n_layers);
  data::texture_uint8 *out = conv::gauss_pyramid(&data->output, data->n_layers);

  neighborhood_t **neighborhoods = precompute_neighborhoods(in, data->n_layers);

  log_event(Event::MATCH, EventType::START);
  for (size_t l = data->n_layers; l-- > 0;) {
    const data::texture_uint8 *layer = &out[l];
    for (int y = 0; y < (int)out[l].h; ++y) {
      for (int x = 0; x < (int)out[l].w; ++x) {
        const pixel_t best_match =
            find_best_match(neighborhoods, in, out, data->n_layers, l, x, y);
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

}  // namespace indexing