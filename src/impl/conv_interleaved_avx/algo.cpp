#include "impl/conv/algo.hpp"

#include "allocator.hpp"
#include "image/image.hpp"
#include "impl/conv/pyramid.hpp"
#include "impl/indexing/match.hpp"
#include "impl/indexing/neighborhood.hpp"
#include "logger.hpp"

namespace conv_interleaved_avx {

void run(data::data_t *data) {
  log_event(Event::SYNTHESIS, EventType::START);
  data::texture_uint8 *in = conv::gauss_pyramid(&data->input, data->n_layers);
  data::texture_uint8 *out = conv::gauss_pyramid(&data->output, data->n_layers);

  indexing::neighborhood_t **neighborhoods =
      indexing::precompute_neighborhoods(in, data->n_layers);

  log_event(Event::MATCH, EventType::START);
  for (size_t l = data->n_layers; l-- > 0;) {
    const data::texture_uint8 *layer = &out[l];
    for (size_t y = 0; y < out[l].h; ++y) {
      for (size_t x = 0; x < out[l].w; ++x) {
        const indexing::pixel_t best_match = indexing::find_best_match(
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

}  // namespace conv_interleaved_avx