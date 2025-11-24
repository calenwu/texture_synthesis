#include "impl/analysis/gemv/algo.hpp"

#include "allocator.hpp"
#include "image/image.hpp"
#include "impl/analysis/baseline_precomp/pyramid.hpp"
#include "impl/analysis/gemv/match.hpp"
#include "impl/analysis/gemv/neighborhood.hpp"
#include "logger.hpp"

namespace gemv_analysis {

void run(data::data_t *data) {
  log_event(Event::SYNTHESIS, EventType::START);
  data::texture_uint8 *in =
      baseline_precomp_analysis::gauss_pyramid(&data->input, data->n_layers);
  data::texture_uint8 *out =
      baseline_precomp_analysis::gauss_pyramid(&data->output, data->n_layers);
  neighbor_mat_t *n = precompute_neighborhoods(in, data->n_layers);

  log_event(Event::MATCH, EventType::START);
  size_t L = data->n_layers - 1;
  for (int y = 0; y < (int)out[L].h; ++y) {
    for (int x = 0; x < (int)out[L].w; ++x) {
      save_best_match<true>(n[L], in[L], out[L], out[L], x, y);
    }
  }

  for (; L-- > 0;) {
    for (int y = 0; y < (int)out[L].h; ++y) {
      for (int x = 0; x < (int)out[L].w; ++x) {
        save_best_match<false>(n[L], in[L], out[L], out[L + 1], x, y);
      }
    }
  }
  log_event(Event::MATCH, EventType::END);
  log_event(Event::SYNTHESIS, EventType::END);

  log_event(Event::FREE, EventType::START);
  for (size_t i = 0; i < data->n_layers; ++i) {
    std::free(n[i].data);
    std::free(n[i].norms);
  }
  std::free(n);

  for (size_t i = 1; i < data->n_layers; ++i) {
    std::free(in[i].data);
    std::free(out[i].data);
  }
  free(in);
  free(out);
  log_event(Event::FREE, EventType::END);
}

}  // namespace gemv_analysis