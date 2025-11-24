#include "impl/gemv_avx512_u16_t/neighborhood.hpp"

#include "allocator.hpp"
#include "logger.hpp"

namespace gemv_avx512_u16_t {

neighbor_mat_t *precompute_neighborhoods(const data::texture_uint8 *pyramid,
                                         const size_t n_layers) {
  log_event(Event::PRECOMPUTE, EventType::START);
  neighbor_mat_t *n = allocator::alloc<neighbor_mat_t>(n_layers);

  size_t L = n_layers - 1;
  n[L] = build_neighborhood_mat<true>(pyramid[L], pyramid[L]);
  for (; L-- > 0;) {
    n[L] = build_neighborhood_mat<false>(pyramid[L], pyramid[L + 1]);
  }

  log_event(Event::PRECOMPUTE, EventType::END);

  return n;
}

}  // namespace gemv_avx512_u16_t