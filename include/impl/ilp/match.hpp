#pragma once

#include "common.hpp"
#include "impl/baseline_precomp/neighborhood.hpp"

namespace ilp {

baseline_precomp::pixel_t find_best_match(
    baseline_precomp::neighborhood_t **neighborhoods,
    const data::texture_uint8 *pyramid, const data::texture_uint8 *pyramid_s,
    const size_t n_layers, const size_t L, const int xs, const int ys);

}  // namespace ilp