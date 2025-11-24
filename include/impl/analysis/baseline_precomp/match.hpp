#pragma once

#include "common.hpp"
#include "impl/analysis/baseline_precomp/neighborhood.hpp"

namespace baseline_precomp_analysis {

pixel_t find_best_match(neighborhood_t **neighborhoods,
                        const data::texture_uint8 *pyramid,
                        const data::texture_uint8 *pyramid_s,
                        const size_t n_layers, const size_t L, const int xs,
                        const int ys);

}  // namespace baseline_precomp_analysis