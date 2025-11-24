#pragma once

#include "common.hpp"
#include "impl/indexing/neighborhood.hpp"

namespace indexing {

pixel_t find_best_match(neighborhood_t **neighborhoods,
                        const data::texture_uint8 *pyramid,
                        const data::texture_uint8 *pyramid_s,
                        const size_t n_layers, const size_t L, const int xs,
                        const int ys);

}  // namespace indexing