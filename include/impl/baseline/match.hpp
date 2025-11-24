#pragma once

#include "common.hpp"
#include "data.hpp"
#include "impl/baseline/neighborhood.hpp"

namespace baseline {

pixel_t find_best_match(const data::texture_uint8 *pyramid,
                        const data::texture_uint8 *pyramid_s,
                        const size_t n_layers, const size_t L, const int xs,
                        const int ys);

}  // namespace baseline