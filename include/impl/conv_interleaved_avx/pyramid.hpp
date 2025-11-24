#pragma once

#include "common.hpp"
#include "data.hpp"

namespace conv_interleaved_avx {

const size_t K = 5;
const double kernel[K][K] = {
    {1 / 256., 4 / 256., 6 / 256., 4 / 256., 1 / 256.},
    {4 / 256., 16 / 256., 24 / 256., 16 / 256., 4 / 256.},
    {6 / 256., 24 / 256., 36 / 256., 24 / 256., 6 / 256.},
    {4 / 256., 16 / 256., 24 / 256., 16 / 256., 4 / 256.},
    {1 / 256., 4 / 256., 6 / 256., 4 / 256., 1 / 256.}};

void conv2d(const data::texture_double *input, data::texture_double *output);

data::texture_uint8 *gauss_pyramid(const data::texture_uint8 *input,
                                   const size_t n_layers);

}  // namespace conv_interleaved_avx