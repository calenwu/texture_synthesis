#pragma once

#include "common.hpp"
#include "data.hpp"

namespace gemv_avx512_t {

void run(data::data_t *data);

}  // namespace gemv_avx512_t