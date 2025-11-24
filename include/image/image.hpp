#pragma once

#include "data.hpp"
#include "stb_image.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#include "image/stb_image_write.h"
#pragma GCC diagnostic pop

namespace image {

void read_image(const char* filename, data::texture_uint8* image);
void write_image(const char* filename, data::texture_uint8* image);

}  // namespace image