#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "image/image.hpp"

namespace image {

void read_image(const char* filename, data::texture_uint8* image) {
  int w, h, c;
  unsigned char* raw = stbi_load(filename, &w, &h, &c, 0);

  if (!raw) {
    std::fprintf(stderr, "Failed to load image %s\n", filename);
    std::exit(EXIT_FAILURE);
  }
  image->w = w;
  image->h = h;
  if (image->data != nullptr) {
    free(image->data);
  }
  image->data = static_cast<uint8_t*>(std::malloc(w * h * 3 * sizeof(uint8_t)));

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int ch = 0; ch < 3; ++ch) {
        GET(image, x, y, ch) =
            static_cast<uint8_t>(raw[y * w * c + x * c + ch]);
      }
    }
  }
  stbi_image_free(raw);
}

void write_image(const char* filename, data::texture_uint8* image) {
  if (!stbi_write_png("out.png", image->w, image->h, 3, image->data,
                      image->w * 3)) {
    std::fprintf(stderr, "Failed to write %s\n", filename);
  }
  std::printf("Saved texture to %s\n", filename);
}

}  // namespace image