#include "data.hpp"

namespace data {

void print_uint8(const texture_uint8 *texture) {
  std::cout << "Printing UINT8 texture of height " << texture->h
            << " and width " << texture->w << std::endl;
  for (size_t i = 0; i < texture->h; i++) {
    for (size_t j = 0; j < texture->w; j++) {
      std::cout << "(";
      for (size_t c = 0; c < 3; c++) {
        std::cout << (int)GET(texture, i, j, c) << " ";
      }
      std::cout << ") ";
    }
    std::cout << std::endl;
  }
}

void print_double(const texture_double *texture) {
  std::cout << "Printing DOUBLE texture of height " << texture->h
            << " and width " << texture->w << std::endl;
  for (size_t i = 0; i < texture->h; i++) {
    for (size_t j = 0; j < texture->w; j++) {
      std::cout << "(";
      for (size_t c = 0; c < 3; c++) {
        std::cout << GET(texture, i, j, c) << " ";
      }
      std::cout << ") ";
    }
    std::cout << std::endl;
  }
}

data_t *random(params_t &params) {
  data_t *data = allocator::alloc<data_t>(1);

  data->input = {
      .data = rand_alloc<uint8_t>(3 * params.input_h * params.input_w, params),
      .h = params.input_h,
      .w = params.input_w,
  };
  data->output = {
      .data =
          rand_alloc<uint8_t>(3 * params.output_h * params.output_w, params),
      .h = params.output_h,
      .w = params.output_w,
  };
  data->n_layers = params.n_layers;

  return data;
}

data_t *relocate(data_t *data) {
  data_t *new_data = allocator::alloc<data_t>(1);

  new_data->input = {
      .data = allocator::alloc<uint8_t>(3 * data->input.h * data->input.w),
      .h = data->input.h,
      .w = data->input.w,
  };
  new_data->output = {
      .data = allocator::alloc<uint8_t>(3 * data->output.h * data->output.w),
      .h = data->output.h,
      .w = data->output.w,
  };
  new_data->n_layers = data->n_layers;

  std::memcpy(new_data->input.data, data->input.data,
              3 * data->input.h * data->input.w * sizeof(uint8_t));
  std::memcpy(new_data->output.data, data->output.data,
              3 * data->output.h * data->output.w * sizeof(uint8_t));

  free(data);
  return new_data;
}

void free(data_t *data) {
  if (data == nullptr) return;

  if (data->input.data != nullptr) std::free(data->input.data);
  if (data->output.data != nullptr) std::free(data->output.data);
  std::free(data);
}

}  // namespace data
