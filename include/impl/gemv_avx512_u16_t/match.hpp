#pragma once

#include "common.hpp"
#include "impl/gemv_avx512_u16_t/neighborhood.hpp"

namespace gemv_avx512_u16_t {

size_t u16_gemv_argmin_36(const uint16_t *A, const uint16_t *x,
                          const int32_t *y, const size_t N, const size_t Nld);

size_t u16_gemv_argmin_63(const uint16_t *A, const uint16_t *x,
                          const int32_t *y, const size_t N, const size_t Nld);

template <bool BASE>
inline void save_best_match(const neighbor_mat_t n,
                            const data::texture_uint8 layer,
                            data::texture_uint8 layer_s,
                            const data::texture_uint8 upper_s, const int xs,
                            const int ys) {
  const size_t w = layer.w, h = layer.h;
  const size_t ws = layer_s.w, hs = layer_s.h;

  if (xs >= 2 && xs < (int)ws - 2 && ys >= 2 && ys < (int)hs - 2) {
    build_neighborhood<BASE, false, false>(n_vec.data, layer_s, upper_s, xs, ys,
                                           1);
  } else {
    build_neighborhood<BASE, true, false>(n_vec.data, layer_s, upper_s, xs, ys,
                                          1);
  }

  size_t argmin;
  if constexpr (BASE) {
    argmin = u16_gemv_argmin_36(n.data, n_vec.data, n.norms, w * h, n.Nld);
  } else {
    argmin = u16_gemv_argmin_63(n.data, n_vec.data, n.norms, w * h, n.Nld);
  }

  const size_t x_argmin = argmin % w;
  const size_t y_argmin = argmin / w;
  const size_t out_idx = IDX(ws, xs, ys, 0),
               in_idx = IDX(w, x_argmin, y_argmin, 0);

  layer_s.data[out_idx + 0] = layer.data[in_idx + 0];
  layer_s.data[out_idx + 1] = layer.data[in_idx + 1];
  layer_s.data[out_idx + 2] = layer.data[in_idx + 2];
}

}  // namespace gemv_avx512_u16_t