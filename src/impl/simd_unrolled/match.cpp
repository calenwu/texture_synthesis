#include "impl/simd_unrolled/match.hpp"

#include <limits>

#include "simde/x86/avx.h"
#include "simde/x86/avx2.h"

namespace simd_unrolled {

int32_t match_neighborhood(const indexing::neighborhood_t *neighborhood,
                           const indexing::neighborhood_t *neighborhood_s) {
  assert(neighborhood->size == neighborhood_s->size);

  simde__m256i distance_epi32 = simde_mm256_setzero_si256();
  size_t i = 0;

  // Process 32 elements at a time using unrolled SIMD
  for (; i + 32 <= neighborhood->size; i += 32) {
    // First batch of 8
    simde__m128i a_u8_1 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood->data[i]));
    simde__m256i a_1 = simde_mm256_cvtepu8_epi32(a_u8_1);
    simde__m128i b_u8_1 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood_s->data[i]));
    simde__m256i b_1 = simde_mm256_cvtepu8_epi32(b_u8_1);

    // Second batch of 8
    simde__m128i a_u8_2 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood->data[i + 8]));
    simde__m256i a_2 = simde_mm256_cvtepu8_epi32(a_u8_2);
    simde__m128i b_u8_2 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood_s->data[i + 8]));
    simde__m256i b_2 = simde_mm256_cvtepu8_epi32(b_u8_2);

    // Third batch of 8
    simde__m128i a_u8_3 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood->data[i + 16]));
    simde__m256i a_3 = simde_mm256_cvtepu8_epi32(a_u8_3);
    simde__m128i b_u8_3 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood_s->data[i + 16]));
    simde__m256i b_3 = simde_mm256_cvtepu8_epi32(b_u8_3);

    // Fourth batch of 8
    simde__m128i a_u8_4 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood->data[i + 24]));
    simde__m256i a_4 = simde_mm256_cvtepu8_epi32(a_u8_4);
    simde__m128i b_u8_4 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood_s->data[i + 24]));
    simde__m256i b_4 = simde_mm256_cvtepu8_epi32(b_u8_4);

    // Process all batches
    simde__m256i diff_1 = simde_mm256_sub_epi32(a_1, b_1);
    simde__m256i diff_2 = simde_mm256_sub_epi32(a_2, b_2);
    simde__m256i diff_3 = simde_mm256_sub_epi32(a_3, b_3);
    simde__m256i diff_4 = simde_mm256_sub_epi32(a_4, b_4);

    simde__m256i sq_1 = simde_mm256_mullo_epi32(diff_1, diff_1);
    simde__m256i sq_2 = simde_mm256_mullo_epi32(diff_2, diff_2);
    simde__m256i sq_3 = simde_mm256_mullo_epi32(diff_3, diff_3);
    simde__m256i sq_4 = simde_mm256_mullo_epi32(diff_4, diff_4);

    // Accumulate results
    distance_epi32 = simde_mm256_add_epi32(distance_epi32, sq_1);
    distance_epi32 = simde_mm256_add_epi32(distance_epi32, sq_2);
    distance_epi32 = simde_mm256_add_epi32(distance_epi32, sq_3);
    distance_epi32 = simde_mm256_add_epi32(distance_epi32, sq_4);
  }

  // Process remaining elements in batches of 8
  for (; i + 8 <= neighborhood->size; i += 8) {
    simde__m128i a_u8 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood->data[i]));
    simde__m256i a = simde_mm256_cvtepu8_epi32(a_u8);
    simde__m128i b_u8 = simde_mm_loadl_epi64(
        reinterpret_cast<const simde__m128i *>(&neighborhood_s->data[i]));
    simde__m256i b = simde_mm256_cvtepu8_epi32(b_u8);

    simde__m256i diff = simde_mm256_sub_epi32(a, b);
    simde__m256i sq = simde_mm256_mullo_epi32(diff, diff);
    distance_epi32 = simde_mm256_add_epi32(distance_epi32, sq);
  }

  // Horizontal sum of the squared differences
  int32_t buf[8];
  simde_mm256_storeu_si256(reinterpret_cast<simde__m256i *>(buf),
                           distance_epi32);
  int32_t distance =
      buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];

  // Handle remaining elements
  for (; i < neighborhood->size; ++i) {
    int32_t diff = static_cast<int32_t>(neighborhood->data[i]) -
                   static_cast<int32_t>(neighborhood_s->data[i]);
    distance += diff * diff;
  }

  return distance;
}

indexing::pixel_t find_best_match(indexing::neighborhood_t **neighborhoods,
                                  const data::texture_uint8 *pyramid,
                                  const data::texture_uint8 *pyramid_s,
                                  const size_t n_layers, const size_t L,
                                  const int xs, const int ys) {
  const data::texture_uint8 *layer = &pyramid[L];
  const size_t w = layer->w, h = layer->h;
  int32_t best_distance = std::numeric_limits<int32_t>::max();
  indexing::pixel_t best_match;

  const indexing::neighborhood_t Ns =
      indexing::build_neighborhood(pyramid_s, n_layers, L, xs, ys);
  for (size_t y = 0; y < h; ++y) {
    for (size_t x = 0; x < w; ++x) {
      const indexing::neighborhood_t *Na = &neighborhoods[L][y * w + x];
      const int32_t distance = match_neighborhood(Na, &Ns);

      if (distance < best_distance) {
        best_distance = distance;
        best_match.r = GET(layer, x, y, 0);
        best_match.g = GET(layer, x, y, 1);
        best_match.b = GET(layer, x, y, 2);
      }
    }
  }

  return best_match;
}

}  // namespace simd_unrolled