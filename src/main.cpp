#include <iostream>

#include "image/image.hpp"
#include "impl/analysis/baseline_precomp/algo.hpp"
#include "impl/analysis/gemv/algo.hpp"
#include "impl/analysis/matrix/algo.hpp"
#include "impl/baseline_precomp/algo.hpp"
#include "impl/conv/algo.hpp"
#include "impl/conv_interleaved_avx/algo.hpp"
#include "impl/conv_planar_avx/algo.hpp"
#include "impl/gemv/algo.hpp"
#include "impl/gemv_avx2/algo.hpp"
#include "impl/gemv_avx2_t/algo.hpp"
#include "impl/gemv_avx2_u16/algo.hpp"
#include "impl/gemv_avx2_u16_t/algo.hpp"
#include "impl/gemv_avx512/algo.hpp"
#include "impl/gemv_avx512_t/algo.hpp"
#include "impl/gemv_avx512_u16/algo.hpp"
#include "impl/gemv_avx512_u16_t/algo.hpp"
#include "impl/gemv_ilp/algo.hpp"
#include "impl/ilp/algo.hpp"
#include "impl/indexing/algo.hpp"
#include "impl/matrix/algo.hpp"
#include "impl/matrix_avx2/algo.hpp"
#include "impl/matrix_avx512/algo.hpp"
#include "impl/matrix_ilp/algo.hpp"
#include "impl/simd/algo.hpp"
#include "impl/simd_unrolled/algo.hpp"
#include "measure.hpp"
#include "registry.hpp"
#include "test.hpp"

void demo(char *filepath, registry::func_t run) {
  data::data_t *d = new data::data_t;
  image::read_image(filepath, &d->input);
  d->output.h = 2 * d->input.h;
  d->output.w = 2 * d->input.w;
  d->n_layers = 4;
  d->output.data =
      (uint8_t *)malloc(d->output.h * d->output.w * 3 * sizeof(uint8_t));

  std::cout << "\n[+] Running Demo [+]" << std::endl;
  run(d);
  image::write_image("out.png", &d->output);
}

int main(int argc, char *argv[]) {
  // Setup: register implementations
  auto &r = registry::Registry::get_instance();
  r.register_baseline(baseline_precomp::run);
  r.register_analysis(0, baseline_precomp_analysis::run);
  r.register_analysis(1, matrix_analysis::run);
  r.register_analysis(2, gemv_analysis::run);
  r.register_impl("ILP", 0, ilp::run);
  r.register_impl("SIMD", 0, simd::run);
  r.register_impl("SIMD Unrolled", 0, simd_unrolled::run);
  r.register_impl("Matrix", 1, matrix::run);
  r.register_impl("Matrix ILP", 1, matrix_ilp::run);
  r.register_impl("Matrix AVX2", 1, matrix_avx2::run);
  r.register_impl("Matrix AVX512", 1, matrix_avx512::run);
  r.register_impl("GEMV", 2, gemv::run);
  r.register_impl("GEMV ILP", 2, gemv_ilp::run);
  r.register_impl("GEMV AVX2", 2, gemv_avx2::run);
  r.register_impl("GEMV AVX2 U16", 2, gemv_avx2_u16::run);
  r.register_impl("GEMV AVX2 T", 2, gemv_avx2_t::run);
  r.register_impl("GEMV AVX2 U16 T", 2, gemv_avx2_u16_t::run);
  r.register_impl("GEMV AVX512", 2, gemv_avx512::run);
  r.register_impl("GEMV AVX512 U16", 2, gemv_avx512_u16::run);
  r.register_impl("GEMV AVX512 T", 2, gemv_avx512_t::run);
  r.register_impl("GEMV AVX512 U16 T", 2, gemv_avx512_u16_t::run);
  // r.register_impl("Conv", conv::run);
  // r.register_impl("Indexing", indexing::run);
  timing::init();

  if (argc > 1 && std::string(argv[1]) == "--test") {
    // Run tests
    auto test_cases = test::default_test_cases();
    test::run_all(test_cases);
  } else if (argc > 2 && std::string(argv[1]) == "--demo") {
    // Run demo with specified file path
    demo(argv[2], r.get_baseline());
  } else {
    // Benchmark performance
    auto bench_cases = measure::default_bench_cases();
    measure::run_all(bench_cases);
  }

  return 0;
}
