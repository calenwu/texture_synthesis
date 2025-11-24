#include "test.hpp"

namespace test {

#define EPS 0
#define REPEATS 10

data::param_list default_test_cases() {
  data::param_list test_cases;

  test_cases.push_back(
      {"Small",
       {data::params_t{8, 8, 8, 8, 2, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  test_cases.push_back(
      {"Medium-Large",
       {data::params_t{64, 64, 64, 64, 4, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  test_cases.push_back(
      {"Rectangle Input",
       {data::params_t{8, 16, 8, 8, 2, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  test_cases.push_back(
      {"Rectangle Output",
       {data::params_t{8, 8, 32, 16, 2, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  test_cases.push_back(
      {"Rectangle",
       {data::params_t{8, 16, 32, 16, 2, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  test_cases.push_back(
      {"Non power of 2",
       {data::params_t{12, 12, 20, 20, 2, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  test_cases.push_back(
      {"Overflow",
       {data::params_t{16, 16, 16, 16, 4, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(255, 255)}}});

  return test_cases;
}

bool compare(data::params_t &params, const registry::func_t a,
             const registry::func_t b) {
  auto params_copy = params;  // Copy params to preserve the RNG state
  auto data_a = data::random(params);
  auto data_b = data::random(params_copy);

  a(data_a);
  b(data_b);

  uint64_t delta = 0;
  for (size_t i = 0; i < 3 * params.output_h * params.output_w; i++) {
    delta +=
        (uint64_t)std::abs(data_a->output.data[i] - data_b->output.data[i]);

    if (delta > EPS) {
      data::free(data_a);
      data::free(data_b);
      return false;
    }
  }

  data::free(data_a);
  data::free(data_b);
  return true;
}

void run_impl(const data::param_list &test_cases,
              const std::string &impl_name) {
  const auto baseline = registry::Registry::get_instance().get_baseline();
  const auto impl = registry::Registry::get_instance().get_impl(impl_name);
  bool passed = true;

  std::cout << "\n - Running test cases for: [" << impl_name << "]"
            << std::endl;

  for (auto [test_name, params] : test_cases) {
    std::cout << "\nTest Case: [" << test_name << "]" << std::endl;
    int correct = 0;

    ProgressBar progress("Progress: ", REPEATS);
    for (size_t i = 0; i < REPEATS; i++) {
      progress.update(i);
      correct += (int)compare(params, baseline, impl);
    }
    progress.finish();

    if (correct != REPEATS) {
      std::cout << "\033[31m[" << impl_name << "] Failed test case: '"
                << test_name << "'\033[0m" << std::endl;
      passed = false;
    } else {
      std::cout << "\033[32m[" << impl_name << "] Passed test case: '"
                << test_name << "'\033[0m" << std::endl;
    }
  }

  if (passed) {
    std::cout << "\n\033[32m[" << impl_name << "] All test cases passed!\033[0m"
              << std::endl;
  }
}

void run_all(const data::param_list &test_cases) {
  auto &r = registry::Registry::get_instance();

  std::cout << "\n[+] Running all test cases [+]" << std::endl;

  for (const auto &[impl_name, impl] : r) {
    run_impl(test_cases, impl_name);
  }
}

}  // namespace test