#pragma once

#include "common.hpp"
#include "data.hpp"
#include "registry.hpp"

namespace measure {

struct measurement_result {
  uint64_t cycles;
  uint64_t ops;
  uint64_t misses;
  uint64_t mem_bytes;
  std::vector<uint64_t> splits;

  measurement_result()
      : cycles(0), ops(0), misses(0), mem_bytes(0), splits(EVENT_COUNT, 0) {}
};

data::param_list default_bench_cases();

measurement_result measure(data::params_t &params, registry::func_t func);

std::vector<measurement_result> run_impl(const data::param_list &bench_cases,
                                         const std::string &impl_name);

void run_all(const data::param_list &bench_cases);

}  // namespace measure