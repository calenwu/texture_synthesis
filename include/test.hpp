#pragma once

#include "common.hpp"
#include "data.hpp"
#include "registry.hpp"

namespace test {

data::param_list default_test_cases();

bool compare(data::params_t &params, const registry::func_t a,
             const registry::func_t b);

void run_impl(const data::param_list &test_cases, const std::string &impl_name);

void run_all(const data::param_list &test_cases);

}  // namespace test