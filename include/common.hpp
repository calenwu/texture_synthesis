#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#define SIMDE_ENABLE_NATIVE_ALIASES

class ProgressBar {
 public:
  ProgressBar(const std::string &prefix = "", size_t total = 100);

  void update(size_t current);
  void finish(bool newline = true);

 private:
  std::string prefix_;
  size_t total_;
  size_t current_;
  int last_percent_;
  static constexpr int width = 50;
};
