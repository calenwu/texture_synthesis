#pragma once

#include <map>

#include "common.hpp"
#include "data.hpp"

namespace registry {

using func_t = void (*)(data::data_t *);

// Registry implemented as singleton
class Registry {
 private:
  func_t baseline = nullptr;
  std::map<size_t, func_t> analysis;
  std::map<std::string, std::pair<func_t, size_t>> impls;

  // Default constructor
  Registry() = default;
  // Copy constructor
  Registry(const Registry &) = delete;
  // Copy assignment
  Registry &operator=(const Registry &) = delete;
  // Move constructor
  Registry(Registry &&) = delete;
  // Move assignment
  Registry &operator=(Registry &&) = delete;

 public:
  static Registry &get_instance();

  void register_baseline(func_t baseline_func);
  func_t get_baseline() const;

  void register_analysis(const size_t class_id, func_t func);
  func_t get_analysis(const size_t class_id) const;

  void register_impl(const std::string &name, const size_t class_id,
                     func_t func);
  func_t get_impl(const std::string &name) const;
  size_t get_class(const std::string &name) const;

  // TODO: Add size method
  std::map<std::string, std::pair<func_t, size_t>>::iterator begin();
  std::map<std::string, std::pair<func_t, size_t>>::iterator end();
};

}  // namespace registry
