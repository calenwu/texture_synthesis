#include "registry.hpp"

namespace registry {

Registry &Registry::get_instance() {
  static Registry instance;
  return instance;
}

void Registry::register_baseline(func_t baseline_func) {
  baseline = baseline_func;
}

func_t Registry::get_baseline() const {
  if (!baseline) throw std::runtime_error("Baseline function is not set.");
  return baseline;
}

void Registry::register_analysis(const size_t class_id, func_t func) {
  analysis[class_id] = func;
}

func_t Registry::get_analysis(const size_t class_id) const {
  auto it = analysis.find(class_id);
  assert(it != analysis.end());
  return it->second;
}

void Registry::register_impl(const std::string &name, size_t class_id,
                             func_t func) {
  impls[name] = std::make_pair(func, class_id);
}

func_t Registry::get_impl(const std::string &name) const {
  if (name == "Baseline") return get_baseline();

  auto it = impls.find(name);
  assert(it != impls.end());
  return it->second.first;
}

size_t Registry::get_class(const std::string &name) const {
  if (name == "Baseline") return 0;

  auto it = impls.find(name);
  assert(it != impls.end());
  return it->second.second;
}

std::map<std::string, std::pair<func_t, size_t>>::iterator Registry::begin() {
  return impls.begin();
}

std::map<std::string, std::pair<func_t, size_t>>::iterator Registry::end() {
  return impls.end();
}

}  // namespace registry
