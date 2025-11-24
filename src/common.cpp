#include "common.hpp"

#include <iomanip>

ProgressBar::ProgressBar(const std::string &prefix, size_t total)
    : prefix_(prefix), total_(total), current_(0), last_percent_(-1) {
  update(0);
}

void ProgressBar::update(size_t current) {
  current_ = current;
  int percent = static_cast<int>((static_cast<float>(current_) / total_) * 100);

  if (percent != last_percent_) {
    last_percent_ = percent;
    int pos = static_cast<int>(width * current_ / total_);

    std::cout << "\r" << prefix_ << "[";
    for (int i = 0; i < width; ++i) {
      if (i < pos)
        std::cout << "=";
      else if (i == pos)
        std::cout << ">";
      else
        std::cout << " ";
    }
    std::cout << "] " << std::fixed << std::setprecision(1)
              << (static_cast<float>(current_) / total_ * 100.0) << "%"
              << std::flush;
  }
}

void ProgressBar::finish(bool newline) {
  update(total_);
  if (newline) std::cout << std::endl;
}