#pragma once

#include "common.hpp"
#include "logger.hpp"

#define ALIGNMENT 64  // align to cache line

namespace allocator {

template <typename T>
T *alloc(size_t n) {
  const size_t bytes = n * sizeof(T);
  log_event(Event::ALLOC, EventType::START);

#ifdef ALIGN_ALLOC
  // Round up to the nearest multiple of ALIGNMENT, must be a power of 2
  const size_t aligned_bytes = (bytes + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
  log_mem(aligned_bytes);
  T *ptr = static_cast<T *>(aligned_alloc(ALIGNMENT, aligned_bytes));
  assert((size_t)ptr % ALIGNMENT == 0);
#else
  log_mem(bytes);
  T *ptr = static_cast<T *>(malloc(bytes));
#endif

  assert(ptr != nullptr);
  log_event(Event::ALLOC, EventType::END);
  return ptr;
}

template <typename T>
T *calloc(size_t n) {
  T *ptr = alloc<T>(n);
  memset(ptr, 0, n * sizeof(T));
  return ptr;
}

template <typename T>
T *valloc(size_t n, T value) {
  T *ptr = alloc<T>(n);
  for (size_t i = 0; i < n; i++) {
    ptr[i] = value;
  }
  return ptr;
}

}  // namespace allocator
