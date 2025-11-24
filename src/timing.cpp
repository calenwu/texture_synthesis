#include "timing.hpp"

namespace timing {

#if defined(__x86_64__)
void init() { init_tsc(); }

Counter start() {
  calls++;
  return static_cast<uint64_t>(start_tsc());
}

uint64_t stop(Counter start) {
  calls++;
  return static_cast<uint64_t>(stop_tsc((myInt64)start));
}

Counter stop_counter(Counter start) {
  // TODO: Implement other counters for x86
  calls++;
  return static_cast<uint64_t>(stop_tsc((myInt64)start));
}

uint64_t get_cycles(Counter counter) { return counter; }

#elif defined(__aarch64__)
void init() { kperf_init(); }

Counter start() {
  calls++;
  return (Counter)kperf_get_counters();
}

uint64_t stop(Counter start) {
  calls++;
  Counter end = kperf_get_counters();
  return static_cast<uint64_t>(end.cycles - start.cycles);
}

Counter stop_counter(Counter start) {
  calls++;
  Counter end = kperf_get_counters();
  return {end.cycles - start.cycles};
}

uint64_t get_cycles(Counter counter) {
  return static_cast<uint64_t>(counter.cycles);
}

#endif

}  // namespace timing