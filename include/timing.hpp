#pragma once

#ifndef WIN32
#include <sys/time.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if defined(__x86_64__)
#include "tsc_x86.hpp"
#elif defined(__aarch64__)
#include "kperf.hpp"
#endif

#include "common.hpp"

namespace timing {

inline uint64_t calls = 0;  // C++17 global init

#if defined(__x86_64__)
using Counter = uint64_t;
#elif defined(__aarch64__)
using Counter = performance_counters;
#endif

void init();
Counter start();
uint64_t stop(Counter start);

Counter stop_counter(Counter start);
uint64_t get_cycles(Counter counter);

}  // namespace timing
