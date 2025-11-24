#include "measure.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>

#include "logger.hpp"
#include "timing.hpp"

#ifdef LIKWID_PERFMON
#include <likwid-marker.h>
#define MAX_NUM_EVENTS 6 // L2CACHE
#else
#define LIKWID_MARKER_INIT
#define LIKWID_MARKER_REGISTER(regionTag)
#define LIKWID_MARKER_RESET(regionTag)
#define LIKWID_MARKER_START(regionTag)
#define LIKWID_MARKER_STOP(regionTag)
#define LIKWID_MARKER_CLOSE
#define LIKWID_MARKER_GET(regionTag, nevents, events, time, count)
#define MAX_NUM_EVENTS 0
#endif

#define CALIBRATE_CYCLES 1e10
#define MEASURE_CYCLES 2e10
#define OVERHEAD_RUNS 1e6

namespace measure {

static uint64_t overhead = 0;  // Local overhead variable

data::param_list default_bench_cases() {
  data::param_list bench_cases;

  // bench_cases.push_back(
  //     {"16",
  //      {data::params_t{16, 16, 16, 16, 2, std::mt19937(42),
  //                      std::uniform_int_distribution<uint8_t>(0, 255)}}});
  bench_cases.push_back(
      {"32",
       {data::params_t{32, 32, 32, 32, 3, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  bench_cases.push_back(
      {"48",
       {data::params_t{48, 48, 48, 48, 3, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  bench_cases.push_back(
      {"64",
       {data::params_t{64, 64, 64, 64, 4, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  bench_cases.push_back(
      {"96",
       {data::params_t{96, 96, 96, 96, 5, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});
  bench_cases.push_back(
      {"128",
       {data::params_t{128, 128, 128, 128, 6, std::mt19937(42),
                       std::uniform_int_distribution<uint8_t>(0, 255)}}});

  return bench_cases;
}

constexpr size_t CACHE_SIZE = 64 * 1024 * 1024; // 64 MiB (7950x L3)
std::vector<char> cache_buffer(CACHE_SIZE);

void thrash_cache() {
  for (size_t i = 0; i < CACHE_SIZE; i += 64) {
    cache_buffer[i] += 1;
  }
}

size_t calibrate(data::params_t &params, registry::func_t func) {
  size_t num_runs = 1;

#ifdef CALIBRATE
  auto &l = logger::Logger::get_instance();
  auto input = data::random(params);
  double multiplier = 1.0;

  do {
    uint64_t cycles = 0;
    for (size_t i = 0; i < num_runs; i++) {
#ifdef COLD_CACHE
      thrash_cache();
#endif

      l.reset();
      auto start = timing::start();
      func(input);
      cycles += timing::stop(start);
    }

    multiplier = CALIBRATE_CYCLES / cycles;
    num_runs = static_cast<size_t>(num_runs * multiplier);
  } while (multiplier > 2);

  num_runs = std::max(
      1UL, static_cast<size_t>(num_runs * (MEASURE_CYCLES / CALIBRATE_CYCLES)));
#else
  num_runs = 16;
#endif

  return num_runs;
}

void measure_overhead() {
  auto start = timing::start();
  for (size_t i = 0; i < OVERHEAD_RUNS; i++) {
    timing::stop(start);
  }
  overhead = timing::stop(start) / OVERHEAD_RUNS;
}

measurement_result measure(data::params_t &params, registry::func_t func) {
  std::cout << "Calibrating number of runs... " << std::endl;
  size_t num_runs = calibrate(params, func);
  std::cout << "Executing " << num_runs << " runs." << std::endl;

  auto &l = logger::Logger::get_instance();
  auto input = data::random(params);
  auto mes = measurement_result();
  ProgressBar progress("Running measurements: ", num_runs);
  for (size_t i = 0; i < num_runs; i++) {
    progress.update(i);
#ifdef COLD_CACHE
    thrash_cache();
#endif

    l.reset();
    uint64_t start_timing_calls = timing::calls;
    LIKWID_MARKER_RESET("compute");
    LIKWID_MARKER_START("compute");
    auto start = timing::start();
    func(input);
    auto end = timing::stop_counter(start);
    LIKWID_MARKER_STOP("compute");

    mes.cycles += timing::get_cycles(end);
    mes.cycles -= overhead * (timing::calls - start_timing_calls);

    int nevents = MAX_NUM_EVENTS;
    double events[MAX_NUM_EVENTS];
    LIKWID_MARKER_GET("compute", &nevents, events, nullptr, nullptr);

    auto m = l.get_measurements(overhead);
    mes.ops += l.get_inst();
    // L2 miss rate at /usr/local/share/likwid/perfgroups/zen4/L2CACHE.txt
    mes.misses += (events[0] + events[1] + events[2] + events[3]) - (events[4] + events[1]);
    mes.mem_bytes += l.get_memory();
    for (size_t j = 0; j < m.size(); j++) {
      mes.splits[j] += m[j];
    }
  }
  progress.finish();
  std::cout << std::endl;
  data::free(input);

  mes.cycles /= num_runs;
  mes.ops /= num_runs;
  mes.misses /= num_runs;
  mes.mem_bytes /= num_runs;
  for (size_t i = 0; i < EVENT_COUNT; i++) {
    mes.splits[i] /= num_runs;
  }

  return mes;
};

std::vector<measurement_result> run_impl(const data::param_list &bench_cases,
                                         const std::string &impl_name) {
  auto impl = registry::Registry::get_instance().get_impl(impl_name);
  std::vector<measurement_result> results;

  std::cout << " - Benchmarking: [" << impl_name << "]\n" << std::endl;

  for (auto [test_name, params] : bench_cases) {
    std::cout << "Test Case: [" << test_name << "]" << std::endl;
    results.push_back(measure(params, impl));
  }

  return results;
};

size_t analyze(data::params_t &params, registry::func_t func) {
  auto &l = logger::Logger::get_instance();
  auto input = data::random(params);
  l.reset();

  func(input);

  data::free(input);
  return l.get_inst();
};

std::vector<size_t> run_analysis(const data::param_list &bench_cases,
                                 const size_t class_id) {
  auto impl = registry::Registry::get_instance().get_analysis(class_id);
  std::vector<size_t> results;

  std::cout << " - Analyzing: [" << class_id << "]\n" << std::endl;

  for (auto [test_name, params] : bench_cases) {
    std::cout << "Test Case: [" << test_name << "]" << std::endl;
    results.push_back(analyze(params, impl));
  }
  std::cout << std::endl;

  return results;
};

void write_csv_data(std::ofstream &perf_file, const std::string &impl_name,
                    const std::string &test_name, const data::params_t &params,
                    const measurement_result &result) {
#ifndef DEBUG
  perf_file << impl_name << "," << test_name << "," << params.input_w << ","
            << params.input_h << "," << params.output_w << ","
            << params.output_h << "," << result.cycles << "," << result.ops
            << "," << result.misses << "," << result.mem_bytes << ",";
  for (size_t i = 0; i < EVENT_COUNT; i++) {
    perf_file << result.splits[i] << ",";
  }
  perf_file << std::endl;
#endif
}

std::string speedup_color(double speedup) {
  if (std::abs(speedup - 1.0) <= 0.1) {
    return "\033[37m";  // White
  } else if (speedup > 1.0) {
    return "\033[32m";  // Green
  } else {
    return "\033[31m";  // Red
  }
};

void run_all(const data::param_list &bench_cases) {
  LIKWID_MARKER_INIT;
  LIKWID_MARKER_REGISTER("compute");
  LIKWID_MARKER_START(
      "compute");  // start and stop one so that first reset doesnt fail
  LIKWID_MARKER_STOP("compute");
  std::cout << "\n[+] Measuring all implementations [+]\n" << std::endl;

  // Open file for writing performance data
  std::ofstream perf_file("data/performance_data.csv");
#ifndef DEBUG
  if (!perf_file.is_open()) {
    std::cerr << "Error: Could not open data/performance_data.csv for writing"
              << std::endl;
    return;
  }

  // Write CSV header
  perf_file << "implementation,test_case,input_width,input_height,output_width,"
               "output_height,cycles,ops,misses,mem_bytes,";
  for (size_t i = 0; i < EVENT_COUNT; i++) {
    perf_file << to_string(static_cast<Event>(i)) << ",";
  }
  perf_file << std::endl;
#endif

#ifdef OVERHEAD
  measure_overhead();  // ugly, but passing overhead around is worse
  std::cout << "Overhead: " << overhead << " cycles per logging call.\n"
            << std::endl;
#endif

  // Analyze runs
  std::unordered_map<size_t, std::vector<size_t>> analysis_results;
  analysis_results[0] = run_analysis(bench_cases, 0);  // baseline class
  for (const auto &[impl_name, impl] : registry::Registry::get_instance()) {
    const auto class_id = impl.second;
    if (analysis_results.find(class_id) != analysis_results.end()) continue;
    analysis_results[class_id] = run_analysis(bench_cases, class_id);
  }

  // Write baseline data
  auto base_results = run_impl(bench_cases, "Baseline");
  auto class_id = registry::Registry::get_instance().get_class("Baseline");
  for (size_t i = 0; i < bench_cases.size(); i++) {
    const auto &[test_name, params] = bench_cases[i];
    base_results[i].ops = analysis_results[class_id][i];
    write_csv_data(perf_file, "Baseline", test_name, params, base_results[i]);
  }

  // Write implementation data
  for (const auto &[impl_name, impl] : registry::Registry::get_instance()) {
    auto results = run_impl(bench_cases, impl_name);
    const auto class_id = impl.second;

    for (size_t i = 0; i < bench_cases.size(); i++) {
      const auto &[test_name, params] = bench_cases[i];
      results[i].ops = analysis_results[class_id][i];
      write_csv_data(perf_file, impl_name, test_name, params, results[i]);
    }

    std::cout << std::setprecision(2) << std::fixed;
#ifdef LOGGING
    for (size_t split_idx = 0; split_idx < EVENT_COUNT; split_idx++) {
      std::cout << to_string(static_cast<Event>(split_idx)) << ":" << std::endl;
      for (size_t i = 0; i < bench_cases.size(); i++) {
        auto base_cycles = base_results[i].splits[split_idx];
        auto impl_cycles = results[i].splits[split_idx];
        double speedup = static_cast<double>(base_cycles) / impl_cycles;
        double percent = (100. * impl_cycles) / results[i].cycles;

        std::cout << "  [" << std::setw(15) << std::left
                  << bench_cases[i].first + "]" << speedup_color(speedup)
                  << std::setw(8) << std::right << speedup << "x\033[0m "
                  << std::setw(8) << std::right << percent << "%" << std::endl;
      }
    }
#else
    for (size_t i = 0; i < bench_cases.size(); i++) {
      auto base_cycles = base_results[i].cycles;
      auto impl_cycles = results[i].cycles;
      double speedup = static_cast<double>(base_cycles) / impl_cycles;

      std::cout << "  [" << std::setw(15) << std::left
                << bench_cases[i].first + "]" << speedup_color(speedup)
                << std::setw(8) << std::right << speedup << "x\033[0m"
                << std::endl;
    }
#endif
    std::cout << std::endl;
  }

#ifndef DEBUG
  perf_file.close();
  std::cout << "Performance data written to data/performance_data.csv"
            << std::endl;
#endif

  LIKWID_MARKER_CLOSE;
};

}  // namespace measure