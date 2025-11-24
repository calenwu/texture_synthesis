#pragma once

#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "timing.hpp"

#define MAX_LOGS 256

enum class Event : uint8_t {
  ALLOC,
  FREE,
  PYRAMID,
  CONV,
  PRECOMPUTE,
  MATCH,
  SYNTHESIS,
  EVENT_COUNT,  // Just for counting
};
constexpr size_t EVENT_COUNT = static_cast<size_t>(Event::EVENT_COUNT);

inline const std::string &to_string(Event event) {
  static const std::unordered_map<Event, std::string> map = {
      {Event::ALLOC, "alloc"},           {Event::FREE, "free"},
      {Event::PYRAMID, "pyramid"},       {Event::CONV, "conv"},
      {Event::PRECOMPUTE, "precompute"}, {Event::MATCH, "match"},
      {Event::SYNTHESIS, "synthesis"},
  };

  auto it = map.find(event);
  if (it != map.end()) return it->second;
  static const std::string unknown = "unknown";
  return unknown;
}

enum class EventType : uint8_t { START, END };

namespace logger {

#ifdef LOGGING
#define log_event(event, event_type) \
  logger::Logger::get_instance().log_time(event, event_type)
#define log_mem(bytes) logger::Logger::get_instance().log_bytes(bytes)
#define log_ops(ops) logger::Logger::get_instance().log_inst(ops)
#else
#define log_event(event, event_type) (void)0
#define log_mem(bytes) (void)0
#define log_ops(ops) (void)0
#endif

class Log {
 public:
  Event event;
  EventType event_type;
  uint64_t time;
  uint64_t timing_calls;

  Log(Event event, EventType type, uint64_t time, uint64_t timing_calls);
};

class Logger {
 private:
  std::vector<Log> logs;
  timing::Counter start;
  size_t ops;
  size_t mem;

  // Modify constructor
  Logger();
  // Copy constructor
  Logger(const Logger &) = delete;
  // Copy assignment
  Logger &operator=(const Logger &) = delete;
  // Move constructor
  Logger(Logger &&) = delete;
  // Move assignment
  Logger &operator=(Logger &&) = delete;

 public:
  static Logger &get_instance();

  void log_time(const Event event, const EventType event_type);
  void log_inst(const size_t inst);
  void log_bytes(const size_t bytes);
  std::vector<Log> get_logs();
  std::vector<uint64_t> get_measurements(uint64_t overhead);
  uint64_t get_inst();
  uint64_t get_memory();
  void reset();
};

}  // namespace logger