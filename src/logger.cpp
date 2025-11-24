#include "logger.hpp"

namespace logger {

Log::Log(Event event, EventType event_type, uint64_t time,
         uint64_t timing_calls)
    : event(event),
      event_type(event_type),
      time(time),
      timing_calls(timing_calls) {}

// MUST avoid vec realloc during measurement
// Modify default constructor to reserve space for all events
Logger::Logger() : logs({}) { logs.reserve(MAX_LOGS * 2); }

Logger &Logger::get_instance() {
  static Logger instance;
  return instance;
}

void Logger::log_time(const Event event, const EventType event_type) {
  uint64_t calls = timing::calls;
  uint64_t time = timing::stop(start);
  auto log = Log(event, event_type, time,
                 event_type == EventType::START ? calls : calls + 1);
  logs.push_back(log);
}

void Logger::log_inst(const size_t inst) { ops += inst; }

void Logger::log_bytes(const size_t bytes) { mem += bytes; }

std::vector<Log> Logger::get_logs() { return logs; }

// Note that this does not work with recursion
std::vector<uint64_t> Logger::get_measurements(uint64_t overhead) {
  std::vector<uint64_t> m(EVENT_COUNT, 0);
  std::vector<bool> matched(logs.size(), false);  // sanity check

  for (size_t i = 0; i < logs.size(); i++) {
    assert(logs[i].event_type == EventType::START || matched[i]);
    if (logs[i].event_type == EventType::END) {
      continue;
    }

    for (size_t j = i + 1; j < logs.size(); j++) {
      if (logs[j].event_type == EventType::END &&
          logs[j].event == logs[i].event) {
        matched[i] = true;
        matched[j] = true;

        uint64_t time = logs[j].time - logs[i].time;
        uint64_t oh = overhead * (logs[j].timing_calls - logs[i].timing_calls);
        m[static_cast<size_t>(logs[i].event)] += time > oh ? time - oh : 0;
        break;
      }
    }
    assert(matched[i]);
  }

  return m;
}

uint64_t Logger::get_inst() { return ops; }

uint64_t Logger::get_memory() { return mem; }

void Logger::reset() {
  logs.clear();
  ops = 0;
  mem = 0;
  start = timing::start();
}

}  // namespace logger