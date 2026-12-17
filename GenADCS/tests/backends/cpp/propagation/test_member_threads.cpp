#include "propagation/member_threads.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace {
using omni::propagation::run_members;
const auto quiet = [](std::size_t) {};

void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

// Every member takes every step once and in order.
void all_steps(std::size_t members, std::size_t threads) {
  constexpr std::size_t steps = 1000;
  std::vector<std::size_t> taken(members, 0);
  std::size_t last = 0;
  run_members(
      members, steps, threads,
      [&](std::size_t m, std::size_t k) {
        if (taken[m] != k)
          throw std::runtime_error("step out of order");
        ++taken[m];
      },
      [&](std::size_t done) {
        check(done >= last, "the step count went down");
        last = done;
      });
  for (const auto count : taken)
    check(count == steps, "missing steps");
  check(last == members * steps, "the last poll does not see every step");
}

// The earliest step wins, then the lowest member, for any thread count.
void first_failure(std::size_t threads) {
  std::string message;
  try {
    run_members(
        8, 1000, threads,
        [](std::size_t m, std::size_t k) {
          if ((m == 1 && k == 700) || (m >= 4 && m <= 6 && k == 300))
            throw std::runtime_error(std::to_string(m) + " at " + std::to_string(k));
        },
        quiet);
  } catch (const std::runtime_error &error) {
    message = error.what();
  }
  check(message == "4 at 300", "wrong failure reported");
}

// An exception from poll() stops members that would run for a very long time.
void interrupt(std::size_t threads) {
  bool stopped = false;
  try {
    run_members(
        4, static_cast<std::size_t>(-1) / 8, threads, [](std::size_t, std::size_t) {},
        [](std::size_t) { throw std::logic_error("stop"); });
  } catch (const std::logic_error &) {
    stopped = true;
  }
  check(stopped, "the interrupt was lost");
}
} // namespace

int main() {
  for (const std::size_t threads : {0, 1, 3, 8, 64}) {
    all_steps(1, threads);
    all_steps(9, threads);
    for (int repeat = 0; repeat < 50; ++repeat)
      first_failure(threads);
    interrupt(threads);
  }
  run_members(0, 10, 4, [](std::size_t, std::size_t) {}, quiet);
}
