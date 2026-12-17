#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace omni::propagation {
/// Run step(member, k) for k = 0 .. steps - 1 of every member, on up to
/// @p threads threads. One thread runs a member from start to end, so step()
/// may write that member's data without a lock.
///
/// The calling thread waits. It calls poll(done) about every 50 ms and once at
/// the end, where done counts the finished steps of all members. If poll()
/// throws, the members stop and the exception is passed on.
///
/// If members fail, the failure at the earliest step is passed on, and the
/// lowest member number wins a tie. That is the failure a loop over time, then
/// members, meets first, so it does not depend on the number of threads.
template <class Step, class Poll>
void run_members(std::size_t members, std::size_t steps, std::size_t threads, const Step &step,
                 const Poll &poll) {
  std::atomic<std::size_t> next{0}, done{0}, end{steps};
  std::mutex lock;
  std::condition_variable finished_one;
  std::size_t finished = 0, failed_step = steps, failed_member = members;
  std::exception_ptr failure;

  const auto work = [&] {
    for (std::size_t m = next++; m < members; m = next++) {
      std::size_t k = 0;
      try {
        for (; k < end.load(std::memory_order_relaxed); ++k) {
          step(m, k);
          done.fetch_add(1, std::memory_order_relaxed);
        }
      } catch (...) {
        const std::lock_guard<std::mutex> guard(lock);
        if (k < failed_step || (k == failed_step && m < failed_member)) {
          failure = std::current_exception();
          failed_step = k;
          failed_member = m;
          // The others still run this step, where a lower member may fail too.
          end = std::min(end.load(), k + 1);
        }
      }
    }
    const std::lock_guard<std::mutex> guard(lock);
    ++finished;
    finished_one.notify_one();
  };

  std::vector<std::thread> workers;
  const std::size_t count = std::max<std::size_t>(1, std::min(threads, members));
  workers.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    try {
      workers.emplace_back(work);
    } catch (const std::system_error &) {
      // The system has no thread left. The ones already running do the work.
      if (workers.empty())
        throw;
      break;
    }
  }
  std::exception_ptr stopped;
  for (bool running = true; running;) {
    {
      std::unique_lock<std::mutex> guard(lock);
      running = !finished_one.wait_for(guard, std::chrono::milliseconds(50),
                                       [&] { return finished == workers.size(); });
    }
    if (!stopped) {
      try {
        poll(done.load());
      } catch (...) {
        stopped = std::current_exception();
        const std::lock_guard<std::mutex> guard(lock);
        end = 0;
      }
    }
  }
  for (auto &worker : workers)
    worker.join();
  if (stopped)
    std::rethrow_exception(stopped);
  if (failure)
    std::rethrow_exception(failure);
}
} // namespace omni::propagation
