#include "propagation/uncoupled.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

// Expected rows come from integer arithmetic on the step index: a run of
// `steps` steps recorded every `every` steps has rows at steps 0, every,
// 2 * every, ... and so `steps / every + 1` of them.

namespace {
void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

bool rejected(double dt, int every) {
  try {
    omni::propagation::recorded_rows(Eigen::VectorXd::Zero(1), dt, every);
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

Eigen::VectorXd vector(const std::vector<double> &values) {
  return Eigen::Map<const Eigen::VectorXd>(
      values.data(), static_cast<Eigen::Index>(values.size()));
}

bool every_nth(const std::vector<Eigen::Index> &rows, Eigen::Index count,
               Eigen::Index n) {
  if (static_cast<Eigen::Index>(rows.size()) != count) return false;
  for (Eigen::Index i = 0; i < count; ++i)
    if (rows[static_cast<std::size_t>(i)] != n * i) return false;
  return true;
}
} // namespace

int main() {
  using omni::propagation::recorded_rows;
  using Rows = std::vector<Eigen::Index>;

  // Twelve days: 1,060,000 s at dt = 0.1 s. RK4 rows end at step * dt.
  {
    const double dt = 0.1;
    const Eigen::Index steps = 10600000;
    Eigen::VectorXd times(steps + 1);
    for (Eigen::Index step = 0; step <= steps; ++step)
      times[step] = static_cast<double>(step) * dt;
    check(every_nth(recorded_rows(times, dt, 1), steps + 1, 1),
          "a twelve-day run recorded every step lost rows");
    check(every_nth(recorded_rows(times, dt, 4), steps / 4 + 1, 4),
          "a twelve-day run recorded every fourth step lost rows");
  }

  // DOP853 stops every 3 steps at stop * (3 * dt), not (3 * stop) * dt.
  {
    const double dt = 0.1, interval = 3.0 * dt;
    const Eigen::Index stops = 3540000;
    Eigen::VectorXd times(stops + 1);
    bool off_by_an_ulp = false;
    for (Eigen::Index stop = 0; stop <= stops; ++stop) {
      times[stop] = static_cast<double>(stop) * interval;
      off_by_an_ulp |= times[stop] != static_cast<double>(3 * stop) * dt;
    }
    check(off_by_an_ulp, "the adaptive stop times should differ from step * dt");
    check(every_nth(recorded_rows(times, dt, 3), stops + 1, 1),
          "adaptive stops an ulp off the step time lost rows");
    check(every_nth(recorded_rows(times, dt, 6), stops / 2 + 1, 2),
          "adaptive stops recorded every sixth step lost rows");
  }

  // tf = 1.1 s is not a whole step of dt = 0.25 s.
  const Eigen::VectorXd remainder = vector({0.0, 0.25, 0.5, 0.75, 1.0, 1.1});
  check(recorded_rows(remainder, 0.25, 1) == Rows{0, 1, 2, 3, 4},
        "the tf remainder row was not the only row dropped");
  check(recorded_rows(remainder, 0.25, 2) == Rows{0, 2, 4},
        "the tf remainder row was not dropped at every second step");
  // tf = 1.0 s is step 10 of dt = 0.1 s, which is not a multiple of 3.
  check(recorded_rows(vector({0.0, 0.3, 0.6, 0.9, 1.0}), 0.1, 3) ==
            Rows{0, 1, 2, 3},
        "a final row between recorded steps was kept");
  // The final row holds tf itself: 0.3 is step 3 although 3 * 0.1 != 0.3.
  check(3.0 * 0.1 != 0.3, "3 * 0.1 should differ from 0.3");
  check(recorded_rows(vector({0.0, 0.1, 0.2, 0.3}), 0.1, 1) == Rows{0, 1, 2, 3},
        "a final row holding tf on the grid was dropped");
  check(recorded_rows(Eigen::VectorXd(0), 0.1, 1).empty(),
        "an empty trajectory has no rows");

  check(rejected(0.0, 1) && rejected(std::nan(""), 1) && rejected(0.1, 0),
        "an invalid step or interval was accepted");
}
