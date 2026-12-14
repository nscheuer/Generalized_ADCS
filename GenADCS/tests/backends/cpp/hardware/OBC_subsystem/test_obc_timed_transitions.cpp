// Timed OBC transitions: one clock per After / Completion / Mode.duration.
//
// The runtime is stepped by hand every 0.5 s from t = 0. The expected switch
// times are worked out from the scenario, not taken from a run.
#include "check.hpp"
#include "hardware/OBC_subsystem/runtime.hpp"

#include <Eigen/Core>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace omni::hardware::obc;

namespace {

constexpr double kEpochJd = 2461000.5;
constexpr double kDt = 0.5;

// (time, new leaf) for every change of the OBC leaf.
using Switches = std::vector<std::pair<double, std::string>>;

// CHECK for expressions with braces and commas.
#define CHECK_SW(...) CHECK((__VA_ARGS__))

Switches switches(std::vector<Mode> modes, std::vector<Transition> transitions,
                  double tf, std::vector<TimelineEntry> timeline = {}) {
  const std::string initial = modes.front().name;
  auto sm = std::make_shared<StateMachine>(initial, std::move(modes),
                                           std::move(transitions));
  OBCSubsystem obc(sm, nullptr, 1, std::move(timeline));
  const OBCRuntime rt = prepare_obc(&obc);
  auto work = init_obc_work(rt);
  Eigen::VectorXd y = Eigen::VectorXd::Zero(13);
  y[0] = 1.0;
  y[7] = 6878137.0;
  y[11] = 7600.0;
  Switches out;
  int prev = rt.initial_state;
  const int n_ticks = static_cast<int>(tf / kDt + 0.5);
  for (int k = 0; k <= n_ticks; ++k) {
    const double t = kDt * k;
    const auto [st, cm, cg] = step_obc(y, t, kEpochJd, kDt, rt, work);
    (void)cm;
    (void)cg;
    if (st != prev) {
      out.emplace_back(t, rt.mode_names[static_cast<std::size_t>(st)]);
      prev = st;
    }
  }
  return out;
}

std::shared_ptr<Trigger> after(double seconds) {
  return std::make_shared<After>(seconds);
}

// Always true / never true for the state above (at rest).
std::shared_ptr<Trigger> always() { return std::make_shared<RateBelow>(10.0); }
std::shared_ptr<Trigger> never() {
  return std::make_shared<MissionTimeAfter>(1.0e9);
}

std::shared_ptr<Trigger> both(std::shared_ptr<Trigger> a,
                              std::shared_ptr<Trigger> b) {
  return std::make_shared<And>(
      std::vector<std::shared_ptr<Trigger>>{std::move(a), std::move(b)});
}

TimelineEntry tc(double t, const std::string &cmd) {
  return TimelineEntry{t, cmd, nullptr};
}

// Parent "n" with leaves x (initial) and y, plus "safe".
std::vector<Mode>
toggling_parent(std::optional<double> duration = std::nullopt,
                std::optional<std::string> auto_target = std::nullopt) {
  return {Mode("n", std::vector<Mode>{Mode("x"), Mode("y")}, std::string("x"),
               duration, std::move(auto_target)),
          Mode("safe")};
}

std::vector<Transition> toggle(double period = 1.0) {
  return {Transition("n.x", "n.y", after(period)),
          Transition("n.y", "n.x", after(period))};
}

std::vector<Transition> join(std::vector<Transition> a,
                             const std::vector<Transition> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

std::vector<Mode> abc(std::optional<double> a_duration = std::nullopt,
                      std::optional<std::string> a_auto = std::nullopt) {
  return {Mode("a", {}, std::nullopt, a_duration, std::move(a_auto)),
          Mode("b"), Mode("c")};
}

void test_parent_after_runs_across_submode_switches() {
  // The leaves toggle at 1, 2, 3; the parent clock started at 0 and no leaf
  // switch is due at 3.5.
  const Switches expected{{1.0, "n.y"}, {2.0, "n.x"}, {3.0, "n.y"},
                          {3.5, "safe"}};
  const std::vector<Transition> parent{Transition("n", "safe", after(3.5))};
  CHECK_SW(switches(toggling_parent(), join(parent, toggle()), 6.0) == expected);
  CHECK_SW(switches(toggling_parent(), join(toggle(), parent), 6.0) == expected);

  // Submodes switched by telecommand: the parent clock is not restarted.
  CHECK_SW(switches(toggling_parent(),
                 {Transition("n.x", "n.y", std::make_shared<Telecommand>("Y")),
                  Transition("n.y", "n.x", std::make_shared<Telecommand>("X")),
                  Transition("n", "safe", after(3.5))},
                 8.0, {tc(1.0, "Y"), tc(2.0, "X"), tc(3.0, "Y")}) == expected);
}

void test_parent_after_restarts_when_the_parent_is_entered_again() {
  // n at 0 -> safe at 2 -> n (n.x) at 3 -> safe at 5. The leaves toggle every
  // 1.5 s inside n (1.5, 4.5).
  const Switches expected{{1.5, "n.y"}, {2.0, "safe"}, {3.0, "n.x"},
                          {4.5, "n.y"}, {5.0, "safe"}};
  CHECK_SW(switches(toggling_parent(),
                 join(toggle(1.5), {Transition("n", "safe", after(2.0)),
                                    Transition("safe", "n", after(1.0))}),
                 5.0) == expected);
}

void test_two_after_transitions_on_one_mode_keep_their_own_clocks() {
  // Both plain: the shorter one fires.
  CHECK_SW(switches(abc(),
                 {Transition("a", "b", after(2.0)),
                  Transition("a", "c", after(5.0))},
                 7.0) == Switches{{2.0, "b"}});
  // The shorter one is blocked by a guard: the longer one still fires at 5.
  CHECK_SW(switches(abc(),
                 {Transition("a", "b", both(after(2.0), never())),
                  Transition("a", "c", after(5.0))},
                 7.0) == Switches{{5.0, "c"}});
  // After(2) and a condition first true at the 3.5 s tick: 3.5.
  CHECK_SW(switches(abc(),
                 {Transition("a", "c", after(5.0)),
                  Transition("a", "b",
                             both(after(2.0),
                                  std::make_shared<MissionTimeAfter>(3.2)))},
                 7.0) == Switches{{3.5, "b"}});
}

void test_timed_transitions_due_together_follow_priority_then_declaration() {
  CHECK_SW(switches(abc(),
                 {Transition("a", "b", after(2.0), 5),
                  Transition("a", "c", after(2.0))},
                 4.0) == Switches{{2.0, "b"}});
  CHECK_SW(switches(abc(),
                 {Transition("a", "b", after(2.0)),
                  Transition("a", "c", after(2.0), 5)},
                 4.0) == Switches{{2.0, "c"}});
  CHECK_SW(switches(abc(),
                 {Transition("a", "b", after(2.0)),
                  Transition("a", "c", after(2.0))},
                 4.0) == Switches{{2.0, "b"}});
}

void test_after_completion_and_mode_duration_do_not_share_a_slot() {
  // After(2) -> c and Completion (duration 3) -> b: c at 2.
  CHECK_SW(switches(abc(3.0),
                 {Transition("a", "c", after(2.0)),
                  Transition("a", "b", std::make_shared<Completion>())},
                 6.0) == Switches{{2.0, "c"}});
  // duration 3 with auto_target b, and After(5) -> c: b at 3.
  CHECK_SW(switches(abc(3.0, std::string("b")),
                 {Transition("a", "c", after(5.0))},
                 6.0) == Switches{{3.0, "b"}});
  // A Completion on a mode replaces that mode's auto_target (same clock).
  CHECK_SW(switches(abc(3.0, std::string("b")),
                 {Transition("a", "c", std::make_shared<Completion>())},
                 6.0) == Switches{{3.0, "c"}});
}

void test_parent_duration() {
  // Leaves toggle at 1, 2, 3. At 4.0 the parent's duration and a leaf's
  // After(1) are both due: the parent's clock started first, so it fires.
  const Switches expected{{1.0, "n.y"}, {2.0, "n.x"}, {3.0, "n.y"},
                          {4.0, "safe"}};
  CHECK_SW(switches(toggling_parent(4.0, std::string("safe")), toggle(), 6.0) ==
        expected);
  // Completion from the parent uses the parent's duration.
  CHECK_SW(switches(toggling_parent(4.0),
                 join(toggle(), {Transition("n", "safe",
                                            std::make_shared<Completion>())}),
                 6.0) == expected);
}

void test_leaf_after_restarts_on_each_entry() {
  CHECK_SW(switches({Mode("a"), Mode("b")},
                 {Transition("a", "b", after(2.0)),
                  Transition("b", "a", after(1.0))},
                 8.0) == Switches{{2.0, "b"}, {3.0, "a"}, {5.0, "b"},
                                  {6.0, "a"}, {8.0, "b"}});
}

void test_after_inside_a_parent_condition_uses_the_parent_clock() {
  // Leaves toggle at 1 and 2; After(2.5) on the parent is first true at 2.5,
  // which is not an entry tick.
  CHECK_SW(switches(toggling_parent(),
                 join(toggle(), {Transition("n", "safe",
                                            both(after(2.5), always()))}),
                 5.0) == Switches{{1.0, "n.y"}, {2.0, "n.x"}, {2.5, "safe"}});
}

void test_a_fired_transition_restarts_its_own_timers() {
  // A parent-level timer whose target is one of the parent's own leaves: n.y
  // at 0.5 (telecommand), back to n.x at 2.0, n.y at 2.5 (telecommand), back
  // to n.x 2 s after the last firing, at 4.0.
  const Switches expected{{0.5, "n.y"}, {2.0, "n.x"}, {2.5, "n.y"},
                          {4.0, "n.x"}};
  const std::vector<std::shared_ptr<Trigger>> triggers{
      after(2.0), std::make_shared<HoldFor>(always(), 2.0),
      both(after(2.0), always())};
  for (const auto &trig : triggers) {
    CHECK_SW(switches(toggling_parent(),
                   {Transition("n.x", "n.y", std::make_shared<Telecommand>("Y")),
                    Transition("n", "n.x", trig)},
                   5.5, {tc(0.5, "Y"), tc(2.5, "Y")}) == expected);
  }
}

void test_completion_without_a_duration_names_the_mode() {
  const std::vector<std::pair<std::string, std::string>> cases{
      {"n", "n.y"}, {"n.*", "n.y"}, {"safe", "safe"}};
  for (const auto &[source, leaf] : cases) {
    std::string msg;
    try {
      (void)switches(
          {Mode("n", std::vector<Mode>{Mode("x", {}, std::nullopt, 1.0),
                                       Mode("y")}),
           Mode("safe")},
          {Transition(source, "safe", std::make_shared<Completion>())}, 1.0);
    } catch (const std::invalid_argument &err) {
      msg = err.what();
    }
    CHECK(msg.find("mode '" + leaf + "'") != std::string::npos);
    CHECK(msg.find("has no duration") != std::string::npos);
    CHECK(msg.find("After(seconds)") != std::string::npos);
    if (leaf != source) {
      CHECK(msg.find("source '" + source + "'") != std::string::npos);
    }
  }
}

} // namespace

int main() {
  test_parent_after_runs_across_submode_switches();
  test_parent_after_restarts_when_the_parent_is_entered_again();
  test_two_after_transitions_on_one_mode_keep_their_own_clocks();
  test_timed_transitions_due_together_follow_priority_then_declaration();
  test_after_completion_and_mode_duration_do_not_share_a_slot();
  test_parent_duration();
  test_leaf_after_restarts_on_each_entry();
  test_after_inside_a_parent_condition_uses_the_parent_clock();
  test_a_fired_transition_restarts_its_own_timers();
  test_completion_without_a_duration_names_the_mode();
  return 0;
}
