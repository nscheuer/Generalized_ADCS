#include "fdir.hpp"
#include "obc_subsystem.hpp"
#include "runtime.hpp"
#include "state_machine.hpp"

#include "hardware/renamed_alt_py.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py = pybind11;
namespace obc = omni::hardware::obc;
namespace goals = omni::hardware::goals;

namespace {

std::optional<obc::HardwareMaskSpec> parse_mask(const py::object &obj) {
  if (obj.is_none()) {
    return std::nullopt;
  }
  obc::HardwareMaskSpec spec;
  py::dict d = obj.cast<py::dict>();
  for (auto item : d) {
    spec[py::str(item.first).cast<std::string>()] = item.second.cast<bool>();
  }
  return spec;
}

obc::ModeBindings parse_bindings(const py::object &obj) {
  obc::ModeBindings b;
  if (obj.is_none()) {
    return b;
  }
  py::dict d = obj.cast<py::dict>();
  if (d.contains("adcs")) {
    py::object val = d["adcs"];
    if (py::isinstance<py::str>(val)) {
      b.adcs = val.cast<std::string>();
    } else if (py::isinstance<goals::Goal>(val)) {
      b.adcs = val.cast<std::shared_ptr<goals::Goal>>();
    } else if (py::isinstance<py::tuple>(val)) {
      py::tuple tup = val.cast<py::tuple>();
      if (tup.size() != 2) {
        throw std::invalid_argument("adcs tuple binding must be (mode_name, Goal)");
      }
      b.adcs =
          std::make_pair(tup[0].cast<std::string>(), tup[1].cast<std::shared_ptr<goals::Goal>>());
    } else if (!val.is_none()) {
      throw std::invalid_argument("unsupported adcs binding");
    }
  }
  if (d.contains("sensors")) {
    b.sensors = parse_mask(d["sensors"]);
  }
  if (d.contains("actuators")) {
    b.actuators = parse_mask(d["actuators"]);
  }
  return b;
}

// A Python schedule stays editable until simulation preparation. The
// propagators read it once and build their own native timeline for the run.
py::object command_timeline(const py::object &entries) {
  return py::module_::import("GenADCS.backends.shared.mission").attr("command_timeline")(entries);
}

struct BoundStateMachine {
  obc::StateMachine definition;
  py::object timeline;

  BoundStateMachine(std::string initial, std::vector<obc::Mode> modes,
                    std::vector<obc::Transition> transitions, const py::object &entries)
      : definition(std::move(initial), std::move(modes), std::move(transitions)),
        timeline(command_timeline(entries)) {}
};

struct BoundOBCSubsystem {
  std::shared_ptr<BoundStateMachine> state_machine;
  std::shared_ptr<obc::FDIR> fdir;
  int N;
  py::object timeline;
  std::string estimator_failure;
  int estimator_hold_ticks;

  BoundOBCSubsystem(std::shared_ptr<BoundStateMachine> machine, std::shared_ptr<obc::FDIR> monitors,
                    int cadence, const py::object &entries, std::string failure, int hold_ticks)
      : state_machine(std::move(machine)), fdir(std::move(monitors)), N(cadence),
        timeline(command_timeline(entries)), estimator_failure(std::move(failure)),
        estimator_hold_ticks(hold_ticks) {
    obc::validate_estimator_policy(estimator_failure, hold_ticks, state_machine != nullptr);
    if (N < 1) {
      throw std::invalid_argument("N must be a positive integer");
    }
  }
};

} // namespace

PYBIND11_MODULE(_obc_subsystem, module) {
  py::class_<obc::FDIRMonitor, std::shared_ptr<obc::FDIRMonitor>>(
      module, "FDIRMonitor", "Base class of the FDIR monitors.")
      .def_property_readonly("name", &obc::FDIRMonitor::name);

  py::class_<obc::AngularRateMonitor, obc::FDIRMonitor, std::shared_ptr<obc::AngularRateMonitor>>(
      module, "AngularRateMonitor",
      "FDIR monitor that trips when the onboard body angular rate magnitude exceeds max_rate.")
      .def(py::init<double, std::string, std::optional<std::string>>(), py::arg("max_rate"),
           py::arg("name") = "angular_rate", py::arg("target_mode") = std::nullopt,
           "Create the monitor with max_rate in rad/s (finite and positive) and a nonempty name "
           "that is unique in its FDIR. target_mode names the mode entered when the monitor trips; "
           "None selects the FDIR safe_mode.")
      .def_property_readonly("max_rate", &obc::AngularRateMonitor::max_rate)
      .def_property_readonly("target_mode", &obc::AngularRateMonitor::target_mode);

  py::class_<obc::WheelSaturationMonitor, obc::FDIRMonitor,
             std::shared_ptr<obc::WheelSaturationMonitor>>(
      module, "WheelSaturationMonitor",
      "FDIR monitor that trips when the momentum magnitude of any reaction wheel exceeds "
      "max_fraction of its momentum limit.")
      .def(
          py::init<double, std::string, std::optional<std::string>>(), py::arg("max_fraction"),
          py::arg("name") = "wheel_saturation", py::arg("target_mode") = std::nullopt,
          "Create the monitor with max_fraction as a ratio of wheel momentum to the wheel momentum "
          "limit (finite and positive) and a nonempty name that is unique in its FDIR. target_mode "
          "names the mode entered when the monitor trips; None selects the FDIR safe_mode.")
      .def_property_readonly("max_fraction", &obc::WheelSaturationMonitor::max_fraction)
      .def_property_readonly("target_mode", &obc::WheelSaturationMonitor::target_mode);

  py::class_<obc::ACEMonitor, obc::FDIRMonitor, std::shared_ptr<obc::ACEMonitor>>(
      module, "ACEMonitor",
      "FDIR monitor that trips when the attitude control error exceeds max_ace.")
      .def(py::init<double, std::string, std::optional<std::string>, double,
                    std::optional<std::vector<std::string>>>(),
           py::arg("max_ace"), py::arg("name") = "ace", py::arg("target_mode") = std::nullopt,
           py::arg("duration") = 0.0, py::arg("modes") = std::nullopt,
           "Create the monitor with max_ace in rad (finite and positive). duration is the time in "
           "seconds the error must stay above max_ace before the monitor trips; 0 trips on the "
           "first tick above it. modes restricts the monitor to the named OBC modes; None "
           "evaluates it in every mode. target_mode names the mode entered when the monitor trips; "
           "None selects the FDIR safe_mode.")
      .def_property_readonly("max_ace", &obc::ACEMonitor::max_ace)
      .def_property_readonly("target_mode", &obc::ACEMonitor::target_mode)
      .def_property_readonly("duration", &obc::ACEMonitor::duration)
      .def_property_readonly("modes", [](const obc::ACEMonitor &self) -> py::object {
        if (!self.modes()) {
          return py::none();
        }
        return py::tuple(py::cast(*self.modes()));
      });

  py::class_<obc::CovarianceMonitor, obc::FDIRMonitor, std::shared_ptr<obc::CovarianceMonitor>>(
      module, "CovarianceMonitor",
      "FDIR monitor that trips when the trace of the estimator covariance exceeds max_trace.")
      .def(py::init<double, std::string, std::optional<std::string>>(), py::arg("max_trace"),
           py::arg("name") = "covariance", py::arg("target_mode") = std::nullopt,
           "Create the monitor with max_trace, a finite and positive limit on trace(P), and a "
           "nonempty name that is unique in its FDIR. target_mode names the mode entered when the "
           "monitor trips; None selects the FDIR safe_mode.")
      .def_property_readonly("max_trace", &obc::CovarianceMonitor::max_trace)
      .def_property_readonly("target_mode", &obc::CovarianceMonitor::target_mode);

  py::class_<obc::FDIR, std::shared_ptr<obc::FDIR>>(
      module, "FDIR",
      "Fault detection, isolation and recovery supervisor that evaluates its monitors on the OBC "
      "and commands a recovery mode when one trips.")
      .def(py::init<std::vector<std::shared_ptr<obc::FDIRMonitor>>, std::string, bool>(),
           py::arg("monitors") = std::vector<std::shared_ptr<obc::FDIRMonitor>>{},
           py::arg("safe_mode") = "safe_mode", py::arg("inhibit_adcs_timeline").noconvert() = false,
           "Create the supervisor from monitors with unique names. safe_mode names the mode "
           "entered when a monitor without target_mode trips. Set inhibit_adcs_timeline to discard "
           "scheduled ADCS modes and goals while the fault is latched.")
      .def_property_readonly(
          "monitors", [](const obc::FDIR &self) { return py::tuple(py::cast(self.monitors())); })
      .def_property_readonly("safe_mode", &obc::FDIR::safe_mode)
      .def_property_readonly("inhibit_adcs_timeline", &obc::FDIR::inhibit_adcs_timeline);

  py::class_<obc::Trigger, std::shared_ptr<obc::Trigger>>(
      module, "Trigger", "Base class of the triggers of OBC state-machine transitions.")
      .def("__and__",
           [](const std::shared_ptr<obc::Trigger> &a, const std::shared_ptr<obc::Trigger> &b) {
             std::vector<std::shared_ptr<obc::Trigger>> items;
             if (auto *aa = dynamic_cast<const obc::And *>(a.get())) {
               items.insert(items.end(), aa->triggers().begin(), aa->triggers().end());
             } else {
               items.push_back(a);
             }
             if (auto *ab = dynamic_cast<const obc::And *>(b.get())) {
               items.insert(items.end(), ab->triggers().begin(), ab->triggers().end());
             } else {
               items.push_back(b);
             }
             return std::make_shared<obc::And>(std::move(items));
           })
      .def("__or__",
           [](const std::shared_ptr<obc::Trigger> &a, const std::shared_ptr<obc::Trigger> &b) {
             std::vector<std::shared_ptr<obc::Trigger>> items;
             if (auto *oa = dynamic_cast<const obc::Or *>(a.get())) {
               items.insert(items.end(), oa->triggers().begin(), oa->triggers().end());
             } else {
               items.push_back(a);
             }
             if (auto *ob = dynamic_cast<const obc::Or *>(b.get())) {
               items.insert(items.end(), ob->triggers().begin(), ob->triggers().end());
             } else {
               items.push_back(b);
             }
             return std::make_shared<obc::Or>(std::move(items));
           })
      .def("__invert__",
           [](const std::shared_ptr<obc::Trigger> &a) { return std::make_shared<obc::Not>(a); });

  py::class_<obc::Telecommand, obc::Trigger, std::shared_ptr<obc::Telecommand>>(
      module, "Telecommand", "Trigger that fires when the named telecommand arrives.")
      .def(
          py::init([](std::string command, std::shared_ptr<goals::Goal> goal,
                      const py::object &sensors, const py::object &actuators) {
            return std::make_shared<obc::Telecommand>(std::move(command), std::move(goal),
                                                      parse_mask(sensors), parse_mask(actuators));
          }),
          py::arg("command"), py::arg("goal") = nullptr, py::arg("sensors") = py::none(),
          py::arg("actuators") = py::none(),
          "Create the trigger for the telecommand named command (nonempty). goal, when given, is "
          "the pointing goal sent to the ADCS on arrival. sensors and actuators are optional "
          "mappings from a device key to True or False that enable or disable hardware on arrival.")
      .def_property_readonly("command", &obc::Telecommand::command)
      .def_property_readonly("goal", &obc::Telecommand::goal)
      .def_property_readonly("sensors",
                             [](const obc::Telecommand &self) {
                               return py::module_::import("GenADCS.backends.shared.mission")
                                   .attr("freeze_mask")(self.sensors());
                             })
      .def_property_readonly("actuators", [](const obc::Telecommand &self) {
        return py::module_::import("GenADCS.backends.shared.mission")
            .attr("freeze_mask")(self.actuators());
      });

  py::class_<obc::InFOV, obc::Trigger, std::shared_ptr<obc::InFOV>>(
      module, "InFOV",
      "Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.")
      .def(py::init<double, double, double, double, bool, std::shared_ptr<goals::Goal>>(),
           py::arg("lat"), py::arg("lon"), py::arg("alt_km") = 0.0,
           py::arg("max_off_nadir_deg") = 45.0, py::arg("negate") = false,
           py::arg("goal") = nullptr,
           "Create the trigger for a ground target at geodetic lat and lon in degrees and height "
           "alt_km above the WGS84 ellipsoid in km. It holds while the target is within "
           "max_off_nadir_deg degrees of nadir and the spacecraft is at or above the local horizon "
           "of the target; negate inverts the test. goal is the pointing goal sent to the ADCS "
           "when the transition fires; without one, a trigger that is not negated sends a "
           "CoordinateGoal for the target.")
      .def(py::init([](double lat, double lon, double alt, double max_off_nadir_deg, bool negate,
                       std::shared_ptr<goals::Goal> goal) {
             return obc::InFOV(lat, lon, omni::hardware::renamed_alt(alt), max_off_nadir_deg,
                               negate, std::move(goal));
           }),
           py::arg("lat"), py::arg("lon"), py::kw_only(), py::arg("alt"),
           py::arg("max_off_nadir_deg") = 45.0, py::arg("negate") = false,
           py::arg("goal") = nullptr,
           "Create the trigger with the height passed as the keyword alt, the former name of "
           "alt_km (km above the WGS84 ellipsoid). This form emits a DeprecationWarning.")
      .def("__invert__", &obc::InFOV::inverted)
      .def_property_readonly("lat", &obc::InFOV::lat)
      .def_property_readonly("lon", &obc::InFOV::lon)
      .def_property_readonly("alt_km", &obc::InFOV::alt_km)
      .def_property_readonly("max_off_nadir_deg", &obc::InFOV::max_off_nadir_deg)
      .def_property_readonly("negate", &obc::InFOV::negate)
      .def_property_readonly("goal", &obc::InFOV::goal);

  py::class_<obc::Completion, obc::Trigger, std::shared_ptr<obc::Completion>>(
      module, "Completion", "Trigger that fires when the duration of the source mode has elapsed.")
      .def(py::init<>(),
           "Create the trigger. The source mode needs a duration; from a parent mode the duration "
           "of the parent is used, counted from the entry of the parent.");

  py::class_<obc::After, obc::Trigger, std::shared_ptr<obc::After>>(
      module, "After",
      "Trigger that fires after the source mode has been active for duration seconds.")
      .def(py::init<double>(), py::arg("duration"),
           "Create the trigger with duration in seconds (finite and positive). The clock starts "
           "when the source mode is entered.")
      .def_property_readonly("duration", &obc::After::duration);

  py::class_<obc::FDIRTriggered, obc::Trigger, std::shared_ptr<obc::FDIRTriggered>>(
      module, "FDIRTriggered",
      "Trigger that selects the target mode when an FDIR monitor trips in the source mode.")
      .def(py::init<std::optional<std::string>>(), py::arg("monitor") = std::nullopt,
           "Create the trigger. monitor is the name of the FDIR monitor it applies to; None "
           "applies to every monitor.")
      .def_property_readonly("monitor", &obc::FDIRTriggered::monitor);

  py::class_<obc::And, obc::Trigger, std::shared_ptr<obc::And>>(
      module, "And", "Trigger that holds when all of its condition triggers hold.")
      .def(py::init([](std::vector<std::shared_ptr<obc::Trigger>> triggers) {
             return std::make_shared<obc::And>(std::move(triggers));
           }),
           py::arg("triggers"),
           "Create the conjunction from triggers, a sequence of at least two condition triggers. "
           "Telecommand, Completion and FDIRTriggered cannot be combined.")
      .def_property_readonly(
          "triggers", [](const obc::And &self) { return py::tuple(py::cast(self.triggers())); });

  py::class_<obc::Or, obc::Trigger, std::shared_ptr<obc::Or>>(
      module, "Or", "Trigger that holds when any of its condition triggers holds.")
      .def(py::init([](std::vector<std::shared_ptr<obc::Trigger>> triggers) {
             return std::make_shared<obc::Or>(std::move(triggers));
           }),
           py::arg("triggers"),
           "Create the disjunction from triggers, a sequence of at least two condition triggers. "
           "Telecommand, Completion and FDIRTriggered cannot be combined.")
      .def_property_readonly(
          "triggers", [](const obc::Or &self) { return py::tuple(py::cast(self.triggers())); });

  py::class_<obc::Not, obc::Trigger, std::shared_ptr<obc::Not>>(
      module, "Not", "Trigger that holds when its condition trigger does not hold.")
      .def(py::init<std::shared_ptr<obc::Trigger>>(), py::arg("trigger"),
           "Create the negation of trigger, a condition trigger. Telecommand, Completion and "
           "FDIRTriggered cannot be negated.")
      .def_property_readonly("trigger", &obc::Not::trigger)
      .def("__invert__", &obc::Not::trigger);

  py::class_<obc::Unavailable, obc::Trigger, std::shared_ptr<obc::Unavailable>>(
      module, "Unavailable",
      "Trigger that holds only when the enclosed condition has no definite result on this tick.")
      .def(py::init<std::shared_ptr<obc::Trigger>>(), py::arg("trigger"),
           "Wrap a condition to handle unavailable inputs explicitly in a transition.")
      .def_property_readonly("trigger", &obc::Unavailable::trigger);

  py::class_<obc::RateBelow, obc::Trigger, std::shared_ptr<obc::RateBelow>>(
      module, "RateBelow",
      "Trigger that holds while the onboard body angular rate magnitude is below threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in rad/s (finite and nonnegative). The comparison is "
           "strict.")
      .def_property_readonly("threshold", &obc::RateBelow::threshold);

  py::class_<obc::RateAbove, obc::Trigger, std::shared_ptr<obc::RateAbove>>(
      module, "RateAbove",
      "Trigger that holds while the onboard body angular rate magnitude is above threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in rad/s (finite and nonnegative). The comparison is "
           "strict.")
      .def_property_readonly("threshold", &obc::RateAbove::threshold);

  py::class_<obc::ACEBelow, obc::Trigger, std::shared_ptr<obc::ACEBelow>>(
      module, "ACEBelow", "Trigger that holds while the attitude control error is below threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in rad (finite and nonnegative). The comparison is "
           "strict.")
      .def_property_readonly("threshold", &obc::ACEBelow::threshold);

  py::class_<obc::ACEAbove, obc::Trigger, std::shared_ptr<obc::ACEAbove>>(
      module, "ACEAbove", "Trigger that holds while the attitude control error is above threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in rad (finite and nonnegative). The comparison is "
           "strict.")
      .def_property_readonly("threshold", &obc::ACEAbove::threshold);

  py::class_<obc::WheelAbove, obc::Trigger, std::shared_ptr<obc::WheelAbove>>(
      module, "WheelAbove",
      "Trigger that holds while the norm of the reaction-wheel momenta is above threshold. It "
      "cannot be evaluated, and does not fire, when the state has no wheel momenta.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in N m s (finite and nonnegative). The comparison is "
           "strict.")
      .def_property_readonly("threshold", &obc::WheelAbove::threshold);

  py::class_<obc::WheelBelow, obc::Trigger, std::shared_ptr<obc::WheelBelow>>(
      module, "WheelBelow",
      "Trigger that holds while the norm of the reaction-wheel momenta is below threshold. It "
      "cannot be evaluated, and does not fire, when the state has no wheel momenta.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in N m s (finite and nonnegative). The comparison is "
           "strict.")
      .def_property_readonly("threshold", &obc::WheelBelow::threshold);

  py::class_<obc::CovarianceAbove, obc::Trigger, std::shared_ptr<obc::CovarianceAbove>>(
      module, "CovarianceAbove",
      "Trigger that holds while the trace of the estimator covariance is above threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold, a finite and nonnegative limit on trace(P). The "
           "comparison is strict.")
      .def_property_readonly("threshold", &obc::CovarianceAbove::threshold);

  py::class_<obc::CovarianceBelow, obc::Trigger, std::shared_ptr<obc::CovarianceBelow>>(
      module, "CovarianceBelow",
      "Trigger that holds while the trace of the estimator covariance is below threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold, a finite and nonnegative limit on trace(P). The "
           "comparison is strict.")
      .def_property_readonly("threshold", &obc::CovarianceBelow::threshold);

  py::class_<obc::InEclipse, obc::Trigger, std::shared_ptr<obc::InEclipse>>(
      module, "InEclipse",
      "Trigger that holds while the spacecraft is in the shadow of the Earth (umbra or penumbra).")
      .def(py::init<bool>(), py::arg("negate") = false,
           "Create the trigger. negate inverts the test.")
      .def("__invert__", &obc::InEclipse::inverted)
      .def_property_readonly("negate", &obc::InEclipse::negate);

  py::class_<obc::HoldFor, obc::Trigger, std::shared_ptr<obc::HoldFor>>(
      module, "HoldFor",
      "Trigger that holds once a condition trigger has stayed true for duration seconds without "
      "interruption.")
      .def(py::init<std::shared_ptr<obc::Trigger>, double>(), py::arg("trigger"),
           py::arg("duration"),
           "Create the trigger from trigger, a condition trigger, and duration in seconds (finite "
           "and positive).")
      .def_property_readonly("trigger", &obc::HoldFor::trigger)
      .def_property_readonly("duration", &obc::HoldFor::duration);

  py::class_<obc::MissionTimeAfter, obc::Trigger, std::shared_ptr<obc::MissionTimeAfter>>(
      module, "MissionTimeAfter",
      "Trigger that holds once the elapsed simulation time reaches time_s.")
      .def(py::init<double>(), py::arg("time_s"),
           "Create the trigger with time_s in elapsed seconds (finite and nonnegative).")
      .def_property_readonly("time_s", &obc::MissionTimeAfter::time_s);

  py::class_<obc::GroundStationElevationAbove, obc::Trigger,
             std::shared_ptr<obc::GroundStationElevationAbove>>(
      module, "GroundStationElevationAbove",
      "Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.")
      .def(py::init<double, double, double, double, bool>(), py::arg("lat"), py::arg("lon"),
           py::arg("alt_km") = 0.0, py::arg("min_el_deg") = 5.0, py::arg("negate") = false,
           "Create the trigger for a ground station at geodetic lat and lon in degrees and height "
           "alt_km above the WGS84 ellipsoid in km. It holds while the elevation of the spacecraft "
           "above the local tangent plane of the station is at least min_el_deg degrees; negate "
           "inverts the test.")
      .def(py::init([](double lat, double lon, double alt, double min_el_deg, bool negate) {
             return obc::GroundStationElevationAbove(lat, lon, omni::hardware::renamed_alt(alt),
                                                     min_el_deg, negate);
           }),
           py::arg("lat"), py::arg("lon"), py::kw_only(), py::arg("alt"),
           py::arg("min_el_deg") = 5.0, py::arg("negate") = false,
           "Create the trigger with the height passed as the keyword alt, the former name of "
           "alt_km (km above the WGS84 ellipsoid). This form emits a DeprecationWarning.")
      .def("__invert__", &obc::GroundStationElevationAbove::inverted)
      .def_property_readonly("lat", &obc::GroundStationElevationAbove::lat)
      .def_property_readonly("lon", &obc::GroundStationElevationAbove::lon)
      .def_property_readonly("alt_km", &obc::GroundStationElevationAbove::alt_km)
      .def_property_readonly("min_el_deg", &obc::GroundStationElevationAbove::min_el_deg)
      .def_property_readonly("negate", &obc::GroundStationElevationAbove::negate);

  py::class_<obc::SunAngleBelow, obc::Trigger, std::shared_ptr<obc::SunAngleBelow>>(
      module, "SunAngleBelow",
      "Trigger that holds while the angle between a boresight fixed in the body and the direction "
      "from the spacecraft to the Sun is below max_deg.")
      .def(py::init<std::array<double, 3>, double>(), py::arg("boresight"), py::arg("max_deg"),
           "Create the trigger with boresight, a nonzero 3-vector in body axes, and max_deg in "
           "degrees from 0 to 180.")
      .def_property_readonly(
          "boresight",
          [](const obc::SunAngleBelow &self) { return py::tuple(py::cast(self.boresight())); })
      .def_property_readonly("max_deg", &obc::SunAngleBelow::max_deg);

  py::class_<obc::SunAngleAbove, obc::Trigger, std::shared_ptr<obc::SunAngleAbove>>(
      module, "SunAngleAbove",
      "Trigger that holds while the angle between a boresight fixed in the body and the direction "
      "from the spacecraft to the Sun is above min_deg.")
      .def(py::init<std::array<double, 3>, double>(), py::arg("boresight"), py::arg("min_deg"),
           "Create the trigger with boresight, a nonzero 3-vector in body axes, and min_deg in "
           "degrees from 0 to 180.")
      .def_property_readonly(
          "boresight",
          [](const obc::SunAngleAbove &self) { return py::tuple(py::cast(self.boresight())); })
      .def_property_readonly("min_deg", &obc::SunAngleAbove::min_deg);

  py::class_<obc::AltitudeBelow, obc::Trigger, std::shared_ptr<obc::AltitudeBelow>>(
      module, "AltitudeBelow",
      "Trigger that holds while the spherical altitude, the norm of the position minus the WGS 84 "
      "equatorial radius, is below alt_m.")
      .def(py::init<double>(), py::arg("alt_m"),
           "Create the trigger with alt_m in m (finite and nonnegative).")
      .def_property_readonly("alt_m", &obc::AltitudeBelow::alt_m);

  py::class_<obc::AltitudeAbove, obc::Trigger, std::shared_ptr<obc::AltitudeAbove>>(
      module, "AltitudeAbove",
      "Trigger that holds while the spherical altitude, the norm of the position minus the WGS 84 "
      "equatorial radius, is above alt_m.")
      .def(py::init<double>(), py::arg("alt_m"),
           "Create the trigger with alt_m in m (finite and nonnegative).")
      .def_property_readonly("alt_m", &obc::AltitudeAbove::alt_m);

  py::class_<obc::WheelSaturationBelow, obc::Trigger, std::shared_ptr<obc::WheelSaturationBelow>>(
      module, "WheelSaturationBelow",
      "Trigger that holds while the largest ratio of wheel momentum magnitude to wheel momentum "
      "limit is below fraction.")
      .def(py::init<double>(), py::arg("fraction"),
           "Create the trigger with fraction as a ratio (finite and nonnegative).")
      .def_property_readonly("fraction", &obc::WheelSaturationBelow::fraction);

  py::class_<obc::WheelSaturationAbove, obc::Trigger, std::shared_ptr<obc::WheelSaturationAbove>>(
      module, "WheelSaturationAbove",
      "Trigger that holds while the largest ratio of wheel momentum magnitude to wheel momentum "
      "limit is above fraction.")
      .def(py::init<double>(), py::arg("fraction"),
           "Create the trigger with fraction as a ratio (finite and nonnegative).")
      .def_property_readonly("fraction", &obc::WheelSaturationAbove::fraction);

  py::class_<obc::RateErrorBelow, obc::Trigger, std::shared_ptr<obc::RateErrorBelow>>(
      module, "RateErrorBelow",
      "Trigger that holds while the norm of the difference between the onboard body angular rate "
      "and the rate of the active goal is below threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in rad/s (finite and nonnegative).")
      .def_property_readonly("threshold", &obc::RateErrorBelow::threshold);

  py::class_<obc::RateErrorAbove, obc::Trigger, std::shared_ptr<obc::RateErrorAbove>>(
      module, "RateErrorAbove",
      "Trigger that holds while the norm of the difference between the onboard body angular rate "
      "and the rate of the active goal is above threshold.")
      .def(py::init<double>(), py::arg("threshold"),
           "Create the trigger with threshold in rad/s (finite and nonnegative).")
      .def_property_readonly("threshold", &obc::RateErrorAbove::threshold);

  py::class_<obc::EstimatorValid, obc::Trigger, std::shared_ptr<obc::EstimatorValid>>(
      module, "EstimatorValid",
      "Trigger that holds while the attitude estimate is usable and no estimator failure is "
      "outstanding.")
      .def(py::init<bool>(), py::arg("negate") = false,
           "Create the trigger. negate inverts the test.")
      .def("__invert__", &obc::EstimatorValid::inverted)
      .def_property_readonly("negate", &obc::EstimatorValid::negate);

  py::class_<obc::EstimatorFailed, obc::Trigger, std::shared_ptr<obc::EstimatorFailed>>(
      module, "EstimatorFailed",
      "Trigger that holds while an estimator failure is outstanding: a solution was lost or a "
      "filter failed, and no validated solution has replaced it yet.")
      .def(py::init<bool>(), py::arg("negate") = false,
           "Create the trigger. negate inverts the test.")
      .def("__invert__", &obc::EstimatorFailed::inverted)
      .def_property_readonly("negate", &obc::EstimatorFailed::negate);

  py::class_<obc::Mode>(module, "Mode",
                        "Operating mode of the OBC state machine, optionally with nested submodes.")
      .def(py::init([](std::string name, std::vector<obc::Mode> submodes,
                       std::optional<std::string> initial_submode, std::optional<double> duration,
                       std::optional<std::string> auto_target, const py::object &bindings) {
             return obc::Mode(std::move(name), std::move(submodes), std::move(initial_submode),
                              duration, std::move(auto_target), parse_bindings(bindings));
           }),
           py::arg("name"), py::arg("submodes") = std::vector<obc::Mode>{},
           py::arg("initial_submode") = std::nullopt, py::arg("duration") = std::nullopt,
           py::arg("auto_target") = std::nullopt, py::arg("bindings") = py::none(),
           "Create the mode called name (no dot and no asterisk). submodes are nested modes; "
           "initial_submode names the one entered first and defaults to the first. With duration "
           "in seconds and auto_target, the mode is left for auto_target after duration. bindings "
           "maps adcs to an ADCS mode name, a Goal or a pair of both, and sensors and actuators to "
           "hardware masks.")
      .def_readonly("name", &obc::Mode::name)
      .def_property_readonly(
          "submodes", [](const obc::Mode &self) { return py::tuple(py::cast(self.submodes)); })
      .def_readonly("initial_submode", &obc::Mode::initial_submode)
      .def_readonly("duration", &obc::Mode::duration)
      .def_readonly("auto_target", &obc::Mode::auto_target)
      .def_property_readonly("bindings", [](const obc::Mode &m) {
        py::dict d;
        if (m.bindings.adcs.has_value()) {
          d["adcs"] = py::cast(*m.bindings.adcs);
        }
        if (m.bindings.sensors.has_value()) {
          d["sensors"] = py::cast(*m.bindings.sensors);
        }
        if (m.bindings.actuators.has_value()) {
          d["actuators"] = py::cast(*m.bindings.actuators);
        }
        return py::module_::import("GenADCS.backends.shared.mission").attr("freeze_mapping")(d);
      });

  py::class_<obc::Transition>(
      module, "Transition", "Directed transition between two mode paths of the OBC state machine.")
      .def(py::init<std::string, std::string, std::shared_ptr<obc::Trigger>, int>(),
           py::arg("source"), py::arg("target"), py::arg("trigger"), py::arg("priority") = 0,
           "Create the transition from source to target that fires with trigger. source is a mode "
           "name, a parent.child path, a parent followed by a dot and an asterisk for every "
           "submode, or an asterisk for any mode. When several transitions are due on the same "
           "tick, the highest priority fires.")
      .def_readonly("source", &obc::Transition::source)
      .def_readonly("target", &obc::Transition::target)
      .def_readonly("trigger", &obc::Transition::trigger)
      .def_readonly("priority", &obc::Transition::priority);

  py::class_<BoundStateMachine, std::shared_ptr<BoundStateMachine>>(
      module, "StateMachine",
      "OBC state machine made of modes, transitions and a telecommand timeline.")
      .def(py::init<std::string, std::vector<obc::Mode>, std::vector<obc::Transition>,
                    const py::object &>(),
           py::arg("initial"), py::arg("modes"),
           py::arg("transitions") = std::vector<obc::Transition>{},
           py::arg("timeline") = py::none(),
           "Create the state machine that starts in the mode named initial. modes are the "
           "top-level modes (at least one, with unique names) and transitions the rules between "
           "mode paths. timeline lists telecommands as (elapsed seconds, name) entries.")
      .def_property_readonly("initial",
                             [](const BoundStateMachine &self) { return self.definition.initial; })
      .def_property_readonly(
          "modes",
          [](const BoundStateMachine &self) { return py::tuple(py::cast(self.definition.modes)); })
      .def_property_readonly("transitions",
                             [](const BoundStateMachine &self) {
                               return py::tuple(py::cast(self.definition.transitions));
                             })
      .def_readonly("timeline", &BoundStateMachine::timeline)
      .def(
          "to_puml",
          [](const py::object &self, const py::object &title) {
            return py::module_::import("GenADCS.backends.shared.obc_puml")
                .attr("state_machine_to_puml")(self, title);
          },
          py::arg("title") = py::none(),
          "Return this state machine as the text of a PlantUML state diagram. title is an optional "
          "diagram title.")
      .def(
          "export_puml",
          [](const py::object &self, const py::object &path, const py::object &title) {
            return py::module_::import("GenADCS.backends.shared.obc_puml")
                .attr("export_state_machine_puml")(self, path, title);
          },
          py::arg("path"), py::arg("title") = py::none(),
          "Write this state machine as a PlantUML file at path and return the path of the file. "
          "title is an optional diagram title.");

  py::class_<BoundOBCSubsystem, std::shared_ptr<BoundOBCSubsystem>>(
      module, "OBCSubsystem",
      "On-board computer that runs the mission state machine and the FDIR every N steps.")
      .def(py::init([](std::shared_ptr<BoundStateMachine> state_machine,
                       std::shared_ptr<obc::FDIR> fdir, int N, const py::object &timeline,
                       std::string estimator_failure, const py::object &ticks) {
             int hold_ticks;
             try {
               if (!py::isinstance<py::int_>(ticks) || py::isinstance<py::bool_>(ticks))
                 throw py::value_error("estimator_hold_ticks must be an integer");
               hold_ticks = ticks.cast<int>();
             } catch (const py::cast_error &) {
               throw py::value_error("estimator_hold_ticks must be a nonnegative 32-bit integer");
             }
             return std::make_shared<BoundOBCSubsystem>(std::move(state_machine), std::move(fdir),
                                                        N, timeline, std::move(estimator_failure),
                                                        hold_ticks);
           }),
           py::arg("state_machine") = nullptr, py::arg("fdir") = nullptr, py::arg("N") = 1,
           py::arg("timeline") = py::none(), py::kw_only(), py::arg("estimator_failure") = "raise",
           py::arg("estimator_hold_ticks") = 0,
           "Create the on-board computer from an optional state_machine and fdir. N is the number "
           "of integration steps between OBC updates (at least 1) and timeline lists telecommands "
           "as (elapsed seconds, name) entries. estimator_failure is raise, zero or hold and sets "
           "the response to an attitude estimator failure; hold needs a positive "
           "estimator_hold_ticks, counted in ADCS updates, and zero and hold need a state machine.")
      .def_readonly("estimator_failure", &BoundOBCSubsystem::estimator_failure)
      .def_readonly("estimator_hold_ticks", &BoundOBCSubsystem::estimator_hold_ticks)
      .def_readonly("state_machine", &BoundOBCSubsystem::state_machine)
      .def_readonly("fdir", &BoundOBCSubsystem::fdir)
      .def_readonly("N", &BoundOBCSubsystem::N)
      .def_readonly("timeline", &BoundOBCSubsystem::timeline)
      .def(
          "to_puml",
          [](const BoundOBCSubsystem &self, const py::object &title) {
            if (!self.state_machine) {
              throw std::invalid_argument("OBCSubsystem has no state_machine");
            }
            return py::module_::import("GenADCS.backends.shared.obc_puml")
                .attr("state_machine_to_puml")(self.state_machine, title);
          },
          py::arg("title") = py::none(),
          "Return the state machine of this subsystem as the text of a PlantUML state diagram. "
          "title is an optional diagram title. Raises ValueError without a state machine.")
      .def(
          "export_puml",
          [](const BoundOBCSubsystem &self, const py::object &path, const py::object &title) {
            if (!self.state_machine) {
              throw std::invalid_argument("OBCSubsystem has no state_machine");
            }
            return py::module_::import("GenADCS.backends.shared.obc_puml")
                .attr("export_state_machine_puml")(self.state_machine, path, title);
          },
          py::arg("path"), py::arg("title") = py::none(),
          "Write the state machine of this subsystem as a PlantUML file at path and return the "
          "path of the file. title is an optional diagram title. Raises ValueError without a state "
          "machine.");
}
