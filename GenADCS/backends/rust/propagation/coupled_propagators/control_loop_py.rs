use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::controllers::allocator::{
    Allocator, L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator,
};
use adcs_subsystem::controllers::attitude_controller::AttitudeController;
use adcs_subsystem::controllers::bcross::BCross;
use adcs_subsystem::controllers::bdot::BDot;
use adcs_subsystem::controllers::controller::{Controller, NoController};
use adcs_subsystem::controllers::desaturation::{
    Desaturation, HoganSchaubManagement, NoDesaturation,
};
use adcs_subsystem::controllers::feedback::{
    Feedback, GainInput, MRPFeedbackLinearized, Mat3, QuaternionPD,
};
use adcs_subsystem::controllers::feedforward::{Feedforward, Passthrough};
use adcs_subsystem::controllers::lovera::Lovera;
use adcs_subsystem::controllers::magspin::MagSpin;
use adcs_subsystem::controllers::runtime::{prepare_controllers, ControllerTable};
use adcs_subsystem::controllers::wisniewski::Wisniewski;
use adcs_subsystem::controllers::wisniewski_pd::WisniewskiPD;
use adcs_subsystem::goals::{
    shared_field_model, AlongTrackGoal, AngularRateGoal, AntiBFieldGoal, BFieldGoal,
    CoordinateFMCGoal, CoordinateGoal, CrossTrackGoal, Goal, NadirGoal, NoGoal, PerpBFieldGoal,
    QuaternionGoal, SunGoal, TwoVectorGoal, VectorGoal, VelocityGoal, ZenithGoal,
};
use adcs_subsystem::state_machine::{
    prepare_adcs_sm, ADCSMode, ADCSStateMachine, ADCSTimelineTarget, DeviceMaskSpec,
    GoalTable as AdcsGoalTable, ModeEstimator, GOAL_ALONG_TRACK, GOAL_ANGULAR_RATE,
    GOAL_ANTI_BFIELD, GOAL_BFIELD, GOAL_COORDINATE, GOAL_COORDINATE_FMC, GOAL_CROSS_TRACK,
    GOAL_NADIR, GOAL_NONE, GOAL_PARAM_WIDTH, GOAL_PERP_BFIELD, GOAL_QUATERNION, GOAL_SUN,
    GOAL_TWO_VECTOR, GOAL_VECTOR, GOAL_VELOCITY, GOAL_ZENITH,
};
use numpy::IntoPyArray;
use obc_subsystem::fdir::{
    ACEMonitor, AngularRateMonitor, CovarianceMonitor, FdirMonitorSpec, WheelSaturationMonitor,
    FDIR,
};
use obc_subsystem::obc_subsystem::OBCSubsystem;
use obc_subsystem::runtime::{prepare_obc_with_rw_limits, GoalTable as ObcGoalTable};
use obc_subsystem::state_machine::{
    ADCSBinding, After, And, Completion, EstimatorFailed, EstimatorValid, FDIRTriggered,
    GroundStationElevationAbove, HardwareMaskSpec, HoldFor, InEclipse, InFOV, MissionTimeAfter,
    Mode, ModeBindings, Not, Or, StateMachine, SunAngleAbove, SunAngleBelow, Telecommand,
    ThresholdTrigger, TimelineEntry, Transition, Trigger, Unavailable,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::control_loop::{mask, CommandSession, ControlLoopContext, SessionUpdate};
use super::process_model::ProcessModel;
use super::sensor_sampling_py::{estimate_state_from_py, estimator_model_for, process_model_for};
use super::simulation_sampling::ModelSatellite;
use super::simulation_sampling::{EstimateState, SimulationSampler};
use super::Runtime;

fn mat3_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Mat3> {
    let m: Vec<Vec<f64>> = if obj.hasattr("tolist")? {
        obj.call_method0("tolist")?.extract()?
    } else {
        obj.extract()?
    };
    if m.len() != 3 || m.iter().any(|r| r.len() != 3) {
        return Err(PyValueError::new_err("expected 3x3 matrix"));
    }
    Ok([
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ])
}

// Goals and OBC conditions access the same file as dynamics and sensors.
// Defer reading it until a Sun goal or a Sun-dependent trigger needs it.
struct GoalEphemeris<'a> {
    runtime: &'a Bound<'a, PyAny>,
    cache: &'a mut ephemeris_native::EphemerisCache,
}

impl GoalEphemeris<'_> {
    fn load(&mut self) -> PyResult<ephemeris_native::NativeEphemeris> {
        let path: std::path::PathBuf = self.runtime.getattr("ephemeris_path")?.extract()?;
        self.cache.load(&path).map_err(PyValueError::new_err)
    }
}

/// Lowered goal, its kind, its parameter record and its name.
type ExtractedGoal = (
    Arc<dyn Goal + Send + Sync>,
    i32,
    [f64; GOAL_PARAM_WIDTH],
    String,
);

fn extract_goal(obj: Bound<'_, PyAny>, eph: &mut GoalEphemeris<'_>) -> PyResult<ExtractedGoal> {
    // Lower once at setup. The record requires every field for this kind,
    // including any optional values already resolved by the constructor.
    let record = obj
        .py()
        .import("GenADCS.backends.shared.goal_records")?
        .getattr("lower_goal")?
        .call1((obj,))?;
    let kind: i32 = record.getattr("kind")?.extract()?;
    let boresight =
        || -> PyResult<Option<[f64; 3]>> { Ok(Some(record.getattr("boresight")?.extract()?)) };
    let constrain_roll = || -> PyResult<bool> { record.getattr("constrain_roll")?.extract() };
    match kind {
        GOAL_NONE => Ok((Arc::new(NoGoal), GOAL_NONE, [0.0; 4], "NoGoal".to_string())),
        GOAL_NADIR => {
            let g = NadirGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_NADIR, [0.0; 4], "NadirGoal".to_string()))
        }
        GOAL_ZENITH => {
            let g = ZenithGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_ZENITH, [0.0; 4], "ZenithGoal".to_string()))
        }
        GOAL_ALONG_TRACK => {
            let g = AlongTrackGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_ALONG_TRACK,
                [0.0; 4],
                "AlongTrackGoal".to_string(),
            ))
        }
        GOAL_CROSS_TRACK => {
            let g = CrossTrackGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_CROSS_TRACK,
                [0.0; 4],
                "CrossTrackGoal".to_string(),
            ))
        }
        GOAL_VELOCITY => {
            let g = VelocityGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_VELOCITY,
                [0.0; 4],
                "VelocityGoal".to_string(),
            ))
        }
        GOAL_SUN => {
            let roll_reference: String = record.getattr("roll_reference")?.extract()?;
            let g = SunGoal::from_ephemeris_with_options(
                Arc::new(eph.load()?),
                boresight()?,
                constrain_roll()?,
            )
            .and_then(|goal| goal.with_roll_reference(&roll_reference))
            .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_SUN, [0.0; 4], "SunGoal".to_string()))
        }
        // Field goals are bound to the simulation's field model in
        // build_control_loop_context.
        GOAL_BFIELD => {
            let g = BFieldGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_BFIELD, [0.0; 4], "BFieldGoal".to_string()))
        }
        GOAL_ANTI_BFIELD => {
            let g = AntiBFieldGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_ANTI_BFIELD,
                [0.0; 4],
                "AntiBFieldGoal".to_string(),
            ))
        }
        GOAL_PERP_BFIELD => {
            let g = PerpBFieldGoal::with_options(boresight()?, constrain_roll()?)
                .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_PERP_BFIELD,
                [0.0; 4],
                "PerpBFieldGoal".to_string(),
            ))
        }
        GOAL_COORDINATE => {
            let lat: f64 = record.getattr("lat_deg")?.extract()?;
            let lon: f64 = record.getattr("lon_deg")?.extract()?;
            let alt_km: f64 = record.getattr("alt_km")?.extract()?;
            let boresight = boresight()?;
            let g = CoordinateGoal::new(lat, lon, Some(alt_km))
                .and_then(|g| g.with_boresight(boresight))
                .map_err(PyValueError::new_err)?
                .with_constrain_roll(constrain_roll()?);
            Ok((
                Arc::new(g),
                GOAL_COORDINATE,
                [lat, lon, alt_km, 0.0],
                "CoordinateGoal".to_string(),
            ))
        }
        GOAL_COORDINATE_FMC => {
            let lat: f64 = record.getattr("lat_deg")?.extract()?;
            let lon: f64 = record.getattr("lon_deg")?.extract()?;
            let alt_km: f64 = record.getattr("alt_km")?.extract()?;
            let fmc: f64 = record.getattr("fmc_level")?.extract()?;
            let max_off_nadir: f64 = record.getattr("max_off_nadir_deg")?.extract()?;
            let g = CoordinateFMCGoal::new(lat, lon, Some(alt_km), Some(fmc), Some(max_off_nadir))
                .map_err(PyValueError::new_err)?
                .with_constrain_roll(constrain_roll()?);
            Ok((
                Arc::new(g),
                GOAL_COORDINATE_FMC,
                [lat, lon, alt_km, fmc],
                "CoordinateFMCGoal".to_string(),
            ))
        }
        GOAL_QUATERNION => {
            let q = record.getattr("quaternion")?.extract()?;
            let rate = Some(record.getattr("rate")?.extract()?);
            let g = QuaternionGoal::new(q, rate).map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_QUATERNION,
                q,
                "QuaternionGoal".to_string(),
            ))
        }
        GOAL_ANGULAR_RATE => {
            let w = record.getattr("rate")?.extract()?;
            let g = AngularRateGoal::new(w).map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_ANGULAR_RATE,
                [w[0], w[1], w[2], 0.0],
                "AngularRateGoal".to_string(),
            ))
        }
        GOAL_VECTOR => {
            let iv = record.getattr("inertial_vector")?.extract()?;
            let ba = record.getattr("body_axis")?.extract()?;
            let ir = record.getattr("inertial_roll")?.extract()?;
            let br = record.getattr("body_roll")?.extract()?;
            let cr = constrain_roll()?;
            let g = VectorGoal::new(iv, Some(ba), ir, br, cr).map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_VECTOR,
                [0.0; GOAL_PARAM_WIDTH],
                "VectorGoal".to_string(),
            ))
        }
        GOAL_TWO_VECTOR => {
            let iv1 = record.getattr("inertial_first")?.extract()?;
            let iv2 = record.getattr("inertial_second")?.extract()?;
            let bv1 = record.getattr("body_first")?.extract()?;
            let bv2 = record.getattr("body_second")?.extract()?;
            let g = TwoVectorGoal::new([iv1, iv2], [bv1, bv2]).map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_TWO_VECTOR,
                [0.0; GOAL_PARAM_WIDTH],
                "TwoVectorGoal".to_string(),
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported goal kind: {other}"
        ))),
    }
}

fn extract_controller(input: Bound<'_, PyAny>) -> PyResult<Option<Arc<dyn Controller>>> {
    if input.is_none() {
        return Ok(None);
    }
    let obj = input
        .py()
        .import("GenADCS.backends.shared.controller_records")?
        .call_method1("lower_controller", (input, "Rust"))?;
    let name: String = obj.getattr("kind")?.extract()?;
    match name.as_str() {
        "NoController" => Ok(Some(Arc::new(NoController))),
        "BDot" => {
            let gain: f64 = obj.getattr("gain")?.extract()?;
            Ok(Some(Arc::new(
                BDot::new(gain).map_err(PyValueError::new_err)?,
            )))
        }
        "BCross" => {
            let gain: f64 = obj.getattr("gain")?.extract()?;
            Ok(Some(Arc::new(
                BCross::new(gain).map_err(PyValueError::new_err)?,
            )))
        }
        "Lovera" => {
            let kp = GainInput::Matrix(obj.getattr("kp")?.extract()?);
            let kd = GainInput::Matrix(obj.getattr("kd")?.extract()?);
            let epsilon: f64 = obj.getattr("epsilon")?.extract()?;
            let mut law = Lovera::new(kp, kd, epsilon).map_err(PyValueError::new_err)?;
            law.gyro_compensation = obj.getattr("gyro_compensation")?.extract()?;
            Ok(Some(Arc::new(law)))
        }
        "Wisniewski" => {
            let lambda_s = GainInput::Matrix(obj.getattr("lambda_s")?.extract()?);
            let lambda_q = GainInput::Matrix(obj.getattr("lambda_q")?.extract()?);
            let mut law = Wisniewski::new(lambda_s, lambda_q).map_err(PyValueError::new_err)?;
            law.gyro_compensation = obj.getattr("gyro_compensation")?.extract()?;
            Ok(Some(Arc::new(law)))
        }
        "WisniewskiPD" => {
            let kp = GainInput::Matrix(obj.getattr("kp")?.extract()?);
            let kd = GainInput::Matrix(obj.getattr("kd")?.extract()?);
            let mut law = WisniewskiPD::new(kp, kd).map_err(PyValueError::new_err)?;
            law.gyro_compensation = obj.getattr("gyro_compensation")?.extract()?;
            Ok(Some(Arc::new(law)))
        }
        "MagSpin" => {
            let axis = obj.getattr("axis")?.extract()?;
            let target_momentum: f64 = obj.getattr("target_momentum")?.extract()?;
            let tol_ss: f64 = obj.getattr("tol_ss")?.extract()?;
            let tol_p: f64 = obj.getattr("tol_p")?.extract()?;
            let k: f64 = obj.getattr("k")?.extract()?;
            let max_dipole: Option<f64> = obj.getattr("max_dipole")?.extract()?;
            Ok(Some(Arc::new(
                MagSpin::new(axis, target_momentum, tol_ss, tol_p, k, max_dipole)
                    .map_err(PyValueError::new_err)?,
            )))
        }
        "AttitudeController" => {
            let kp = GainInput::Matrix(obj.getattr("kp")?.extract()?);
            let kd = GainInput::Matrix(obj.getattr("kd")?.extract()?);
            let feedback: Arc<dyn Feedback> = match obj.getattr("feedback")?.extract::<&str>()? {
                "MRPFeedbackLinearized" => {
                    Arc::new(MRPFeedbackLinearized::new(kp, kd).map_err(PyValueError::new_err)?)
                }
                "QuaternionPD" => {
                    Arc::new(QuaternionPD::new(kp, kd).map_err(PyValueError::new_err)?)
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported feedback: {other}"
                    )))
                }
            };
            let feedforward: Arc<dyn Feedforward> =
                match obj.getattr("feedforward")?.extract::<&str>()? {
                    "Passthrough" => Arc::new(Passthrough),
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unsupported feedforward: {other}"
                        )))
                    }
                };
            let allocator: Arc<dyn Allocator> = match obj.getattr("allocator")?.extract::<&str>()? {
                "L2Allocator" => Arc::new(L2Allocator),
                "LInfinityAllocator" => Arc::new(LInfinityAllocator),
                "LPAllocator" => Arc::new(LPAllocator),
                "QPAllocator" => Arc::new(QPAllocator),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported allocator: {other}"
                    )))
                }
            };
            let desaturation: Arc<dyn Desaturation> =
                match obj.getattr("desaturation")?.extract::<&str>()? {
                    "NoDesaturation" => Arc::new(NoDesaturation),
                    "HoganSchaubManagement" => {
                        let gain = obj.getattr("gain")?.extract()?;
                        let mtq_gain = obj.getattr("mtq_gain")?.extract()?;
                        let target = obj.getattr("target_momentum")?;
                        let hs = if target.is_instance_of::<PyTuple>() {
                            HoganSchaubManagement::new_per_wheel(gain, target.extract()?, mtq_gain)
                        } else {
                            HoganSchaubManagement::new(gain, target.extract()?, mtq_gain)
                        };
                        Arc::new(hs.map_err(PyValueError::new_err)?)
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unsupported desaturation: {other}"
                        )))
                    }
                };
            Ok(Some(Arc::new(AttitudeController::new(
                feedback,
                Some(feedforward),
                Some(allocator),
                Some(desaturation),
            ))))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported controller type: {other}"
        ))),
    }
}

fn parse_device_mask(obj: Bound<'_, PyAny>) -> PyResult<DeviceMaskSpec> {
    let mut map = BTreeMap::new();
    if obj.is_none() {
        return Ok(map);
    }
    let dict = obj.cast::<PyDict>()?;
    for (k, v) in dict.iter() {
        map.insert(k.extract::<String>()?, v.extract::<bool>()?);
    }
    Ok(map)
}

fn parse_opt_mask(obj: &Bound<'_, PyAny>) -> PyResult<Option<HardwareMaskSpec>> {
    if obj.is_none() {
        return Ok(None);
    }
    Ok(Some(parse_device_mask(obj.clone())?))
}

fn extract_f64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>, attr: &str) -> PyResult<Vec<f64>> {
    let val = obj.getattr(attr)?;
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (val, "float64"))?
        .call_method0("ravel")?;
    arr.call_method0("tolist")?.extract()
}

fn extract_mode_estimator(
    py: Python<'_>,
    obj: Bound<'_, PyAny>,
) -> PyResult<Option<ModeEstimator>> {
    if obj.is_none() {
        return Ok(None);
    }
    let name: String = obj.get_type().name()?.extract()?;
    let est = match name.as_str() {
        "AttitudeQUEST" => {
            let weights = if obj.getattr("weights")?.is_none() {
                None
            } else {
                Some(extract_f64_vec(py, &obj, "weights")?)
            };
            ModeEstimator::Quest(
                adcs_subsystem::estimator::attitude_estimator::attitude_determination::AttitudeQUEST::new(
                    weights,
                    Vec::new(),
                )
                .map_err(PyValueError::new_err)?,
            )
        }
        "AttitudeTRIAD" => ModeEstimator::Triad(
            adcs_subsystem::estimator::attitude_estimator::attitude_determination::AttitudeTRIAD::new(
                Vec::new(),
            )
            .map_err(PyValueError::new_err)?,
        ),
        "AttitudeMEKF" | "AttitudeSequentialUKF" | "AttitudeBatchedUKF" | "AttitudeSequentialSRUKF" => {
            let qv = extract_f64_vec(py, &obj, "quaternion")?;
            let wv = extract_f64_vec(py, &obj, "rate")?;
            let pv = extract_f64_vec(py, &obj, "covariance")?;
            let av = extract_f64_vec(py, &obj, "acceleration_psd")?;
            let q: [f64; 4] = qv.try_into().map_err(|_| PyValueError::new_err("invalid quaternion"))?;
            let w: [f64; 3] = wv.try_into().map_err(|_| PyValueError::new_err("invalid rate"))?;
            let p = std::array::from_fn(|i| std::array::from_fn(|j| pv[6 * i + j]));
            let a = std::array::from_fn(|i| std::array::from_fn(|j| av[3 * i + j]));
            let base = adcs_subsystem::estimator::attitude_estimator::base::AttitudeEstimator::new(
                q,
                w,
                p,
                a,
                Vec::new(),
            )
            .map_err(PyValueError::new_err)?;
            match name.as_str() {
                "AttitudeMEKF" => ModeEstimator::Mekf(base),
                "AttitudeSequentialUKF" => ModeEstimator::Ukf(
                    adcs_subsystem::estimator::attitude_estimator::attitude_sequential_ukf::AttitudeSequentialUKF::new(
                        base,
                        obj.getattr("alpha")?.extract()?,
                        obj.getattr("beta")?.extract()?,
                        obj.getattr("kappa")?.extract()?,
                    )
                    .map_err(PyValueError::new_err)?
                    .with_fine_sensor_underweighting(
                        obj.getattr("fine_sensor_underweighting")?.extract()?,
                    )
                    .with_fine_sensor_no_reading_update(
                        obj.getattr("fine_sensor_no_reading_update")?.extract()?,
                    ),
                ),
                "AttitudeBatchedUKF" => ModeEstimator::BatchedUkf(
                    adcs_subsystem::estimator::attitude_estimator::attitude_batched_ukf::AttitudeBatchedUKF::new(
                        base,
                        obj.getattr("alpha")?.extract()?,
                        obj.getattr("beta")?.extract()?,
                        obj.getattr("kappa")?.extract()?,
                    )
                    .map_err(PyValueError::new_err)?,
                ),
                _ => ModeEstimator::Srukf(
                    adcs_subsystem::estimator::attitude_estimator::attitude_sequential_srukf::AttitudeSequentialSRUKF::new(
                        base,
                        obj.getattr("alpha")?.extract()?,
                        obj.getattr("beta")?.extract()?,
                        obj.getattr("kappa")?.extract()?,
                    )
                    .map_err(PyValueError::new_err)?
                    .with_fine_sensor_underweighting(
                        obj.getattr("fine_sensor_underweighting")?.extract()?,
                    )
                    .with_fine_sensor_no_reading_update(
                        obj.getattr("fine_sensor_no_reading_update")?.extract()?,
                    ),
                ),
            }
        }
        "AttitudeEKF" => {
            let qv = extract_f64_vec(py, &obj, "quaternion")?;
            let wv = extract_f64_vec(py, &obj, "rate")?;
            let pv = extract_f64_vec(py, &obj, "covariance")?;
            let av = extract_f64_vec(py, &obj, "acceleration_psd")?;
            let q: [f64; 4] = qv.try_into().map_err(|_| PyValueError::new_err("invalid quaternion"))?;
            let w: [f64; 3] = wv.try_into().map_err(|_| PyValueError::new_err("invalid rate"))?;
            let p = std::array::from_fn(|i| std::array::from_fn(|j| pv[7 * i + j]));
            let a = std::array::from_fn(|i| std::array::from_fn(|j| av[3 * i + j]));
            ModeEstimator::Ekf(
                adcs_subsystem::estimator::attitude_estimator::attitude_ekf::AttitudeEKF::new(
                    q,
                    w,
                    p,
                    a,
                    Vec::new(),
                )
                .map_err(PyValueError::new_err)?,
            )
        }
        // The loop builds the runtime state of every mode estimator itself
        // (build_control_loop_context); the native mode keeps none for these.
        "AugmentedAttitudeMEKF" | "AugmentedAttitudeUKF" | "AugmentedAttitudeSRUKF"
        | "AttitudeREQUEST" => return Ok(None),
        _ => {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "unsupported ADCSMode estimator: {name}"
            )))
        }
    };
    Ok(Some(est))
}

// `masks` is the shared GenADCS.backends.shared.device_masks.DeviceMaskResolver:
// it resolves every kind of device key and returns the mask keyed by one
// canonical name per device, which the native state machines match exactly.
fn extract_adcs_sm(
    obj: &Bound<'_, PyAny>,
    masks: &Bound<'_, PyAny>,
    eph: &mut GoalEphemeris<'_>,
) -> PyResult<ADCSStateMachine> {
    let initial: String = obj.getattr("initial")?.extract()?;
    let mut modes = Vec::new();
    for item in obj.getattr("modes")?.try_iter()? {
        let m = item?;
        let name: String = m.getattr("name")?.extract()?;
        let (goal_arc, goal_kind, goal_params, goal_label) = extract_goal(m.getattr("goal")?, eph)?;
        let ctrl_arc = extract_controller(m.getattr("controller")?)?;
        let sensors = parse_device_mask(masks.call_method1("sensors", (m.getattr("sensors")?,))?)?;
        let actuators =
            parse_device_mask(masks.call_method1("actuators", (m.getattr("actuators")?,))?)?;
        let mode_est = if m.hasattr("estimator")? {
            extract_mode_estimator(obj.py(), m.getattr("estimator")?)?
        } else {
            None
        };
        let reset_est = if m.hasattr("reset_estimator")? {
            m.getattr("reset_estimator")?.extract::<bool>()?
        } else {
            false
        };
        modes.push(
            ADCSMode::new(
                name,
                Some(goal_arc),
                goal_kind,
                goal_params,
                goal_label,
                ctrl_arc,
                sensors,
                actuators,
            )
            .map_err(PyValueError::new_err)?
            .with_estimator(mode_est, reset_est),
        );
    }
    let mut timeline = Vec::new();
    let tl_obj = obj.getattr("timeline")?;
    if !tl_obj.is_none() {
        for item in tl_obj.try_iter()? {
            let item = item?;
            let tup = item.cast::<PyTuple>()?;
            let t: f64 = tup.get_item(0)?.extract()?;
            let target = tup.get_item(1)?;
            if let Ok(m_name) = target.extract::<String>() {
                timeline.push((t, ADCSTimelineTarget::ModeName(m_name)));
            } else {
                let (goal, kind, params, label) = extract_goal(target, eph)?;
                timeline.push((
                    t,
                    ADCSTimelineTarget::GoalSpec {
                        goal,
                        kind,
                        params,
                        label,
                    },
                ));
            }
        }
    }
    ADCSStateMachine::new(initial, modes, timeline).map_err(PyValueError::new_err)
}

fn extract_obc_mode(
    obj: &Bound<'_, PyAny>,
    masks: &Bound<'_, PyAny>,
    eph: &mut GoalEphemeris<'_>,
) -> PyResult<Mode> {
    let name: String = obj.getattr("name")?.extract()?;
    let initial_submode: Option<String> = obj.getattr("initial_submode")?.extract()?;
    let duration: Option<f64> = obj.getattr("duration")?.extract()?;
    let auto_target: Option<String> = obj.getattr("auto_target")?.extract()?;
    let mut submodes = Vec::new();
    for item in obj.getattr("submodes")?.try_iter()? {
        let item = item?;
        submodes.push(extract_obc_mode(&item, masks, eph)?);
    }
    let mut bindings = ModeBindings::default();
    let b_obj = obj.getattr("bindings")?;
    if !b_obj.is_none() {
        let d = b_obj.cast::<PyDict>()?;
        if let Some(adcs_val) = d.get_item("adcs")? {
            if let Ok(s) = adcs_val.extract::<String>() {
                bindings.adcs = Some(ADCSBinding::ModeName(s));
            } else if let Ok(tup) = adcs_val.cast::<PyTuple>() {
                let m_name: String = tup.get_item(0)?.extract()?;
                let (g, _, _, _) = extract_goal(tup.get_item(1)?, eph)?;
                bindings.adcs = Some(ADCSBinding::ModeAndGoal(m_name, g));
            } else if !adcs_val.is_none() {
                let (g, _, _, _) = extract_goal(adcs_val, eph)?;
                bindings.adcs = Some(ADCSBinding::GoalOnly(g));
            }
        }
        if let Some(s_val) = d.get_item("sensors")? {
            bindings.sensors = parse_opt_mask(&masks.call_method1("sensors", (s_val,))?)?;
        }
        if let Some(a_val) = d.get_item("actuators")? {
            bindings.actuators = parse_opt_mask(&masks.call_method1("actuators", (a_val,))?)?;
        }
    }
    Mode::new(
        name,
        submodes,
        initial_submode,
        duration,
        auto_target,
        bindings,
    )
    .map_err(PyValueError::new_err)
}

fn extract_obc_timeline(
    obj: &Bound<'_, PyAny>,
    eph: &mut GoalEphemeris<'_>,
) -> PyResult<Vec<TimelineEntry>> {
    let mut out = Vec::new();
    if obj.is_none() {
        return Ok(out);
    }
    for item in obj.try_iter()? {
        let item = item?;
        let tup = item.cast::<PyTuple>()?;
        let t: f64 = tup.get_item(0)?.extract()?;
        let cmd: String = tup.get_item(1)?.extract()?;
        let g = if tup.len() >= 3 && !tup.get_item(2)?.is_none() {
            Some(extract_goal(tup.get_item(2)?, eph)?.0)
        } else {
            None
        };
        out.push((t, cmd, g));
    }
    Ok(out)
}

#[derive(FromPyObject)]
struct VisibilityInput<'py> {
    lat: f64,
    lon: f64,
    alt_km: f64,
    max_off_nadir_deg: f64,
    negate: bool,
    goal: Option<Bound<'py, PyAny>>,
}

#[derive(FromPyObject)]
struct StationInput {
    lat: f64,
    lon: f64,
    alt_km: f64,
    min_el_deg: f64,
    negate: bool,
}

#[derive(FromPyObject)]
struct TransitionInput<'py> {
    source: String,
    target: String,
    priority: i32,
    trigger: Bound<'py, PyAny>,
}

fn extract_obc_trigger(
    trig_obj: &Bound<'_, PyAny>,
    masks: &Bound<'_, PyAny>,
    eph: &mut GoalEphemeris<'_>,
) -> PyResult<Trigger> {
    let kind = trig_obj
        .py()
        .import("GenADCS.backends.shared.mission")?
        .call_method1("trigger_kind", (trig_obj,))?;
    match kind.extract::<&str>()? {
        "Telecommand" => {
            let command: String = trig_obj.getattr("command")?.extract()?;
            let g_obj = trig_obj.getattr("goal")?;
            let goal = if g_obj.is_none() {
                None
            } else {
                Some(extract_goal(g_obj, eph)?.0)
            };
            let sensors =
                parse_opt_mask(&masks.call_method1("sensors", (trig_obj.getattr("sensors")?,))?)?;
            let actuators = parse_opt_mask(
                &masks.call_method1("actuators", (trig_obj.getattr("actuators")?,))?,
            )?;
            Ok(Trigger::Telecommand(
                Telecommand::new(command, goal, sensors, actuators)
                    .map_err(PyValueError::new_err)?,
            ))
        }
        "InFOV" => {
            let input: VisibilityInput<'_> = trig_obj.extract()?;
            let goal = match input.goal {
                Some(obj) => Some(extract_goal(obj, eph)?.0),
                None => None,
            };
            Ok(Trigger::InFOV(
                InFOV::new(
                    input.lat,
                    input.lon,
                    input.alt_km,
                    input.max_off_nadir_deg,
                    input.negate,
                    goal,
                )
                .map_err(PyValueError::new_err)?,
            ))
        }
        "Completion" => Ok(Trigger::Completion(Completion)),
        "After" => {
            let dur: f64 = trig_obj.getattr("duration")?.extract()?;
            Ok(Trigger::After(
                After::new(dur).map_err(PyValueError::new_err)?,
            ))
        }
        "FDIRTriggered" => {
            let monitor: Option<String> = trig_obj.getattr("monitor")?.extract()?;
            Ok(Trigger::FDIRTriggered(FDIRTriggered { monitor }))
        }
        "And" => {
            let mut trigs = Vec::new();
            for sub in trig_obj.getattr("triggers")?.try_iter()? {
                let sub = sub?;
                trigs.push(extract_obc_trigger(&sub, masks, eph)?);
            }
            Ok(Trigger::And(
                And::new(trigs).map_err(PyValueError::new_err)?,
            ))
        }
        "Or" => {
            let mut trigs = Vec::new();
            for sub in trig_obj.getattr("triggers")?.try_iter()? {
                let sub = sub?;
                trigs.push(extract_obc_trigger(&sub, masks, eph)?);
            }
            Ok(Trigger::Or(Or::new(trigs).map_err(PyValueError::new_err)?))
        }
        "Not" => {
            let sub = extract_obc_trigger(&trig_obj.getattr("trigger")?, masks, eph)?;
            Ok(Trigger::Not(Not::new(sub).map_err(PyValueError::new_err)?))
        }
        "Unavailable" => {
            let sub = extract_obc_trigger(&trig_obj.getattr("trigger")?, masks, eph)?;
            Ok(Trigger::Unavailable(
                Unavailable::new(sub).map_err(PyValueError::new_err)?,
            ))
        }
        "RateBelow" => Ok(Trigger::RateBelow(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "RateBelow")
                .map_err(PyValueError::new_err)?,
        )),
        "RateAbove" => Ok(Trigger::RateAbove(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "RateAbove")
                .map_err(PyValueError::new_err)?,
        )),
        "ACEBelow" => Ok(Trigger::ACEBelow(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "ACEBelow")
                .map_err(PyValueError::new_err)?,
        )),
        "ACEAbove" => Ok(Trigger::ACEAbove(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "ACEAbove")
                .map_err(PyValueError::new_err)?,
        )),
        "WheelAbove" => Ok(Trigger::WheelAbove(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "WheelAbove")
                .map_err(PyValueError::new_err)?,
        )),
        "WheelBelow" => Ok(Trigger::WheelBelow(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "WheelBelow")
                .map_err(PyValueError::new_err)?,
        )),
        "CovarianceAbove" => Ok(Trigger::CovarianceAbove(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "CovarianceAbove")
                .map_err(PyValueError::new_err)?,
        )),
        "CovarianceBelow" => Ok(Trigger::CovarianceBelow(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "CovarianceBelow")
                .map_err(PyValueError::new_err)?,
        )),
        "InEclipse" => {
            let negate: bool = trig_obj.getattr("negate")?.extract()?;
            Ok(Trigger::InEclipse(InEclipse::new(negate)))
        }
        "HoldFor" => {
            let sub = extract_obc_trigger(&trig_obj.getattr("trigger")?, masks, eph)?;
            let duration: f64 = trig_obj.getattr("duration")?.extract()?;
            Ok(Trigger::HoldFor(
                HoldFor::new(sub, duration).map_err(PyValueError::new_err)?,
            ))
        }
        "MissionTimeAfter" => {
            let time_s: f64 = trig_obj.getattr("time_s")?.extract()?;
            Ok(Trigger::MissionTimeAfter(
                MissionTimeAfter::new(time_s).map_err(PyValueError::new_err)?,
            ))
        }
        "GroundStationElevationAbove" => {
            let input: StationInput = trig_obj.extract()?;
            Ok(Trigger::GroundStationElevationAbove(
                GroundStationElevationAbove::new(
                    input.lat,
                    input.lon,
                    input.alt_km,
                    input.min_el_deg,
                    input.negate,
                )
                .map_err(PyValueError::new_err)?,
            ))
        }
        "SunAngleBelow" => {
            let boresight: [f64; 3] = trig_obj.getattr("boresight")?.extract()?;
            let max_deg: f64 = trig_obj.getattr("max_deg")?.extract()?;
            Ok(Trigger::SunAngleBelow(
                SunAngleBelow::new(boresight, max_deg).map_err(PyValueError::new_err)?,
            ))
        }
        "SunAngleAbove" => {
            let boresight: [f64; 3] = trig_obj.getattr("boresight")?.extract()?;
            let min_deg: f64 = trig_obj.getattr("min_deg")?.extract()?;
            Ok(Trigger::SunAngleAbove(
                SunAngleAbove::new(boresight, min_deg).map_err(PyValueError::new_err)?,
            ))
        }
        "AltitudeBelow" => Ok(Trigger::AltitudeBelow(
            ThresholdTrigger::new(trig_obj.getattr("alt_m")?.extract()?, "AltitudeBelow")
                .map_err(PyValueError::new_err)?,
        )),
        "AltitudeAbove" => Ok(Trigger::AltitudeAbove(
            ThresholdTrigger::new(trig_obj.getattr("alt_m")?.extract()?, "AltitudeAbove")
                .map_err(PyValueError::new_err)?,
        )),
        "WheelSaturationBelow" => Ok(Trigger::WheelSaturationBelow(
            ThresholdTrigger::new(
                trig_obj.getattr("fraction")?.extract()?,
                "WheelSaturationBelow",
            )
            .map_err(PyValueError::new_err)?,
        )),
        "WheelSaturationAbove" => Ok(Trigger::WheelSaturationAbove(
            ThresholdTrigger::new(
                trig_obj.getattr("fraction")?.extract()?,
                "WheelSaturationAbove",
            )
            .map_err(PyValueError::new_err)?,
        )),
        "RateErrorBelow" => Ok(Trigger::RateErrorBelow(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "RateErrorBelow")
                .map_err(PyValueError::new_err)?,
        )),
        "RateErrorAbove" => Ok(Trigger::RateErrorAbove(
            ThresholdTrigger::new(trig_obj.getattr("threshold")?.extract()?, "RateErrorAbove")
                .map_err(PyValueError::new_err)?,
        )),
        "EstimatorValid" => {
            let negate: bool = trig_obj.getattr("negate")?.extract()?;
            Ok(Trigger::EstimatorValid(EstimatorValid::new(negate)))
        }
        "EstimatorFailed" => {
            let negate: bool = trig_obj.getattr("negate")?.extract()?;
            Ok(Trigger::EstimatorFailed(EstimatorFailed::new(negate)))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported trigger type: {other}"
        ))),
    }
}

fn extract_obc_subsystem(
    obj: &Bound<'_, PyAny>,
    masks: &Bound<'_, PyAny>,
    eph: &mut GoalEphemeris<'_>,
) -> PyResult<OBCSubsystem> {
    let sm_obj = obj.getattr("state_machine")?;
    let sm = if sm_obj.is_none() {
        None
    } else {
        let initial: String = sm_obj.getattr("initial")?.extract()?;
        let mut modes = Vec::new();
        for item in sm_obj.getattr("modes")?.try_iter()? {
            let item = item?;
            modes.push(extract_obc_mode(&item, masks, eph)?);
        }
        let mut transitions = Vec::new();
        for item in sm_obj.getattr("transitions")?.try_iter()? {
            let tr: TransitionInput<'_> = item?.extract()?;
            let trigger = extract_obc_trigger(&tr.trigger, masks, eph)?;
            transitions.push(
                Transition::new(tr.source, tr.target, trigger, tr.priority)
                    .map_err(PyValueError::new_err)?,
            );
        }
        let tl = extract_obc_timeline(&sm_obj.getattr("timeline")?, eph)?;
        Some(StateMachine::new(initial, modes, transitions, tl).map_err(PyValueError::new_err)?)
    };

    let fdir_obj = obj.getattr("fdir")?;
    let fdir = if fdir_obj.is_none() {
        None
    } else {
        let safe_mode: String = fdir_obj.getattr("safe_mode")?.extract()?;
        let mut specs: Vec<FdirMonitorSpec> = Vec::new();
        for item in fdir_obj.getattr("monitors")?.try_iter()? {
            let m = item?;
            let name: String = m.getattr("name")?.extract()?;
            let target_mode: Option<String> = m.getattr("target_mode")?.extract()?;
            match m.get_type().name()?.extract::<String>()?.as_str() {
                "AngularRateMonitor" => {
                    let threshold: f64 = m.getattr("max_rate")?.extract()?;
                    specs.push(FdirMonitorSpec::AngularRate(
                        AngularRateMonitor::new(threshold, Some(name), target_mode)
                            .map_err(PyValueError::new_err)?,
                    ));
                }
                "WheelSaturationMonitor" => {
                    let threshold: f64 = m.getattr("max_fraction")?.extract()?;
                    specs.push(FdirMonitorSpec::WheelSaturation(
                        WheelSaturationMonitor::new(threshold, Some(name), target_mode)
                            .map_err(PyValueError::new_err)?,
                    ));
                }
                "ACEMonitor" => {
                    let threshold: f64 = m.getattr("max_ace")?.extract()?;
                    let duration: f64 = m.getattr("duration")?.extract()?;
                    let modes_obj = m.getattr("modes")?;
                    let modes: Option<Vec<String>> = if modes_obj.is_none() {
                        None
                    } else {
                        Some(modes_obj.extract()?)
                    };
                    specs.push(FdirMonitorSpec::ACE(
                        ACEMonitor::with_scope(threshold, Some(name), target_mode, duration, modes)
                            .map_err(PyValueError::new_err)?,
                    ));
                }
                "CovarianceMonitor" => {
                    let threshold: f64 = m.getattr("max_trace")?.extract()?;
                    specs.push(FdirMonitorSpec::Covariance(
                        CovarianceMonitor::new(threshold, Some(name), target_mode)
                            .map_err(PyValueError::new_err)?,
                    ));
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported FDIR monitor type: {other}"
                    )))
                }
            }
        }
        let mut fdir = FDIR::from_specs(specs, Some(safe_mode)).map_err(PyValueError::new_err)?;
        fdir.inhibit_adcs_timeline = fdir_obj.getattr("inhibit_adcs_timeline")?.extract()?;
        Some(fdir)
    };

    let n_val: usize = obj.getattr("N")?.extract()?;
    let tl = extract_obc_timeline(&obj.getattr("timeline")?, eph)?;
    OBCSubsystem::new(sm, fdir, n_val, tl).map_err(PyValueError::new_err)
}

/// The OBC takes part in the loop only when it has a state machine.
///
/// Build the Python list-of-lists form of a 3x3 inertia matrix.
fn inertia_list<'py>(
    py: Python<'py>,
    inertia: &[[f64; 3]; 3],
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let rows: Vec<_> = inertia
        .iter()
        .map(|row| pyo3::types::PyList::new(py, row))
        .collect::<PyResult<_>>()?;
    pyo3::types::PyList::new(py, rows)
}

pub(super) fn active_obc<'py>(
    obc: Option<&'py Bound<'py, PyAny>>,
) -> PyResult<Option<&'py Bound<'py, PyAny>>> {
    if let Some(o) = obc {
        if !o.is_none() && !o.getattr("state_machine")?.is_none() {
            return Ok(Some(o));
        }
    }
    Ok(None)
}

/// `(magnetic_kind, magnetic_include_static)` of a prepared Python runtime,
/// for binding magnetic-field goals to the simulation's field model.
pub(super) fn goal_magnetic_source(runtime_py: &Bound<'_, PyAny>) -> PyResult<(i32, bool)> {
    let kind = if runtime_py.hasattr("magnetic_kind")? {
        runtime_py.getattr("magnetic_kind")?.extract()?
    } else {
        0
    };
    let include_static = runtime_py.hasattr("magnetic_include_static")?
        && runtime_py
            .getattr("magnetic_include_static")?
            .extract::<bool>()?;
    Ok((kind, include_static))
}

struct PythonSession(Py<PyAny>);

impl CommandSession for PythonSession {
    fn pause(&self, t: f64, y: &[f64], mode: usize) -> Result<SessionUpdate, String> {
        Python::attach(|py| {
            self.0
                .call_method1(py, "_pause", (t, y.to_vec(), mode))
                .and_then(|reply| reply.extract(py))
                .map_err(|err| err.to_string())
        })
    }

    fn handled(&self, sequence: i64, t: f64, matched: bool) -> Result<(), String> {
        Python::attach(|py| {
            self.0
                .call_method1(py, "_handled", (sequence, t, matched))
                .map(|_| ())
                .map_err(|err| err.to_string())
        })
    }
}

/// Device order is defined once by the shared Python mask resolver.
#[derive(FromPyObject)]
struct DeviceNames {
    sensor_names: Vec<String>,
    reaction_wheel_names: Vec<String>,
    magnetorquer_names: Vec<String>,
    thruster_names: Vec<String>,
}

pub(super) fn build_control_loop_context(
    _py: Python<'_>,
    sampler: &mut SimulationSampler,
    runtime: &Runtime,
    adcs_opt: Option<&Bound<'_, PyAny>>,
    obc_opt: Option<&Bound<'_, PyAny>>,
    epoch_jd: f64,
    dt_ctrl: f64,
    dt_obc: f64,
    ctrl_log_flags: u32,
    mu: f64,
    runtime_py: &Bound<'_, PyAny>,
    estimator_models: Option<&Bound<'_, PyAny>>,
    ephemerides: &mut ephemeris_native::EphemerisCache,
    member: usize,
) -> PyResult<Option<ControlLoopContext>> {
    if runtime_py.hasattr("wheel_speed_config")? {
        let config = runtime_py.getattr("wheel_speed_config")?;
        if !config.is_none() {
            let rows: Vec<[f64; 10]> = config.call_method0("tolist")?.extract()?;
            if rows.len() != runtime.wheel_inertias.len() {
                return Err(PyValueError::new_err("expected one encoder per wheel"));
            }
            sampler.wheel_speeds = Some(super::wheel_speed::WheelSpeedSampler::new(rows, dt_ctrl));
        }
    }
    let adcs = match adcs_opt.filter(|o| !o.is_none()) {
        Some(a) => a,
        None => {
            if obc_opt.filter(|o| !o.is_none()).is_none() {
                return Ok(None);
            }
            return Err(PyValueError::new_err("obc requires adcs"));
        }
    };

    let mut sensor_types: Vec<String> = Vec::new();
    let sensors_py = adcs.getattr("sensors")?;
    if !sensors_py.is_none() {
        for item in sensors_py.try_iter()? {
            sensor_types.push(item?.get_type().name()?.extract::<String>()?);
        }
    }
    let sensor_type_refs: Vec<&str> = sensor_types.iter().map(String::as_str).collect();

    let mut rw_max_torque: Vec<f64> = Vec::new();
    let mut rw_enabled_init: Vec<bool> = Vec::new();
    let rws_py = adcs.getattr("reaction_wheels")?;
    if !rws_py.is_none() {
        for item in rws_py.try_iter()? {
            let rw = item?;
            let en = if rw.hasattr("enabled")? {
                rw.getattr("enabled")?.extract::<bool>()?
            } else {
                true
            };
            rw_max_torque.push(rw.getattr("max_torque")?.extract::<f64>()?);
            rw_enabled_init.push(en);
        }
    }

    let mut mtq_enabled_init: Vec<bool> = Vec::new();
    let mtqs_py = adcs.getattr("magnetorquers")?;
    if !mtqs_py.is_none() {
        for item in mtqs_py.try_iter()? {
            let mtq = item?;
            let en = if mtq.hasattr("enabled")? {
                mtq.getattr("enabled")?.extract::<bool>()?
            } else {
                true
            };
            mtq_enabled_init.push(en);
        }
    }

    let mut thruster_enabled_init: Vec<bool> = Vec::new();
    if adcs.hasattr("thrusters")? {
        let thrs_py = adcs.getattr("thrusters")?;
        if !thrs_py.is_none() {
            for item in thrs_py.try_iter()? {
                let thr = item?;
                let en = if thr.hasattr("enabled")? {
                    thr.getattr("enabled")?.extract::<bool>()?
                } else {
                    false
                };
                thruster_enabled_init.push(en);
            }
        }
    }

    // Device keys in ADCS modes, OBC bindings and telecommands are resolved by
    // the shared Python layer, the same for every backend. An unknown key
    // raises there, before anything is integrated.
    let masks = _py
        .import("GenADCS.backends.shared.device_masks")?
        .getattr("DeviceMaskResolver")?
        .call1((adcs,))?;
    let DeviceNames {
        sensor_names,
        reaction_wheel_names: rw_names,
        magnetorquer_names: mtq_names,
        thruster_names,
    } = masks.extract()?;
    let sensor_name_refs: Vec<&str> = sensor_names.iter().map(String::as_str).collect();
    let rw_name_refs: Vec<&str> = rw_names.iter().map(String::as_str).collect();
    let mtq_name_refs: Vec<&str> = mtq_names.iter().map(String::as_str).collect();
    let thruster_name_refs: Vec<&str> = thruster_names.iter().map(String::as_str).collect();

    let sm_obj = adcs.getattr("state_machine")?;
    let has_adcs_sm = !sm_obj.is_none();
    let ctrl_obj = adcs.getattr("controller")?;
    let mut has_ctrl = !ctrl_obj.is_none();
    let obc_obj = active_obc(obc_opt)?;
    let has_obc = obc_obj.is_some();
    if let Some(obc) = obc_obj {
        if obc.hasattr("estimator_failure")? {
            let policy: String = obc.getattr("estimator_failure")?.extract()?;
            let ticks = obc.getattr("estimator_hold_ticks")?.extract::<usize>()?;
            sampler.estimator_failure =
                obc_subsystem::obc_subsystem::EstimatorFailure::new(&policy, ticks)
                    .map_err(PyValueError::new_err)?;
        }
    }

    if !has_adcs_sm && !has_ctrl && !has_obc {
        return Ok(None);
    }

    let mut eph = GoalEphemeris {
        runtime: runtime_py,
        cache: ephemerides,
    };
    let mut adcs_gt = AdcsGoalTable::new();
    let mut ctrl_table = ControllerTable::new();
    let adcs_sm_native = if has_adcs_sm {
        Some(extract_adcs_sm(&sm_obj, &masks, &mut eph)?)
    } else {
        None
    };
    let mut adcs_sm_rt = prepare_adcs_sm(
        adcs_sm_native.as_ref(),
        Some(&mut adcs_gt),
        Some(&mut ctrl_table),
        &sensor_name_refs,
        &rw_name_refs,
        &mtq_name_refs,
        &thruster_name_refs,
    )
    .map_err(PyValueError::new_err)?;

    let mut obc_gt = ObcGoalTable::new();
    for goal in adcs_sm_rt.goal_objects.iter().skip(1) {
        obc_gt.register_named(Some(goal.clone()), "Goal");
    }
    let mut adcs_mode_to_id = BTreeMap::new();
    for (idx, name) in adcs_sm_rt.mode_names.iter().enumerate() {
        adcs_mode_to_id.insert(name.clone(), idx);
    }
    let obc_native = match obc_obj {
        Some(o) => Some(extract_obc_subsystem(o, &masks, &mut eph)?),
        None => None,
    };
    // OBC guards, FDIR and desaturation share the assumed wheel capacity.
    // The plant still clips at its own limit.
    let assumed: Option<ModelSatellite> = sampler.controller_model.clone();
    let capacity = match assumed.as_ref() {
        Some(model) => &model.wheel_max_momentum,
        None => &runtime.wheel_max_momentum,
    };
    let mut obc_rt = prepare_obc_with_rw_limits(
        obc_native.as_ref(),
        &adcs_mode_to_id,
        Some(&mut obc_gt),
        &sensor_name_refs,
        &rw_name_refs,
        &mtq_name_refs,
        &thruster_name_refs,
        capacity,
    )
    .map_err(PyValueError::new_err)?;
    obc_rt.reference_radius_m = runtime.radius;
    for obj in obc_gt
        .objects
        .into_iter()
        .skip(adcs_sm_rt.goal_objects.len())
    {
        adcs_sm_rt.goal_objects.push(obj);
    }
    if adcs_sm_rt
        .goal_objects
        .iter()
        .any(|g| g.requires_magnetic_field())
    {
        let goal_magnetic = goal_magnetic_source(runtime_py)?;
        let field =
            shared_field_model(goal_magnetic.0, goal_magnetic.1).map_err(PyValueError::new_err)?;
        for goal in &adcs_sm_rt.goal_objects {
            goal.bind_magnetic_field(&field);
        }
    }

    let default_ctrl_idx = if has_ctrl {
        ctrl_table.register(extract_controller(ctrl_obj)?)
    } else {
        0
    };
    if has_adcs_sm && ctrl_table.objects.len() > 1 {
        has_ctrl = true;
    }

    // The controllers assume their model satellite's inertia and actuators
    // (the plant's without one).
    let (rw_max_torque, plant_wheel_max) = match assumed.as_ref() {
        Some(model) => (model.wheel_max_torque.clone(), rw_max_torque),
        None => (rw_max_torque, Vec::new()),
    };
    let rw_axes: Vec<[f64; 3]> = match assumed.as_ref() {
        Some(model) => model.wheel_axes.clone(),
        None => runtime.wheel_axes.clone(),
    };
    let mtq_axes: Vec<[f64; 3]> = match assumed.as_ref() {
        Some(model) => model.mtq_axes.clone(),
        None => runtime.mtq_axes.clone(),
    };
    let mtq_max_dipole: Vec<f64> = match assumed.as_ref() {
        Some(model) => model.mtq_max_dipole.clone(),
        None => runtime.mtq_max_dipole.clone(),
    };
    let total_inertia = match assumed.as_ref() {
        Some(model) => model.inertia,
        None => runtime.inertia,
    };
    let bus_inertia = if let Some(model) = assumed.as_ref() {
        model.bus_inertia()
    } else if adcs.hasattr("inertia")? {
        mat3_from_py(&adcs.getattr("inertia")?)?
    } else {
        let mut bi = total_inertia;
        for (axis, &iw) in runtime.wheel_axes.iter().zip(runtime.wheel_inertias.iter()) {
            for r in 0..3 {
                for c in 0..3 {
                    bi[r][c] -= iw * axis[r] * axis[c];
                }
            }
        }
        bi
    };

    let ctrl_rt = prepare_controllers(
        &[],
        &sensor_type_refs,
        mtq_axes,
        mtq_max_dipole,
        Some(&mut ctrl_table),
        if rw_axes.is_empty() {
            None
        } else {
            Some(rw_axes)
        },
        if rw_max_torque.is_empty() {
            None
        } else {
            Some(rw_max_torque)
        },
        Some(total_inertia),
        Some(bus_inertia),
    )
    .map_err(PyValueError::new_err)?;
    adcs_subsystem::controllers::runtime::validate_desaturation_targets(&ctrl_rt, capacity)
        .map_err(PyValueError::new_err)?;

    // The runtime state of every mode estimator, one slot per object (slot 0
    // is the subsystem estimator), and the recorded columns sized for all.
    let mut mode_states: Vec<Option<EstimateState>> = Vec::new();
    // Each estimator's own dynamics process model, parallel to `mode_states`.
    let mut mode_processes: Vec<Option<ProcessModel>> = Vec::new();
    // Each estimator's own model satellite, parallel to `mode_states`.
    let mut mode_models: Vec<Option<ModelSatellite>> = Vec::new();
    let mut mode_slot: Vec<usize> = Vec::new();
    let mut mode_saturation = Vec::new();
    if has_adcs_sm {
        let subsystem = adcs.getattr("estimator")?;
        let inertia_rows: Vec<_> = runtime
            .inertia
            .iter()
            .map(|row| pyo3::types::PyList::new(_py, row))
            .collect::<PyResult<_>>()?;
        let inertia_py = pyo3::types::PyList::new(_py, inertia_rows)?;
        let mut objects: Vec<Bound<'_, PyAny>> = Vec::new();
        for item in sm_obj.getattr("modes")?.try_iter()? {
            let est = item?.getattr("estimator")?;
            if est.is_none() || (!subsystem.is_none() && est.is(subsystem.clone())) {
                mode_slot.push(0);
            } else if let Some(k) = objects.iter().position(|o| o.as_ptr() == est.as_ptr()) {
                mode_slot.push(1 + k);
            } else {
                mode_saturation.push(super::sensor_sampling_py::saturation_for(Some(&est))?);
                // The mode estimator's own model satellite: its sensors name
                // the bias blocks and its inertia is the nominal inertia.
                match estimator_model_for(_py, &est, estimator_models)? {
                    Some((model, entry_adcs)) => {
                        sampler
                            .check_model(&model, runtime)
                            .map_err(PyValueError::new_err)?;
                        mode_states.push(estimate_state_from_py(
                            _py,
                            &est,
                            sampler.specs.len(),
                            &entry_adcs.getattr("sensors")?,
                            &inertia_list(_py, &model.inertia)?.into_any(),
                        )?);
                        mode_processes.push(process_model_for(
                            _py,
                            &est,
                            runtime,
                            Some(&entry_adcs),
                            Some(&model),
                        )?);
                        mode_models.push(Some(model));
                    }
                    None => {
                        mode_states.push(estimate_state_from_py(
                            _py,
                            &est,
                            sampler.specs.len(),
                            &sensors_py,
                            &inertia_py,
                        )?);
                        mode_processes.push(process_model_for(
                            _py,
                            &est,
                            runtime,
                            Some(adcs),
                            None,
                        )?);
                        mode_models.push(None);
                    }
                }
                objects.push(est);
                mode_slot.push(objects.len());
            }
        }
    }
    let reserved: Vec<EstimateState> = mode_states.iter().flatten().cloned().collect();
    sampler
        .reserve_estimators(&reserved)
        .map_err(PyValueError::new_err)?;
    let mut ctx = ControlLoopContext::new(
        has_obc,
        obc_rt,
        has_adcs_sm,
        adcs_sm_rt,
        has_ctrl,
        default_ctrl_idx,
        ctrl_rt,
        sampler,
        mu,
        epoch_jd,
        dt_ctrl,
        dt_obc,
        ctrl_log_flags,
        rw_names.len(),
        mtq_names.len(),
        rw_enabled_init,
        mtq_enabled_init,
        thruster_enabled_init,
        mode_states,
        mode_slot,
    )
    .with_mode_processes(mode_processes)
    .with_mode_models(mode_models)
    .with_mode_saturation(mode_saturation)
    .with_plant_limits(plant_wheel_max, &runtime.mtq_max_dipole);
    if (ctx.obc_rt.conditions.has_eclipse || ctx.obc_rt.conditions.has_sun)
        && runtime.ephemeris.is_none()
    {
        ctx.ephemeris = Some(eph.load()?);
    }
    if ctx.has_obc {
        let session = _py
            .import("GenADCS.backends.shared.session")?
            .call_method1("_claim_session", (member,))?;
        if !session.is_none() {
            ctx.attach_session(Box::new(PythonSession(session.unbind())));
        }
    }
    Ok(Some(ctx))
}

pub(super) fn attach_control_logs_to_pydict(
    py: Python<'_>,
    samples_dict: &Bound<'_, PyAny>,
    ctx: &ControlLoopContext,
) -> PyResult<()> {
    let dict = samples_dict.cast::<PyDict>()?;
    let rows = ctx.recorded_rows;
    if ctx.has_obc || ctx.has_adcs_sm {
        let trace = numpy::ndarray::Array2::from_shape_vec((rows, 3), ctx.sm_trace.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item(
            "obc_mode",
            trace
                .slice(numpy::ndarray::s![.., 0..1])
                .to_owned()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "adcs_mode",
            trace
                .slice(numpy::ndarray::s![.., 1..2])
                .to_owned()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "adcs_goal",
            trace
                .slice(numpy::ndarray::s![.., 2..3])
                .to_owned()
                .into_pyarray(py),
        )?;
    }
    if (ctx.ctrl_log_flags & mask::FIXED) != 0 {
        let log = numpy::ndarray::Array2::from_shape_vec((rows, 20), ctx.ctrl_log.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if (ctx.ctrl_log_flags & mask::GOAL_ATTITUDE) != 0 {
            dict.set_item(
                "goal_attitude",
                log.slice(numpy::ndarray::s![.., 0..4])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & mask::GOAL_RATE) != 0 {
            dict.set_item(
                "goal_rate",
                log.slice(numpy::ndarray::s![.., 4..7])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & mask::FEEDFORWARD_TORQUE) != 0 {
            dict.set_item(
                "feedforward_torque",
                log.slice(numpy::ndarray::s![.., 7..10])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & mask::FEEDFORWARD_ATTITUDE) != 0 {
            dict.set_item(
                "feedforward_attitude",
                log.slice(numpy::ndarray::s![.., 10..14])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & mask::FEEDFORWARD_RATE) != 0 {
            dict.set_item(
                "feedforward_rate",
                log.slice(numpy::ndarray::s![.., 14..17])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & mask::REFERENCE_TORQUE) != 0 {
            dict.set_item(
                "reference_torque",
                log.slice(numpy::ndarray::s![.., 17..20])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
    }
    if (ctx.ctrl_log_flags & mask::COMMANDED_WHEEL_TORQUE) != 0 {
        let rw_log =
            numpy::ndarray::Array2::from_shape_vec((rows, ctx.n_wheels), ctx.cmd_rw_log.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item("commanded_wheel_torque", rw_log.into_pyarray(py))?;
    }
    if (ctx.ctrl_log_flags & mask::COMMANDED_MAGNETIC_DIPOLE) != 0 {
        let mtq_log =
            numpy::ndarray::Array2::from_shape_vec((rows, ctx.n_mtqs), ctx.cmd_mtq_log.clone())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item("commanded_magnetic_dipole", mtq_log.into_pyarray(py))?;
    }
    if (ctx.ctrl_log_flags & mask::THRUSTER_ENABLED) != 0 {
        let thruster_log = numpy::ndarray::Array2::from_shape_vec(
            (rows, ctx.n_thrusters),
            ctx.thruster_log.clone(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item("thruster_enabled", thruster_log.into_pyarray(py))?;
    }
    Ok(())
}
