use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::controllers::allocator::{
    Allocator, L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator,
};
use adcs_subsystem::controllers::attitude_controller::AttitudeController;
use adcs_subsystem::controllers::bcross::BCross;
use adcs_subsystem::controllers::bdot::BDot;
use adcs_subsystem::controllers::controller::{Controller, NoController};
use adcs_subsystem::controllers::desaturation::{Desaturation, HoganSchaubManagement, NoDesaturation};
use adcs_subsystem::controllers::feedback::{
    Feedback, GainInput, MRPFeedbackLinearized, Mat3, QuaternionPD,
};
use adcs_subsystem::controllers::feedforward::{Feedforward, Passthrough};
use adcs_subsystem::controllers::lovera::Lovera;
use adcs_subsystem::controllers::magspin::MagSpin;
use adcs_subsystem::controllers::runtime::{prepare_controllers, ControllerTable};
use adcs_subsystem::controllers::wisniewski::Wisniewski;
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
    ADCSBinding, After, And, Completion, EstimatorValid, FDIRTriggered,
    GroundStationElevationAbove, HardwareMaskSpec, HoldFor, InEclipse, InFOV, MissionTimeAfter,
    Mode, ModeBindings, Not, Or, StateMachine, SunAngleAbove, SunAngleBelow, Telecommand,
    ThresholdTrigger, TimelineEntry, Transition, Trigger,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::control_loop::{CommandSession, ControlLoopContext, SessionUpdate};
use super::process_model::ProcessModel;
use super::sensor_sampling::{estimate_state_from_py, estimator_model_for, process_model_for};
use super::simulation_sampling::ModelSatellite;
use super::simulation_sampling::{EstimateState, SimulationSampler};
use super::Runtime;

fn vec3_from_py(obj: &PyAny) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = if obj.hasattr("tolist")? {
        obj.call_method0("tolist")?.extract()?
    } else {
        obj.extract()?
    };
    if v.len() != 3 {
        return Err(PyValueError::new_err("expected 3-element vector"));
    }
    Ok([v[0], v[1], v[2]])
}

fn vec4_from_py(obj: &PyAny) -> PyResult<[f64; 4]> {
    let v: Vec<f64> = if obj.hasattr("tolist")? {
        obj.call_method0("tolist")?.extract()?
    } else {
        obj.extract()?
    };
    if v.len() != 4 {
        return Err(PyValueError::new_err("expected 4-element vector"));
    }
    Ok([v[0], v[1], v[2], v[3]])
}

fn mat3_from_py(obj: &PyAny) -> PyResult<Mat3> {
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

fn extract_boresight(obj: &PyAny) -> PyResult<Option<[f64; 3]>> {
    if obj.hasattr("_boresight")? {
        let attr = obj.getattr("_boresight")?;
        if !attr.is_none() {
            return Ok(Some(vec3_from_py(attr)?));
        }
    }
    Ok(None)
}

fn extract_constrain_roll(obj: &PyAny) -> PyResult<bool> {
    if obj.hasattr("constrain_roll")? {
        let attr = obj.getattr("constrain_roll")?;
        if !attr.is_none() {
            return attr.extract();
        }
    }
    Ok(false)
}

// Goals and OBC conditions access the same file as dynamics and sensors.
// Defer reading it until a Sun goal or a Sun-dependent trigger needs it.
struct GoalEphemeris<'a> {
    runtime: &'a PyAny,
    cache: &'a mut ephemeris_native::EphemerisCache,
}

impl GoalEphemeris<'_> {
    fn load(&mut self) -> PyResult<ephemeris_native::NativeEphemeris> {
        let path: std::path::PathBuf = self.runtime.getattr("ephemeris_path")?.extract()?;
        self.cache.load(&path).map_err(PyValueError::new_err)
    }
}

fn extract_goal(
    obj: &PyAny,
    eph: &mut GoalEphemeris<'_>,
) -> PyResult<(Arc<dyn Goal + Send + Sync>, i32, [f64; GOAL_PARAM_WIDTH], String)> {
    if obj.is_none() {
        return Ok((Arc::new(NoGoal), GOAL_NONE, [0.0; 4], "NoGoal".to_string()));
    }
    let name = obj.get_type().name()?;
    match name {
        "NoGoal" => Ok((Arc::new(NoGoal), GOAL_NONE, [0.0; 4], "NoGoal".to_string())),
        "NadirGoal" => {
            let g = NadirGoal::with_options(extract_boresight(obj)?, extract_constrain_roll(obj)?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_NADIR, [0.0; 4], "NadirGoal".to_string()))
        }
        "ZenithGoal" => {
            let g = ZenithGoal::with_options(extract_boresight(obj)?, extract_constrain_roll(obj)?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_ZENITH, [0.0; 4], "ZenithGoal".to_string()))
        }
        "AlongTrackGoal" => {
            let g = AlongTrackGoal::with_options(
                extract_boresight(obj)?,
                extract_constrain_roll(obj)?,
            )
            .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_ALONG_TRACK,
                [0.0; 4],
                "AlongTrackGoal".to_string(),
            ))
        }
        "CrossTrackGoal" => {
            let g = CrossTrackGoal::with_options(
                extract_boresight(obj)?,
                extract_constrain_roll(obj)?,
            )
            .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_CROSS_TRACK,
                [0.0; 4],
                "CrossTrackGoal".to_string(),
            ))
        }
        "VelocityGoal" => {
            let g = VelocityGoal::with_options(
                extract_boresight(obj)?,
                extract_constrain_roll(obj)?,
            )
            .map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_VELOCITY,
                [0.0; 4],
                "VelocityGoal".to_string(),
            ))
        }
        "SunGoal" => {
            let roll_reference = obj.getattr("roll_reference")?.extract()?;
            let g = SunGoal::from_ephemeris_with_options(
                Arc::new(eph.load()?),
                extract_boresight(obj)?,
                extract_constrain_roll(obj)?,
            )
            .and_then(|goal| goal.with_roll_reference(roll_reference))
            .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_SUN, [0.0; 4], "SunGoal".to_string()))
        }
        // Field goals are bound to the simulation's field model in
        // build_control_loop_context.
        "BFieldGoal" => {
            let g = BFieldGoal::with_options(extract_boresight(obj)?, extract_constrain_roll(obj)?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_BFIELD, [0.0; 4], "BFieldGoal".to_string()))
        }
        "AntiBFieldGoal" => {
            let g = AntiBFieldGoal::with_options(extract_boresight(obj)?, extract_constrain_roll(obj)?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_ANTI_BFIELD, [0.0; 4], "AntiBFieldGoal".to_string()))
        }
        "PerpBFieldGoal" => {
            let g = PerpBFieldGoal::with_options(extract_boresight(obj)?, extract_constrain_roll(obj)?)
                .map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_PERP_BFIELD, [0.0; 4], "PerpBFieldGoal".to_string()))
        }
        "CoordinateGoal" => {
            let lat: f64 = obj.getattr("lat_deg")?.extract()?;
            let lon: f64 = obj.getattr("lon_deg")?.extract()?;
            let alt_km: f64 = obj.getattr("alt_km")?.extract()?;
            let boresight = extract_boresight(obj)?;
            let g = CoordinateGoal::new(lat, lon, Some(alt_km))
                .and_then(|g| g.with_boresight(boresight))
                .map_err(PyValueError::new_err)?
                .with_constrain_roll(obj.getattr("constrain_roll")?.extract()?);
            Ok((
                Arc::new(g),
                GOAL_COORDINATE,
                [lat, lon, alt_km, 0.0],
                "CoordinateGoal".to_string(),
            ))
        }
        "CoordinateFMCGoal" => {
            let lat: f64 = obj.getattr("lat_deg")?.extract()?;
            let lon: f64 = obj.getattr("lon_deg")?.extract()?;
            let alt_km: f64 = obj.getattr("alt_km")?.extract()?;
            let fmc: f64 = obj.getattr("fmc_level")?.extract()?;
            let max_off_nadir: f64 = obj.getattr("max_off_nadir_deg")?.extract()?;
            let g = CoordinateFMCGoal::new(lat, lon, Some(alt_km), Some(fmc), Some(max_off_nadir))
                .map_err(PyValueError::new_err)?
                .with_constrain_roll(obj.getattr("constrain_roll")?.extract()?);
            Ok((
                Arc::new(g),
                GOAL_COORDINATE_FMC,
                [lat, lon, alt_km, fmc],
                "CoordinateFMCGoal".to_string(),
            ))
        }
        "QuaternionGoal" => {
            let q = vec4_from_py(obj.getattr("quaternion")?)?;
            let rate = if obj.hasattr("rate")? && !obj.getattr("rate")?.is_none() {
                Some(vec3_from_py(obj.getattr("rate")?)?)
            } else {
                None
            };
            let g = QuaternionGoal::new(q, rate).map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_QUATERNION,
                q,
                "QuaternionGoal".to_string(),
            ))
        }
        "AngularRateGoal" => {
            let w = vec3_from_py(obj.getattr("rate")?)?;
            let g = AngularRateGoal::new(w).map_err(PyValueError::new_err)?;
            Ok((
                Arc::new(g),
                GOAL_ANGULAR_RATE,
                [w[0], w[1], w[2], 0.0],
                "AngularRateGoal".to_string(),
            ))
        }
        "VectorGoal" => {
            let iv = vec3_from_py(obj.getattr("inertial_vector")?)?;
            let ba = vec3_from_py(obj.getattr("body_axis")?)?;
            let ir_attr = obj.getattr("inertial_roll")?;
            let ir = if ir_attr.is_none() {
                None
            } else {
                Some(vec3_from_py(ir_attr)?)
            };
            let br_attr = obj.getattr("body_roll")?;
            let br = if br_attr.is_none() {
                None
            } else {
                Some(vec3_from_py(br_attr)?)
            };
            let cr = extract_constrain_roll(obj)?;
            let g = VectorGoal::new(iv, Some(ba), ir, br, cr).map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_VECTOR, [0.0; GOAL_PARAM_WIDTH], "VectorGoal".to_string()))
        }
        "TwoVectorGoal" => {
            let iv1 = vec3_from_py(obj.getattr("inertial_first")?)?;
            let iv2 = vec3_from_py(obj.getattr("inertial_second")?)?;
            let bv1 = vec3_from_py(obj.getattr("body_first")?)?;
            let bv2 = vec3_from_py(obj.getattr("body_second")?)?;
            let g = TwoVectorGoal::new([iv1, iv2], [bv1, bv2]).map_err(PyValueError::new_err)?;
            Ok((Arc::new(g), GOAL_TWO_VECTOR, [0.0; GOAL_PARAM_WIDTH], "TwoVectorGoal".to_string()))
        }
        other => Err(PyValueError::new_err(format!("unsupported goal type: {other}"))),
    }
}

fn gain_input_from_py(obj: &PyAny) -> PyResult<GainInput> {
    if let Ok(s) = obj.extract::<f64>() {
        return Ok(GainInput::Scalar(s));
    }
    let list_obj = if obj.hasattr("tolist")? {
        obj.call_method0("tolist")?
    } else {
        obj
    };
    if let Ok(v) = list_obj.extract::<Vec<f64>>() {
        if v.len() == 3 {
            return Ok(GainInput::Vector([v[0], v[1], v[2]]));
        }
    }
    if let Ok(m) = list_obj.extract::<Vec<Vec<f64>>>() {
        if m.len() == 3 && m.iter().all(|r| r.len() == 3) {
            return Ok(GainInput::Matrix([
                [m[0][0], m[0][1], m[0][2]],
                [m[1][0], m[1][1], m[1][2]],
                [m[2][0], m[2][1], m[2][2]],
            ]));
        }
    }
    Err(PyValueError::new_err("invalid gain input"))
}

fn extract_controller(obj: &PyAny) -> PyResult<Option<Arc<dyn Controller>>> {
    if obj.is_none() {
        return Ok(None);
    }
    let name = obj.get_type().name()?;
    match name {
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
            let kp = gain_input_from_py(obj.getattr("kp")?)?;
            let kd = gain_input_from_py(obj.getattr("kd")?)?;
            let epsilon: f64 = obj.getattr("epsilon")?.extract()?;
            Ok(Some(Arc::new(
                Lovera::new(kp, kd, epsilon).map_err(PyValueError::new_err)?,
            )))
        }
        "Wisniewski" => {
            let kp = gain_input_from_py(obj.getattr("kp")?)?;
            let kd = gain_input_from_py(obj.getattr("kd")?)?;
            Ok(Some(Arc::new(
                Wisniewski::new(kp, kd).map_err(PyValueError::new_err)?,
            )))
        }
        "MagSpin" => {
            let axis = vec3_from_py(obj.getattr("axis")?)?;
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
            let fb_obj = obj.getattr("feedback")?;
            let fb_name = fb_obj.get_type().name()?;
            let feedback: Arc<dyn Feedback> = match fb_name {
                "MRPFeedbackLinearized" => {
                    let kp = gain_input_from_py(fb_obj.getattr("kp")?)?;
                    let kd = gain_input_from_py(fb_obj.getattr("kd")?)?;
                    Arc::new(MRPFeedbackLinearized::new(kp, kd).map_err(PyValueError::new_err)?)
                }
                "QuaternionPD" => {
                    let kp = gain_input_from_py(fb_obj.getattr("kp")?)?;
                    let kd = gain_input_from_py(fb_obj.getattr("kd")?)?;
                    Arc::new(QuaternionPD::new(kp, kd).map_err(PyValueError::new_err)?)
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported feedback type: {fb_name}"
                    )))
                }
            };
            let ff_obj = obj.getattr("feedforward")?;
            let feedforward: Option<Arc<dyn Feedforward>> = if ff_obj.is_none() {
                None
            } else {
                Some(Arc::new(Passthrough))
            };
            let alloc_obj = obj.getattr("allocator")?;
            let allocator: Option<Arc<dyn Allocator>> = if alloc_obj.is_none() {
                None
            } else {
                match alloc_obj.get_type().name()? {
                    "L2Allocator" => Some(Arc::new(L2Allocator)),
                    "LInfinityAllocator" => Some(Arc::new(LInfinityAllocator)),
                    "LPAllocator" => Some(Arc::new(LPAllocator)),
                    "QPAllocator" => Some(Arc::new(QPAllocator)),
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unsupported allocator type: {other}"
                        )))
                    }
                }
            };
            let desat_obj = obj.getattr("desaturation")?;
            let desaturation: Option<Arc<dyn Desaturation>> = if desat_obj.is_none() {
                None
            } else {
                match desat_obj.get_type().name()? {
                    "NoDesaturation" => Some(Arc::new(NoDesaturation)),
                    "HoganSchaubManagement" => {
                        let gain: f64 = desat_obj.getattr("gain")?.extract()?;
                        let mtq_gain: f64 = desat_obj.getattr("mtq_gain")?.extract()?;
                        let target = desat_obj
                            .py()
                            .import("numpy")?
                            .call_method1("asarray", (desat_obj.getattr("target_momentum")?, "float64"))?;
                        let hs = match target.getattr("ndim")?.extract::<usize>()? {
                            0 => HoganSchaubManagement::new(
                                gain,
                                target.call_method0("item")?.extract()?,
                                mtq_gain,
                            ),
                            1 => HoganSchaubManagement::new_per_wheel(
                                gain,
                                target.call_method0("tolist")?.extract()?,
                                mtq_gain,
                            ),
                            _ => {
                                return Err(PyValueError::new_err(
                                    "target_momentum must be a scalar or a 1-D per-wheel sequence",
                                ))
                            }
                        };
                        Some(Arc::new(hs.map_err(PyValueError::new_err)?))
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unsupported desaturation type: {other}"
                        )))
                    }
                }
            };
            Ok(Some(Arc::new(AttitudeController::new(
                feedback,
                feedforward,
                allocator,
                desaturation,
            ))))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported controller type: {other}"
        ))),
    }
}

fn parse_device_mask(obj: &PyAny) -> PyResult<DeviceMaskSpec> {
    let mut map = BTreeMap::new();
    if obj.is_none() {
        return Ok(map);
    }
    let dict = obj.downcast::<PyDict>()?;
    for (k, v) in dict.iter() {
        map.insert(k.extract::<String>()?, v.extract::<bool>()?);
    }
    Ok(map)
}

fn parse_opt_mask(obj: &PyAny) -> PyResult<Option<HardwareMaskSpec>> {
    if obj.is_none() {
        return Ok(None);
    }
    Ok(Some(parse_device_mask(obj)?))
}

fn extract_f64_vec(py: Python<'_>, obj: &PyAny, attr: &str) -> PyResult<Vec<f64>> {
    let val = obj.getattr(attr)?;
    let arr = py
        .import("numpy")?
        .call_method1("asarray", (val, "float64"))?
        .call_method0("ravel")?;
    arr.call_method0("tolist")?.extract()
}

fn extract_mode_estimator(py: Python<'_>, obj: &PyAny) -> PyResult<Option<ModeEstimator>> {
    if obj.is_none() {
        return Ok(None);
    }
    let name = obj.get_type().name()?;
    let est = match name {
        "AttitudeQUEST" => {
            let weights = if obj.getattr("weights")?.is_none() {
                None
            } else {
                Some(extract_f64_vec(py, obj, "weights")?)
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
            let qv = extract_f64_vec(py, obj, "quaternion")?;
            let wv = extract_f64_vec(py, obj, "rate")?;
            let pv = extract_f64_vec(py, obj, "covariance")?;
            let av = extract_f64_vec(py, obj, "acceleration_psd")?;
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
            match name {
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
            let qv = extract_f64_vec(py, obj, "quaternion")?;
            let wv = extract_f64_vec(py, obj, "rate")?;
            let pv = extract_f64_vec(py, obj, "covariance")?;
            let av = extract_f64_vec(py, obj, "acceleration_psd")?;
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
fn extract_adcs_sm(obj: &PyAny, masks: &PyAny, eph: &mut GoalEphemeris<'_>) -> PyResult<ADCSStateMachine> {
    let initial: String = obj.getattr("initial")?.extract()?;
    let mut modes = Vec::new();
    for item in obj.getattr("modes")?.iter()? {
        let m = item?;
        let name: String = m.getattr("name")?.extract()?;
        let (goal_arc, goal_kind, goal_params, goal_label) = extract_goal(m.getattr("goal")?, eph)?;
        let ctrl_arc = extract_controller(m.getattr("controller")?)?;
        let sensors =
            parse_device_mask(masks.call_method1("sensors", (m.getattr("sensors")?,))?)?;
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
        for item in tl_obj.iter()? {
            let tup = item?.downcast::<PyTuple>()?;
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

fn extract_obc_mode(obj: &PyAny, masks: &PyAny, eph: &mut GoalEphemeris<'_>) -> PyResult<Mode> {
    let name: String = obj.getattr("name")?.extract()?;
    let initial_submode: Option<String> = obj.getattr("initial_submode")?.extract()?;
    let duration: Option<f64> = obj.getattr("duration")?.extract()?;
    let auto_target: Option<String> = obj.getattr("auto_target")?.extract()?;
    let mut submodes = Vec::new();
    for item in obj.getattr("submodes")?.iter()? {
        submodes.push(extract_obc_mode(item?, masks, eph)?);
    }
    let mut bindings = ModeBindings::default();
    let b_obj = obj.getattr("bindings")?;
    if !b_obj.is_none() {
        let d = b_obj.downcast::<PyDict>()?;
        if let Some(adcs_val) = d.get_item("adcs")? {
            if let Ok(s) = adcs_val.extract::<String>() {
                bindings.adcs = Some(ADCSBinding::ModeName(s));
            } else if let Ok(tup) = adcs_val.downcast::<PyTuple>() {
                let m_name: String = tup.get_item(0)?.extract()?;
                let (g, _, _, _) = extract_goal(tup.get_item(1)?, eph)?;
                bindings.adcs = Some(ADCSBinding::ModeAndGoal(m_name, g));
            } else if !adcs_val.is_none() {
                let (g, _, _, _) = extract_goal(adcs_val, eph)?;
                bindings.adcs = Some(ADCSBinding::GoalOnly(g));
            }
        }
        if let Some(s_val) = d.get_item("sensors")? {
            bindings.sensors = parse_opt_mask(masks.call_method1("sensors", (s_val,))?)?;
        }
        if let Some(a_val) = d.get_item("actuators")? {
            bindings.actuators =
                parse_opt_mask(masks.call_method1("actuators", (a_val,))?)?;
        }
    }
    Mode::new(name, submodes, initial_submode, duration, auto_target, bindings)
        .map_err(PyValueError::new_err)
}

fn extract_obc_timeline(obj: &PyAny, eph: &mut GoalEphemeris<'_>) -> PyResult<Vec<TimelineEntry>> {
    let mut out = Vec::new();
    if obj.is_none() {
        return Ok(out);
    }
    for item in obj.iter()? {
        let tup = item?.downcast::<PyTuple>()?;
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

fn extract_obc_trigger(trig_obj: &PyAny, masks: &PyAny, eph: &mut GoalEphemeris<'_>) -> PyResult<Trigger> {
    match trig_obj.get_type().name()? {
        "Telecommand" => {
            let command: String = trig_obj.getattr("command")?.extract()?;
            let g_obj = trig_obj.getattr("goal")?;
            let goal = if g_obj.is_none() {
                None
            } else {
                Some(extract_goal(g_obj, eph)?.0)
            };
            let sensors = parse_opt_mask(
                masks.call_method1("sensors", (trig_obj.getattr("sensors")?,))?,
            )?;
            let actuators = parse_opt_mask(
                masks.call_method1("actuators", (trig_obj.getattr("actuators")?,))?,
            )?;
            Ok(Trigger::Telecommand(
                Telecommand::new(command, goal, sensors, actuators)
                    .map_err(PyValueError::new_err)?,
            ))
        }
        "InFOV" => {
            let lat: f64 = trig_obj.getattr("lat")?.extract()?;
            let lon: f64 = trig_obj.getattr("lon")?.extract()?;
            let alt_km: f64 = trig_obj.getattr("alt_km")?.extract()?;
            let max_off: f64 = trig_obj.getattr("max_off_nadir_deg")?.extract()?;
            let negate: bool = trig_obj.getattr("negate")?.extract()?;
            let g_obj = trig_obj.getattr("goal")?;
            let goal = if g_obj.is_none() {
                None
            } else {
                Some(extract_goal(g_obj, eph)?.0)
            };
            Ok(Trigger::InFOV(
                InFOV::new(lat, lon, alt_km, max_off, negate, goal)
                    .map_err(PyValueError::new_err)?,
            ))
        }
        "Completion" => Ok(Trigger::Completion(Completion)),
        "After" => {
            let dur: f64 = trig_obj.getattr("duration")?.extract()?;
            Ok(Trigger::After(After::new(dur).map_err(PyValueError::new_err)?))
        }
        "FDIRTriggered" => {
            let monitor: Option<String> = trig_obj.getattr("monitor")?.extract()?;
            Ok(Trigger::FDIRTriggered(FDIRTriggered { monitor }))
        }
        "And" => {
            let mut trigs = Vec::new();
            for sub in trig_obj.getattr("triggers")?.iter()? {
                trigs.push(extract_obc_trigger(sub?, masks, eph)?);
            }
            Ok(Trigger::And(And::new(trigs).map_err(PyValueError::new_err)?))
        }
        "Or" => {
            let mut trigs = Vec::new();
            for sub in trig_obj.getattr("triggers")?.iter()? {
                trigs.push(extract_obc_trigger(sub?, masks, eph)?);
            }
            Ok(Trigger::Or(Or::new(trigs).map_err(PyValueError::new_err)?))
        }
        "Not" => {
            let sub = extract_obc_trigger(trig_obj.getattr("trigger")?, masks, eph)?;
            Ok(Trigger::Not(Not::new(sub).map_err(PyValueError::new_err)?))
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
            let sub = extract_obc_trigger(trig_obj.getattr("trigger")?, masks, eph)?;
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
            let lat: f64 = trig_obj.getattr("lat")?.extract()?;
            let lon: f64 = trig_obj.getattr("lon")?.extract()?;
            let alt_km: f64 = trig_obj.getattr("alt_km")?.extract()?;
            let min_el_deg: f64 = trig_obj.getattr("min_el_deg")?.extract()?;
            let negate: bool = trig_obj.getattr("negate")?.extract()?;
            Ok(Trigger::GroundStationElevationAbove(
                GroundStationElevationAbove::new(lat, lon, alt_km, min_el_deg, negate)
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
        other => Err(PyValueError::new_err(format!(
            "unsupported trigger type: {other}"
        ))),
    }
}

fn extract_obc_subsystem(obj: &PyAny, masks: &PyAny, eph: &mut GoalEphemeris<'_>) -> PyResult<OBCSubsystem> {
    let sm_obj = obj.getattr("state_machine")?;
    let sm = if sm_obj.is_none() {
        None
    } else {
        let initial: String = sm_obj.getattr("initial")?.extract()?;
        let mut modes = Vec::new();
        for item in sm_obj.getattr("modes")?.iter()? {
            modes.push(extract_obc_mode(item?, masks, eph)?);
        }
        let mut transitions = Vec::new();
        for item in sm_obj.getattr("transitions")?.iter()? {
            let tr = item?;
            let source: String = tr.getattr("source")?.extract()?;
            let target: String = tr.getattr("target")?.extract()?;
            let priority: i32 = tr.getattr("priority")?.extract()?;
            let trig_obj = tr.getattr("trigger")?;
            let trig = extract_obc_trigger(trig_obj, masks, eph)?;
            transitions.push(Transition::new(source, target, trig, priority).map_err(PyValueError::new_err)?);
        }
        let tl = extract_obc_timeline(sm_obj.getattr("timeline")?, eph)?;
        Some(StateMachine::new(initial, modes, transitions, tl).map_err(PyValueError::new_err)?)
    };

    let fdir_obj = obj.getattr("fdir")?;
    let fdir = if fdir_obj.is_none() {
        None
    } else {
        let safe_mode: String = fdir_obj.getattr("safe_mode")?.extract()?;
        let mut specs: Vec<FdirMonitorSpec> = Vec::new();
        for item in fdir_obj.getattr("monitors")?.iter()? {
            let m = item?;
            let name: String = m.getattr("name")?.extract()?;
            let target_mode: Option<String> = m.getattr("target_mode")?.extract()?;
            match m.get_type().name()? {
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
        Some(FDIR::from_specs(specs, Some(safe_mode)).map_err(PyValueError::new_err)?)
    };

    let n_val: usize = obj.getattr("N")?.extract()?;
    let tl = extract_obc_timeline(obj.getattr("timeline")?, eph)?;
    OBCSubsystem::new(sm, fdir, n_val, tl).map_err(PyValueError::new_err)
}

/// The OBC takes part in the loop only when it has a state machine.
pub(super) fn active_obc(obc: Option<&PyAny>) -> PyResult<Option<&PyAny>> {
    match obc.filter(|o| !o.is_none()) {
        Some(o) if !o.getattr("state_machine")?.is_none() => Ok(Some(o)),
        _ => Ok(None),
    }
}

/// `(magnetic_kind, magnetic_include_static)` of a prepared Python runtime,
/// for binding magnetic-field goals to the simulation's field model.
pub(super) fn goal_magnetic_source(runtime_py: &PyAny) -> PyResult<(i32, bool)> {
    let kind = if runtime_py.hasattr("magnetic_kind")? {
        runtime_py.getattr("magnetic_kind")?.extract()?
    } else {
        0
    };
    let include_static = runtime_py.hasattr("magnetic_include_static")?
        && runtime_py.getattr("magnetic_include_static")?.extract::<bool>()?;
    Ok((kind, include_static))
}

struct PythonSession(PyObject);

impl CommandSession for PythonSession {
    fn pause(&self, t: f64, y: &[f64], mode: usize) -> Result<SessionUpdate, String> {
        Python::with_gil(|py| {
            self.0
                .call_method1(py, "_pause", (t, y.to_vec(), mode))
                .and_then(|reply| reply.extract(py))
                .map_err(|err| err.to_string())
        })
    }

    fn handled(&self, sequence: i64, t: f64, matched: bool) -> Result<(), String> {
        Python::with_gil(|py| {
            self.0
                .call_method1(py, "_handled", (sequence, t, matched))
                .map(|_| ())
                .map_err(|err| err.to_string())
        })
    }
}

pub(super) fn build_control_loop_context(
    _py: Python<'_>,
    sampler: &mut SimulationSampler,
    runtime: &Runtime,
    adcs_opt: Option<&PyAny>,
    obc_opt: Option<&PyAny>,
    epoch_jd: f64,
    dt_ctrl: f64,
    dt_obc: f64,
    ctrl_log_flags: u32,
    mu: f64,
    runtime_py: &PyAny,
    estimator_models: Option<&PyAny>,
    ephemerides: &mut ephemeris_native::EphemerisCache,
    member: usize,
) -> PyResult<Option<ControlLoopContext>> {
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
        for item in sensors_py.iter()? {
            sensor_types.push(item?.get_type().name()?.to_string());
        }
    }
    let sensor_type_refs: Vec<&str> = sensor_types.iter().map(String::as_str).collect();

    let mut rw_max_momentum: Vec<f64> = Vec::new();
    let mut rw_max_torque: Vec<f64> = Vec::new();
    let mut rw_enabled_init: Vec<bool> = Vec::new();
    let rws_py = adcs.getattr("reaction_wheels")?;
    if !rws_py.is_none() {
        for item in rws_py.iter()? {
            let rw = item?;
            let en = if rw.hasattr("enabled")? {
                rw.getattr("enabled")?.extract::<bool>()?
            } else {
                true
            };
            let h_max = if rw.hasattr("max_momentum")? {
                rw.getattr("max_momentum")?.extract::<f64>()?
            } else {
                0.0
            };
            rw_max_momentum.push(h_max);
            rw_max_torque.push(rw.getattr("max_torque")?.extract::<f64>()?);
            rw_enabled_init.push(en);
        }
    }

    let mut mtq_enabled_init: Vec<bool> = Vec::new();
    let mtqs_py = adcs.getattr("magnetorquers")?;
    if !mtqs_py.is_none() {
        for item in mtqs_py.iter()? {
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
            for item in thrs_py.iter()? {
                let thr = item?;
                let en = if thr.hasattr("enabled")? {
                    thr.getattr("enabled")?.extract::<bool>()?
                } else {
                    true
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
    let sensor_names: Vec<String> = masks.getattr("sensor_names")?.extract()?;
    let rw_names: Vec<String> = masks.getattr("reaction_wheel_names")?.extract()?;
    let mtq_names: Vec<String> = masks.getattr("magnetorquer_names")?.extract()?;
    let thruster_names: Vec<String> = masks.getattr("thruster_names")?.extract()?;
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

    if !has_adcs_sm && !has_ctrl && !has_obc {
        return Ok(None);
    }

    let mut eph = GoalEphemeris { runtime: runtime_py, cache: ephemerides };
    let mut adcs_gt = AdcsGoalTable::new();
    let mut ctrl_table = ControllerTable::new();
    let adcs_sm_native = if has_adcs_sm {
        Some(extract_adcs_sm(sm_obj, masks, &mut eph)?)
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
    for i in 1..adcs_sm_rt.goal_objects.len() {
        obc_gt.register_named(Some(adcs_sm_rt.goal_objects[i].clone()), "Goal");
    }
    let mut adcs_mode_to_id = BTreeMap::new();
    for (idx, name) in adcs_sm_rt.mode_names.iter().enumerate() {
        adcs_mode_to_id.insert(name.clone(), idx);
    }
    let obc_native = match obc_obj {
        Some(o) => Some(extract_obc_subsystem(o, masks, &mut eph)?),
        None => None,
    };
    let obc_rt = prepare_obc_with_rw_limits(
        obc_native.as_ref(),
        &adcs_mode_to_id,
        Some(&mut obc_gt),
        &sensor_name_refs,
        &rw_name_refs,
        &mtq_name_refs,
        &thruster_name_refs,
        &rw_max_momentum,
    )
    .map_err(PyValueError::new_err)?;
    for obj in obc_gt.objects.into_iter().skip(adcs_sm_rt.goal_objects.len()) {
        adcs_sm_rt.goal_objects.push(obj);
    }
    if adcs_sm_rt.goal_objects.iter().any(|g| g.requires_magnetic_field()) {
        let goal_magnetic = goal_magnetic_source(runtime_py)?;
        let field = shared_field_model(goal_magnetic.0, goal_magnetic.1)
            .map_err(PyValueError::new_err)?;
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
    let assumed: Option<ModelSatellite> = sampler.controller_model.clone();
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
        mat3_from_py(adcs.getattr("inertia")?)?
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
        if rw_axes.is_empty() { None } else { Some(rw_axes) },
        if rw_max_torque.is_empty() { None } else { Some(rw_max_torque) },
        Some(total_inertia),
        Some(bus_inertia),
    )
    .map_err(PyValueError::new_err)?;
    adcs_subsystem::controllers::runtime::validate_desaturation_targets(
        &ctrl_rt,
        &runtime.wheel_max_momentum,
    )
    .map_err(PyValueError::new_err)?;

    // The runtime state of every mode estimator, one slot per object (slot 0
    // is the subsystem estimator), and the recorded columns sized for all.
    let mut mode_states: Vec<Option<EstimateState>> = Vec::new();
    // Each estimator's own dynamics process model, parallel to `mode_states`.
    let mut mode_processes: Vec<Option<ProcessModel>> = Vec::new();
    // Each estimator's own model satellite, parallel to `mode_states`.
    let mut mode_models: Vec<Option<ModelSatellite>> = Vec::new();
    let mut mode_slot: Vec<usize> = Vec::new();
    if has_adcs_sm {
        let subsystem = adcs.getattr("estimator")?;
        let inertia_py = pyo3::types::PyList::new(
            _py,
            runtime.inertia.iter().map(|row| pyo3::types::PyList::new(_py, row)),
        );
        let mut objects: Vec<&PyAny> = Vec::new();
        for item in sm_obj.getattr("modes")?.iter()? {
            let est = item?.getattr("estimator")?;
            if est.is_none() || (!subsystem.is_none() && est.is(subsystem)) {
                mode_slot.push(0);
            } else if let Some(k) = objects.iter().position(|o| o.is(est)) {
                mode_slot.push(1 + k);
            } else {
                objects.push(est);
                // The mode estimator's own model satellite: its sensors name
                // the bias blocks and its inertia is the nominal inertia.
                match estimator_model_for(_py, est, estimator_models)? {
                    Some((model, entry_adcs)) => {
                        sampler
                            .check_model(&model, runtime)
                            .map_err(PyValueError::new_err)?;
                        mode_states.push(estimate_state_from_py(
                            _py,
                            est,
                            sampler.specs.len(),
                            entry_adcs.getattr("sensors")?,
                            pyo3::types::PyList::new(
                                _py,
                                model.inertia.iter().map(|row| pyo3::types::PyList::new(_py, row)),
                            ),
                        )?);
                        mode_processes.push(process_model_for(
                            _py,
                            est,
                            runtime,
                            Some(entry_adcs),
                            Some(&model),
                        )?);
                        mode_models.push(Some(model));
                    }
                    None => {
                        mode_states.push(estimate_state_from_py(
                            _py,
                            est,
                            sampler.specs.len(),
                            sensors_py,
                            inertia_py,
                        )?);
                        mode_processes.push(process_model_for(
                            _py,
                            est,
                            runtime,
                            Some(adcs),
                            None,
                        )?);
                        mode_models.push(None);
                    }
                }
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
    .with_plant_limits(plant_wheel_max, &runtime.mtq_max_dipole);
    if (ctx.obc_rt.has_eclipse_cond || ctx.obc_rt.has_sun_cond) && runtime.ephemeris.is_none() {
        ctx.ephemeris = Some(eph.load()?);
    }
    if ctx.has_obc {
        let session = _py
            .import("GenADCS.backends.shared.session")?
            .call_method1("_claim_session", (member,))?;
        if !session.is_none() {
            ctx.attach_session(Box::new(PythonSession(session.into_py(_py))));
        }
    }
    Ok(Some(ctx))
}

pub(super) fn attach_control_logs_to_pydict(
    py: Python<'_>,
    samples_dict: &PyAny,
    ctx: &ControlLoopContext,
) -> PyResult<()> {
    let dict = samples_dict.downcast::<PyDict>()?;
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
    if (ctx.ctrl_log_flags & 63) != 0 {
        let log = numpy::ndarray::Array2::from_shape_vec((rows, 20), ctx.ctrl_log.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if (ctx.ctrl_log_flags & 1) != 0 {
            dict.set_item(
                "goal_attitude",
                log.slice(numpy::ndarray::s![.., 0..4])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & 2) != 0 {
            dict.set_item(
                "goal_rate",
                log.slice(numpy::ndarray::s![.., 4..7])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & 4) != 0 {
            dict.set_item(
                "feedforward_torque",
                log.slice(numpy::ndarray::s![.., 7..10])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & 8) != 0 {
            dict.set_item(
                "feedforward_attitude",
                log.slice(numpy::ndarray::s![.., 10..14])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & 16) != 0 {
            dict.set_item(
                "feedforward_rate",
                log.slice(numpy::ndarray::s![.., 14..17])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
        if (ctx.ctrl_log_flags & 32) != 0 {
            dict.set_item(
                "reference_torque",
                log.slice(numpy::ndarray::s![.., 17..20])
                    .to_owned()
                    .into_pyarray(py),
            )?;
        }
    }
    if (ctx.ctrl_log_flags & 64) != 0 {
        let rw_log = numpy::ndarray::Array2::from_shape_vec(
            (rows, ctx.n_wheels),
            ctx.cmd_rw_log.clone(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item("commanded_wheel_torque", rw_log.into_pyarray(py))?;
    }
    if (ctx.ctrl_log_flags & 128) != 0 {
        let mtq_log = numpy::ndarray::Array2::from_shape_vec(
            (rows, ctx.n_mtqs),
            ctx.cmd_mtq_log.clone(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item("commanded_magnetic_dipole", mtq_log.into_pyarray(py))?;
    }
    if (ctx.ctrl_log_flags & 512) != 0 {
        let thruster_log = numpy::ndarray::Array2::from_shape_vec(
            (rows, ctx.n_thrusters),
            ctx.thruster_log.clone(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dict.set_item("thruster_enabled", thruster_log.into_pyarray(py))?;
    }
    Ok(())
}
