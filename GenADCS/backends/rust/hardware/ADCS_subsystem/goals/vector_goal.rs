use super::goal::{
    shortest_arc_goal_quaternion, triad_quaternion, validate_reference_state, validate_vector,
    vec_dot, Goal, GoalReference,
};

/// Align `body_axis` to `inertial_vector`, optionally constraining roll.
#[derive(Debug, Clone, Copy)]
pub struct VectorGoal {
    pub inertial_vector: [f64; 3],
    pub body_axis: [f64; 3],
    pub inertial_roll: Option<[f64; 3]>,
    pub body_roll: Option<[f64; 3]>,
    pub constrain_roll: bool,
}

impl VectorGoal {
    pub fn new(
        inertial_vector: [f64; 3],
        body_axis: Option<[f64; 3]>,
        inertial_roll: Option<[f64; 3]>,
        body_roll: Option<[f64; 3]>,
        constrain_roll: bool,
    ) -> Result<Self, String> {
        let inertial_vector = validate_vector(inertial_vector, "inertial_vector")?;
        let body_axis = validate_vector(body_axis.unwrap_or([0.0, 0.0, 1.0]), "body_axis")?;

        let validated_ir = match inertial_roll {
            Some(ir) => {
                let v = validate_vector(ir, "inertial_roll")?;
                if vec_dot(inertial_vector, v).abs() > 1.0 - 1e-10 {
                    return Err("inertial_roll must not be parallel to inertial_vector".into());
                }
                Some(v)
            }
            None if constrain_roll => {
                let v = validate_vector([1.0, 0.0, 0.0], "inertial_roll")?;
                if vec_dot(inertial_vector, v).abs() > 1.0 - 1e-10 {
                    return Err("inertial_roll must not be parallel to inertial_vector".into());
                }
                Some(v)
            }
            None => None,
        };

        let validated_br = match body_roll {
            Some(br) => {
                let v = validate_vector(br, "body_roll")?;
                if vec_dot(body_axis, v).abs() > 1.0 - 1e-10 {
                    return Err("body_roll must not be parallel to body_axis".into());
                }
                Some(v)
            }
            None if constrain_roll => {
                let v = validate_vector([1.0, 0.0, 0.0], "body_roll")?;
                if vec_dot(body_axis, v).abs() > 1.0 - 1e-10 {
                    return Err("body_roll must not be parallel to body_axis".into());
                }
                Some(v)
            }
            None => None,
        };

        Ok(Self {
            inertial_vector,
            body_axis,
            inertial_roll: validated_ir,
            body_roll: validated_br,
            constrain_roll,
        })
    }
}

impl Goal for VectorGoal {
    fn requires_orbit(&self) -> bool {
        false
    }

    fn pointing_axis(&self) -> [f64; 3] {
        self.body_axis
    }

    fn reference(&self, state: &[f64], _epoch_jd: f64, _mu: f64) -> Result<GoalReference, String> {
        validate_reference_state(state)?;
        let q = if self.constrain_roll {
            triad_quaternion(
                self.inertial_vector,
                self.inertial_roll.unwrap_or([1.0, 0.0, 0.0]),
                self.body_axis,
                self.body_roll.unwrap_or([1.0, 0.0, 0.0]),
            )?
        } else {
            shortest_arc_goal_quaternion(
                [state[0], state[1], state[2], state[3]],
                self.inertial_vector,
                self.body_axis,
            )
        };
        Ok((Some(q), Some([0.0; 3])))
    }
}
