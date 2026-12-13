/// Native collection of actuator, sensor, and estimator components.
#[derive(Clone, Debug, PartialEq)]
pub struct ADCSSubsystem<W = (), M = (), S = (), E = (), SM = (), C = (), T = (), O = ()> {
    pub reaction_wheels: Vec<W>,
    pub magnetorquers: Vec<M>,
    pub thrusters: Vec<T>,
    pub sensors: Vec<S>,
    #[allow(non_snake_case)]
    pub N: usize,
    pub estimator: Option<E>,
    pub state_machine: Option<SM>,
    pub controller: Option<C>,
    /// Optional orbit estimator on the GNSS readings. With
    /// `use_estimated_orbit` the attitude-estimator references and the goal
    /// use its estimate.
    pub orbit_estimator: Option<O>,
    pub use_estimated_orbit: bool,
}

impl<W, M, S, E, SM, C, T, O> Default for ADCSSubsystem<W, M, S, E, SM, C, T, O> {
    fn default() -> Self {
        Self {
            reaction_wheels: Vec::new(),
            magnetorquers: Vec::new(),
            thrusters: Vec::new(),
            sensors: Vec::new(),
            N: 1,
            estimator: None,
            state_machine: None,
            controller: None,
            orbit_estimator: None,
            use_estimated_orbit: true,
        }
    }
}

impl<W, M, S, E> ADCSSubsystem<W, M, S, E, (), (), (), ()> {
    pub fn with_components(
        reaction_wheels: Vec<W>,
        magnetorquers: Vec<M>,
        sensors: Vec<S>,
        n: usize,
        estimator: Option<E>,
    ) -> Result<Self, &'static str> {
        Self::with_full_components(
            reaction_wheels,
            magnetorquers,
            Vec::new(),
            sensors,
            n,
            estimator,
            None,
            None,
        )
    }
}

impl<W, M, S, E, SM, C, T, O> ADCSSubsystem<W, M, S, E, SM, C, T, O> {
    pub fn new(reaction_wheels: Vec<W>, magnetorquers: Vec<M>) -> Self {
        Self {
            reaction_wheels,
            magnetorquers,
            thrusters: Vec::new(),
            sensors: Vec::new(),
            N: 1,
            estimator: None,
            state_machine: None,
            controller: None,
            orbit_estimator: None,
            use_estimated_orbit: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_full_components(
        reaction_wheels: Vec<W>,
        magnetorquers: Vec<M>,
        thrusters: Vec<T>,
        sensors: Vec<S>,
        n: usize,
        estimator: Option<E>,
        state_machine: Option<SM>,
        controller: Option<C>,
    ) -> Result<Self, &'static str> {
        if n == 0 {
            return Err("N must be a positive integer");
        }
        Ok(Self {
            reaction_wheels,
            magnetorquers,
            thrusters,
            sensors,
            N: n,
            estimator,
            state_machine,
            controller,
            orbit_estimator: None,
            use_estimated_orbit: true,
        })
    }

    /// Attach an orbit estimator and choose whether its estimate replaces the
    /// true orbit in the attitude references and the goal.
    pub fn with_orbit_estimator(
        mut self,
        orbit_estimator: Option<O>,
        use_estimated_orbit: bool,
    ) -> Self {
        self.orbit_estimator = orbit_estimator;
        self.use_estimated_orbit = use_estimated_orbit;
        self
    }
}
