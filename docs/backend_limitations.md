# Backend Capability Limitations

`GenADCS.simulate()` checks the configuration for the selected backend
(`Python`, `C`, or `Rust`). A subclass can pass the Python checks and still
run the built-in implementation. To add a goal or sensor, implement
it in each backend that will run it.

All three backends check the four stages of an `AttitudeController` before
integration. A custom stage raises `NotImplementedError` even when the
controller belongs to a state-machine mode. To run your own control law
on the Python backend, wrap the entire law in `CustomController`.

## Summary of Limitations

| Feature / Component | Python | C (`cpp` / `C++`) | Rust |
|---|---|---|---|
| **Allocators** | `L2Allocator`, `LInfinityAllocator`, `LPAllocator` and `QPAllocator` | Same four built-ins | Same four built-ins |
| **Custom Controllers** | Use [`CustomController(fn)` or `CustomController.from_python(fn)`](source/backends/hardware/controllers/custom.md). A subclass of a built-in controller may run the original control law | Unsupported (`NotImplementedError`) | Unsupported (`NotImplementedError`) |
| **Feedback / Feedforward / Desaturation** | `MRPFeedbackLinearized` or `QuaternionPD` for feedback, `Passthrough` for feedforward, and `NoDesaturation` or `HoganSchaubManagement` for desaturation | Same built-in stages | Same built-in stages |
| **Goals** (custom `Goal` subclasses) | Unsupported. Unrecognised goals raise `TypeError`. A `QuaternionGoal` subclass can be accepted but its `reference()` override is ignored | Unsupported (`NotImplementedError`) | Unsupported (`NotImplementedError`) |
| **Custom Pointing Boresights** (`boresight != [0, 0, 1]` on pointing goals) | Supported | Supported | Supported |
| **Sensor bias models** (`Bias`, `FixedBias`, `LinearDrift`, `RandomWalkBias`, `ScaleFactorError` as a sensor's `bias`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) |
| **Magnetorquer `noise`, `bias`, `misalignment`** | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) |
| **Orbit forces or thrust with the split `Solver`** (zonal gravity terms, drag, SRP or third-body force models; a thruster with non-zero thrust) | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force |
