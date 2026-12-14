# Backend Capability Limitations

`GenADCS.simulate()` checks the configuration for the selected backend
(`Python`, `C`, or `Rust`). A subclass can pass the Python checks and still
run the built-in implementation. To add a goal or sensor, implement
it in each backend that will run it.

## Summary of Limitations

| Feature / Component | Python | C (`cpp` / `C++`) | Rust |
|---|---|---|---|
| **Allocators** (custom `Allocator` subclasses) | Unsupported. The control law dispatches on the built-in allocator kinds; a subclass with its own `kind` is not called, and an unrecognised kind runs the `LInfinityAllocator` computation without an error | Unsupported (`L2Allocator`, `LInfinityAllocator`, `LPAllocator`, `QPAllocator` only; others raise `NotImplementedError`) | Unsupported (`L2Allocator`, `LInfinityAllocator`, `LPAllocator`, `QPAllocator` only; others raise `NotImplementedError`) |
| **Custom Controllers** | Use [`CustomController(fn)` or `CustomController.from_python(fn)`](source/backends/hardware/controllers/custom.md). A subclass of a built-in controller may run the original control law | Unsupported (`NotImplementedError`) | Unsupported (`NotImplementedError`) |
| **Custom Feedback / Feedforward / Desaturation** | Unsupported. The control law dispatches on the built-in kinds. A `Feedback` subclass with its own `kind` is not called (the feedforward torque alone is commanded), a `Feedforward` subclass gives zero feedforward and a `Desaturation` subclass does no desaturation, all without an error | Unsupported (`MRPFeedbackLinearized` and `QuaternionPD`, `Passthrough`, `NoDesaturation`, `HoganSchaubManagement` only; others raise `NotImplementedError`) | Unsupported (`MRPFeedbackLinearized` and `QuaternionPD`, `Passthrough`, `NoDesaturation`, `HoganSchaubManagement` only; others raise `NotImplementedError`) |
| **Goals** (custom `Goal` subclasses) | Unsupported. Unrecognised goals raise `TypeError`. A `QuaternionGoal` subclass can be accepted but its `reference()` override is ignored | Unsupported (`NotImplementedError`) | Unsupported (`NotImplementedError`) |
| **Custom Pointing Boresights** (`boresight != [0, 0, 1]` on pointing goals) | Supported | Supported | Supported |
| **Sensor bias models** (`Bias`, `FixedBias`, `LinearDrift`, `RandomWalkBias`, `ScaleFactorError` as a sensor's `bias`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) |
| **Magnetorquer `noise`, `bias`, `misalignment`** | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) |
| **Orbit forces or thrust with the split `Solver`** (zonal gravity terms, drag, SRP or third-body force models; a thruster with non-zero thrust) | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force |
