# Backend Capability Limitations

`GenADCS.simulate()` validates configuration against the selected backend
(`Python`, `C`, or `Rust`) before propagation begins and raises
`NotImplementedError` for unsupported components or parameters rather than
silently falling back to default behaviour.

## Summary of Limitations

| Feature / Component | Python | C (`cpp` / `C++`) | Rust |
|---|---|---|---|
| **Allocators** (custom `Allocator` subclasses) | Supported | Unsupported (`L2Allocator`, `LInfinityAllocator`, `LPAllocator`, `QPAllocator`, `QPWAllocator`, `QPGAllocator` only) | Unsupported (`L2Allocator`, `LInfinityAllocator`, `LPAllocator`, `QPAllocator`, `QPWAllocator`, `QPGAllocator` only) |
| **Custom Controllers** (non-built-in `Controller` subclasses) | Supported | Unsupported | Unsupported |
| **Custom Feedback / Feedforward / Desaturation** | Supported | Unsupported (`MRPFeedbackLinearized`, `Passthrough`, `NoDesaturation`, `HoganSchaubManagement` only) | Unsupported (`MRPFeedbackLinearized`, `Passthrough`, `NoDesaturation`, `HoganSchaubManagement` only) |
| **Goals** (custom `Goal` subclasses) | Supported | Unsupported | Unsupported |
| **Custom Pointing Boresights** (`boresight != [0, 0, 1]` on pointing goals) | Supported | Supported | Supported |
| **Sensor bias models** (`Bias`, `FixedBias`, `LinearDrift`, `RandomWalkBias`, `ScaleFactorError` as a sensor's `bias`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) | Supported, except `AutonomousStarTracker` (applies no bias; a bias model raises `ValueError`) |
| **Magnetorquer `noise`, `bias`, `misalignment`** | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) |
| **Orbit forces or thrust with the split `Solver`** (zonal gravity terms, drag, SRP or third-body force models; a thruster with non-zero thrust) | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force | Unsupported (raises `ValueError`; use a `CoupledSolver`). Thrusters: torque only with `Solver(ignore_thruster_force=True)`, which warns that the orbit ignores their force |
