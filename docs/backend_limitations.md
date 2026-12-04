# Backend Capability Limitations

`GenADCS.simulate()` validates configuration against the selected backend
(`Python`, `C`, or `Rust`) before propagation begins and raises
`NotImplementedError` for unsupported components or parameters rather than
silently falling back to default behaviour.

## Summary of Limitations

| Feature / Component | Python | C (`cpp` / `C++`) | Rust |
|---|---|---|---|
| **Allocators** (`LPAllocator`, `QPAllocator`, custom) | Supported | Unsupported (`L2Allocator`, `LInfinityAllocator` only) | Unsupported (`L2Allocator`, `LInfinityAllocator` only) |
| **Custom Controllers** (non-built-in `Controller` subclasses) | Supported | Unsupported | Unsupported |
| **Custom Feedback / Feedforward / Desaturation** | Supported | Unsupported (`MRPFeedbackLinearized`, `Passthrough`, `NoDesaturation`, `HoganSchaubManagement` only) | Unsupported (`MRPFeedbackLinearized`, `Passthrough`, `NoDesaturation`, `HoganSchaubManagement` only) |
| **Goals** (`VectorGoal`, `TwoVectorGoal`, custom `Goal` subclasses) | Supported | Unsupported | Unsupported |
| **Custom Pointing Boresights** (`boresight != [0, 0, 1]` on pointing goals) | Supported | Supported | Unsupported (default `[0, 0, 1]` only) |
| **Magnetorquer `noise`, `bias`, `misalignment`** | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) | Unsupported (must be `0` / `(0, 0, 0)`) |
