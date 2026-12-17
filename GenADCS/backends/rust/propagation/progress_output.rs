use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;

/// Write progress text to Python's `sys.stderr`. The caller may have released the GIL.
///
/// A failed write must not stop the run; Ctrl-C during the write is raised at the next check.
pub(crate) fn write_progress(text: &str) {
    // Rust unit tests run without a Python interpreter.
    // SAFETY: Py_IsInitialized may be called at any time.
    if unsafe { pyo3::ffi::Py_IsInitialized() } == 0 {
        eprint!("{text}");
        return;
    }
    Python::with_gil(|py| {
        let written = || -> PyResult<()> {
            let stream = py.import("sys")?.getattr("stderr")?;
            if !stream.is_none() {
                stream.call_method1("write", (text,))?;
                stream.call_method0("flush")?;
            }
            Ok(())
        };
        if let Err(error) = written() {
            if error.is_instance_of::<PyKeyboardInterrupt>(py) {
                // SAFETY: the interpreter is initialized and the GIL is held.
                unsafe { pyo3::ffi::PyErr_SetInterrupt() };
            }
        }
    });
}
