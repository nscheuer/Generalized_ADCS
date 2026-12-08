import pytest

from GenADCS.backends.shared.backend_names import normalize_backend


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Python", "Python"), ("C", "C"), ("cpp", "C"), ("Rust", "Rust"), ("rust", "Rust")],
)
def test_exact_backend_names_are_accepted(name, expected):
    assert normalize_backend(name) == expected


@pytest.mark.parametrize("name", ["python", "PYTHON", "c", "CPP", "C++", "RUST", " Rust ", "jython", "", "JAX", None])
def test_other_backend_names_are_rejected(name):
    with pytest.raises(ValueError, match="unknown backend"):
        normalize_backend(name)
