import pytest

from GenADCS.backends.shared.backend_names import normalize_backend


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Python", "Python"), ("python", "Python"), ("PYTHON", "Python"),
        ("C", "C"), ("c", "C"), ("cpp", "C"), ("CPP", "C"), ("C++", "C"),
        ("Rust", "Rust"), ("rust", "Rust"), (" RUST ", "Rust"),
    ],
)
def test_backend_names_ignore_letter_case(name, expected):
    assert normalize_backend(name) == expected


@pytest.mark.parametrize("name", ["jython", "", "JAX"])
def test_unknown_backend_names_are_rejected(name):
    with pytest.raises(ValueError, match="unknown backend"):
        normalize_backend(name)
