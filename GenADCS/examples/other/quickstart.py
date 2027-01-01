"""Run the Learning GenADCS quickstart with Python, C or Rust."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parent.parent / "learning_genadcs" / "quickstart.py"), run_name="__main__")
