# Sphinx Instructions
In order to regenerate the Sphinx documentation, enter the `docs` folder and rebuild the project. Ensure that the virtual environment is activated.
```bash
source venv/bin/activate
cd docs/
make clean
sphinx-build -W -b html source build
```

In order to register new Python modules (generate new .rst files):
```bash
cd docs/
find source -maxdepth 1 -type f -name "*.rst" ! -name "index.rst" -delete
sphinx-apidoc -f -e --maxdepth 1 -o source/ ../GenADCS/
```

## Multi-Backend Documentation (Python / C++ / Rust)

Backend components are documented once per concept under `docs/source/backends/<component>.md` using MyST Markdown and `sphinx-design` synchronized tabs (`:sync: python`, `:sync: cpp`, `:sync: rust`):

- **Single source of truth for math**: Write the governing equations and parameter semantics once at the top of the `.md` page using `$ ... $` / `$$ ... $$` (enabled via `dollarmath` and `amsmath` in `conf.py`).
- **Synchronized language tabs**: Wrap backend-specific examples and API references in a `::::{tab-set}` with `:sync: python`, `:sync: cpp`, and `:sync: rust`. Selecting a language switches all tab sets across the page and session.
- **Python**: Use `.. automodule::` / `.. autoclass::` inside an `` ```{eval-rst} `` block. Follow the docstring rules below in `.py` files.
- **C++**: Document public classes and methods with `///` comments in the `.hpp` header and expose them via Sphinx's `.. cpp:class::` / `.. cpp:function::` directives inside the C++ tab.
- **Rust**: Document public structs and methods with `///` comments in the `.rs` file and list their signatures and behavior inside the Rust tab.

## Viewing Documentation
Open [docs/build/index.html](../docs/build/index.html) in a browser or IDE.

## Generating Documentation
Write a Sphinx+LaTeX documentation for these classes and functions, including:
- r""" strings
- Full math explanation with equations
- When referencing other classes or methods, use the full link :class:`~ADCS.etc`
- STRICTLY use :param:, :type:, :return:, :rtype:
- When using or creating tables, follow reST rules, means no ** allowed
- Every docstring field list must end with a blank line.
Write only the function header and the documentation.

Review your results and compare it with the rules above. If one of the rules is broken, notice and fix it.
