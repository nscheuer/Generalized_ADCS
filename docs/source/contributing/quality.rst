Formatting and lint
===================

Run the same checks as the pull request job from the repository root.
Use a Python 3.12 environment and the stable Rust toolchain with the
Clippy and rustfmt components installed.

.. code-block:: bash

   python -m pip install -r .github/scripts/style-requirements.txt -e .
   python .github/scripts/check_changes.py "$(git merge-base HEAD origin/3_0/playground)"

Use the target branch for your change. Stage new files so Git includes them.
The command reads tracked files as they are on disk and never reformats them.
In CI the comparison is between the target commit and GitHub's test merge.

What blocks a change
--------------------

* Ruff checks Python formatting and lint. Strict Pyright checks the project's
  configured Python backend and test directories.
* clang-format checks C++ layout. The native build still treats compiler
  warnings as errors.
* rustfmt checks Rust layout. A Rust source edit runs Clippy on the locked
  workspace, including tests. CI collects lints at warning level so that
  older deny-by-default lints do not stop analysis of later crates.
* A lint diagnostic whose primary location starts on an added or replaced
  line fails the check. A formatter edit that overlaps such a line also
  fails. New files and renames are checked in full. Compiler failures and
  checker errors always fail. Changes that only delete lines do not trigger
  a source check.

Keep unrelated formatting out of your patch. Review a file with
``ruff format --diff path.py``, ``clang-format --dry-run --Werror path.cpp``
or ``rustfmt --check --config skip_children=true path.rs``. Use
``ruff check path.py`` for lint details. The incremental check leaves
untouched diagnostics for separate cleanup.

Optional pre-commit hook
------------------------

.. code-block:: bash

   python -m pip install pre-commit
   pre-commit install

The local hook uses the tools on your path and checks the staged changes
against ``HEAD``. Activate your development environment before committing.
