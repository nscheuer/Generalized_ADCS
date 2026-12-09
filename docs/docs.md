# Build the documentation

From the repository root, create and activate a virtual environment with Python
3.12 or newer (the pins in `requirements.txt` need it):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and documentation dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e '.[docs]'
```

Build the HTML docs:

```bash
sphinx-build -W -b html docs/source docs/build
```

View them by opening `docs/build/index.html` in a browser, or serve them locally:

```bash
python -m http.server 8000 -d docs/build
```

Then open <http://localhost:8000>.
