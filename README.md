# Knife-Edge Beam Profiler

PySide6 desktop app for knife-edge measurement of Gaussian beam radius with a
**manual micrometer stage**: enter each position and power reading, and the erf
fit, residuals and suggested next position update live.

Model: `P(x) = pOffset - (p/2) * erf((x - x0) / (w / sqrt(2)))`, where w is the 1/e² radius.

## Setup (Windows, VS Code)

```powershell
git clone <your-repo-url>
cd knife-edge-profiler
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

In VS Code, select the `.venv` interpreter (Ctrl+Shift+P → *Python: Select Interpreter*).

- **Run the app:** F5 (uses `.vscode/launch.json`), or `python run.py`
- **Run tests:** `pytest`, or the Testing panel (flask icon)

## Layout

```
knife_edge/
  core.py      fit, CSV I/O, suggestions, figures (no Qt; testable)
  app.py       PySide6 GUI (thin layer over core)
tests/
  test_core.py regression tests against a reference scan
  data/        reference CSVs (Position [µm], Power [mW])
run.py         entry point (VS Code + PyInstaller)
```

Rule: physics and data handling go in `core.py` with a test; `app.py` only wires widgets.

## Input / output

- **Input:** CSV with `Position` (µm) and `Power` (mW). Optional `PowerStd`, `N`.
  Or manual entry in the app; repeated readings are typed comma-separated.
- **Autosave:** `Documents/KnifeEdge/<session>_<axis>.csv` after every point.
- **Export (Ctrl+E):** CSV, `_results.json` (for the optical bench app),
  `_results.mat` (MATLAB), and publication PDFs.

## Build a Windows executable

```powershell
pyinstaller --noconsole --onedir --name KnifeEdge run.py
```

Output is in `dist/KnifeEdge/`; copy the folder to the lab PC (no Python needed there).

## License note

The GUI uses PySide6 (Qt for Python, LGPL), so the packaged .exe can be shared freely.
