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
  test_core.py      regression tests against a reference scan
  test_analysis.py  clip widths, Gaussian check, Monte Carlo, drift, I/O
  data/        reference CSVs (Position [µm], Power [mW])
run.py         entry point (VS Code + PyInstaller)
```

Rule: physics and data handling go in `core.py` with a test; `app.py` only wires widgets.

## Measurement workflow

1. **First launch:** describe the instrument (Settings → Instrument): micrometer
   µm/div, smallest stage movement, position reading error (default step/√12),
   calibration uncertainty, power-meter resolution, noise and accuracy.
   *Measure laser stability* turns 10–30 unblocked readings into a noise value.
2. **Knife out → type power → "Reference (knife out)".**
3. Scan: type position and power, press Enter. Suggested positions are rounded
   to the stage step.
4. **Knife out again → "Reference"** at the end (and every ~10 points on long
   scans). With 2+ references the laser drift is corrected point by point.
5. **Compute uncertainty** (Monte Carlo) when the scan is complete.

## Analysis

| Tool | What it tells you |
|---|---|
| Erf fit | w, x0, total power, fit error |
| Clip widths (10–90, 16–84, 5–95) | Exact Gaussian factors 1.2816 / 1.0000 / 1.6449. All agree with the fit for a Gaussian beam |
| Gaussian check | Clip-width agreement, residual runs test, residual scatter vs declared detector noise |
| Linearized tab | erf⁻¹ of normalised power vs x: a straight line means Gaussian |
| Derivative tab | The line profile, for display only (differentiation amplifies noise) |
| Monte Carlo u(w) | Separate contributions from position, power and calibration, plus the bias |
| Drift | Laser change between knife-out references, and the correction applied |

Meter calibration accuracy scales the power only: it does not change w.
Micrometer calibration (µm/div) scales w directly.

## Input / output

- **Input:** CSV with `Position` (µm) and `Power` (mW). Optional `PowerStd`, `N`,
  `Time_s`; knife-out references in `<name>_refs.csv` beside it.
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
