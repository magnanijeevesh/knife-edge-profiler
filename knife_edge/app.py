"""
app.py -- PySide6 GUI for manual-stage knife-edge beam profiling.

Run:  python run.py   (or: python -m knife_edge)

Workflow (manual micrometer stage):
  0. First launch: enter the instrument (micrometer calibration, smallest
     stage step, position reading error, power-meter resolution and noise).
     Optionally measure laser stability to set the power noise.
  1. Pick the scan axis (X or Y), scan direction and metadata.
  2. Knife fully OUT: read the power and press "Reference (knife out)".
  3. Move the knife, type position and power, press Enter. Several readings
     can be typed comma-separated: "0.512, 0.513, 0.511" -> mean ± std.
  4. At the end, pull the knife out again and press "Reference" once more.
     With >= 2 references the laser drift is corrected point by point.
  5. "Compute uncertainty" runs the Monte Carlo; the results panel shows the
     clip-level widths and the Gaussian check.

All fitting/plotting lives in core.py (no Qt), so it can also be used from
scripts or notebooks.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths, Qt
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog,
    QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import core

UNITS = {"µm": 1.0, "mm": 1000.0, "div": None}  # div -> Instrument.um_per_div
SETTINGS_KEY = "instrument"


def dspin(lo, hi, dec, suffix="", value=None, step=None):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    if step is not None:
        s.setSingleStep(step)
    if value is not None:
        s.setValue(value)
    return s


def parse_numbers(text: str) -> list[float]:
    return [float(t) for t in text.replace(";", ",").replace("\n", ",").split(",") if t.strip()]


class PowerMeter:
    """Hook for automatic power readings. Replace read() with a real driver
    (e.g. Thorlabs PM100 via pyvisa/TLPM) and set available = True."""
    available = False

    def read(self, n: int = 1) -> list[float]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Laser stability dialog
# ---------------------------------------------------------------------------
class StabilityDialog(QDialog):
    """Type a series of unblocked readings -> laser noise (%) and drift (%/min)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Measure laser stability")
        self.result_stats: dict | None = None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(
            "Knife fully out. Read the power meter at a steady pace\n"
            "(e.g. once per second for 10–30 s) and type the readings below,\n"
            "separated by commas or new lines."))
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("1.065, 1.066, 1.064, ...")
        lay.addWidget(self.text)
        form = QFormLayout()
        self.interval = dspin(0.1, 600, 1, " s", 1.0)
        form.addRow("Time between readings", self.interval)
        lay.addLayout(form)
        self.out = QLabel("–")
        self.out.setStyleSheet("font-family: Consolas, monospace;")
        lay.addWidget(self.out)
        calc = QPushButton("Compute")
        calc.clicked.connect(self.compute)
        lay.addWidget(calc)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Use as power noise")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def compute(self) -> bool:
        try:
            st = core.stability_stats(parse_numbers(self.text.toPlainText()),
                                      self.interval.value())
        except ValueError as exc:
            self.out.setText(str(exc))
            return False
        self.result_stats = st
        self.out.setText(
            f"n = {st['n']} over {st['duration_s']:.0f} s,  mean = {st['mean_mw']:.5g} mW\n"
            f"noise (detrended) = {st['noise_pct']:.3f} %\n"
            f"drift = {st['drift_pct_per_min']:+.3f} %/min"
            + ("\n⚠ drift is significant: use knife-out references during scans"
               if abs(st["drift_pct_per_min"]) > 0.2 else ""))
        return True

    def _accept(self):
        if self.result_stats is None and not self.compute():
            return
        self.accept()


# ---------------------------------------------------------------------------
# Instrument / calibration dialog
# ---------------------------------------------------------------------------
class InstrumentDialog(QDialog):
    def __init__(self, inst: core.Instrument, parent=None, first_run=False):
        super().__init__(parent)
        self.setWindowTitle("Instrument & calibration")
        lay = QVBoxLayout(self)
        if first_run:
            intro = QLabel("Please describe your stage and detector. These values set the\n"
                           "suggested step sizes and the uncertainty of the beam radius.\n"
                           "You can change them later under Settings → Instrument.")
            intro.setStyleSheet("color: #444;")
            lay.addWidget(intro)

        st = QGroupBox("Knife stage (micrometer)")
        fs = QFormLayout(st)
        self.um_div = dspin(0.001, 1e4, 3, " µm/div", inst.um_per_div)
        self.step = dspin(0.01, 1e4, 2, " µm", inst.stage_step_um)
        self.pos_u = dspin(0.0, 1e3, 2, " µm", inst.position_u_um)
        self.scale_u = dspin(0.0, 50, 2, " %", inst.scale_u_pct, 0.1)
        dflt = QPushButton("= step/√12")
        dflt.setToolTip("Reading to the nearest step gives a uniform error with std step/√12")
        dflt.clicked.connect(lambda: self.pos_u.setValue(
            core.Instrument.default_position_u(self.step.value())))
        row = QHBoxLayout(); row.addWidget(self.pos_u); row.addWidget(dflt)
        fs.addRow("Micrometer calibration", self.um_div)
        fs.addRow("Smallest stage movement", self.step)
        fs.addRow("Position reading error (1σ)", row)
        fs.addRow("Calibration uncertainty", self.scale_u)
        self._tip(self.step, "Smallest increment you can reliably set and read. "
                             "Suggested positions are rounded to it.")
        self._tip(self.scale_u, "Uncertainty of µm/div itself. It scales w directly "
                                "(e.g. 1 % → 1 % in w).")
        lay.addWidget(st)

        dt = QGroupBox("Power meter")
        fd = QFormLayout(dt)
        self.res = dspin(0.0, 100, 6, " mW", inst.power_resolution_mw, 0.001)
        self.noise = dspin(0.0, 50, 3, " %", inst.power_noise_pct, 0.05)
        self.floor = dspin(0.0, 100, 6, " mW", inst.power_noise_floor_mw, 0.001)
        self.acc = dspin(0.0, 50, 2, " %", inst.meter_accuracy_pct, 0.5)
        meas = QPushButton("Measure laser stability…")
        meas.clicked.connect(self.measure_stability)
        nrow = QHBoxLayout(); nrow.addWidget(self.noise); nrow.addWidget(meas)
        fd.addRow("Display resolution (last digit)", self.res)
        fd.addRow("Reading noise (1σ, relative)", nrow)
        fd.addRow("Noise floor (1σ, absolute)", self.floor)
        fd.addRow("Calibration accuracy", self.acc)
        self._tip(self.noise, "Reading-to-reading scatter: laser noise + meter noise. "
                              "Use 'Measure laser stability' to get it from data.")
        self._tip(self.floor, "Scatter that remains with the beam fully blocked (dark noise).")
        self._tip(self.acc, "Absolute calibration (datasheet, e.g. ±3 %). It only scales "
                            "the power: it does NOT change w.")
        lay.addWidget(dt)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    @staticmethod
    def _tip(w, text):
        w.setToolTip(text)

    def measure_stability(self):
        d = StabilityDialog(self)
        if d.exec() and d.result_stats:
            self.noise.setValue(d.result_stats["noise_pct"])

    def instrument(self) -> core.Instrument:
        return core.Instrument(
            um_per_div=self.um_div.value(), stage_step_um=self.step.value(),
            position_u_um=self.pos_u.value(), scale_u_pct=self.scale_u.value(),
            power_resolution_mw=self.res.value(), power_noise_pct=self.noise.value(),
            power_noise_floor_mw=self.floor.value(), meter_accuracy_pct=self.acc.value())


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class KnifeEdgeWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Knife-Edge Beam Profiler")
        self.resize(1400, 880)

        self.settings = QSettings("KnifeEdge", "KnifeEdgeProfiler")
        self.inst, first_run = self._load_instrument()
        self.scans: dict[str, core.Scan] = {"X": core.Scan(core.ScanMeta(axis="X")),
                                            "Y": core.Scan(core.ScanMeta(axis="Y"))}
        self.meter = PowerMeter()
        self.suggestion_um: float | None = None
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        self.autosave_dir = Path(self.settings.value("autosave_dir",
                                                     str(Path(docs) / "KnifeEdge")))

        self._build_ui()
        self._build_menu()
        self._load_meta_into_form()
        self._update_inst_label()
        self._refresh()
        if first_run:
            self.edit_instrument(first_run=True)

    # ------------------------------------------------------------ settings
    def _load_instrument(self) -> tuple[core.Instrument, bool]:
        raw = self.settings.value(SETTINGS_KEY)
        if not raw:
            return core.Instrument(), True
        try:
            import json
            return core.Instrument.from_dict(json.loads(raw)), False
        except (ValueError, TypeError):
            return core.Instrument(), True

    def _save_instrument(self):
        import json
        self.settings.setValue(SETTINGS_KEY, json.dumps(asdict(self.inst)))

    def edit_instrument(self, first_run=False):
        d = InstrumentDialog(self.inst, self, first_run=first_run)
        if d.exec():
            self.inst = d.instrument()
            self._save_instrument()
            for sc in self.scans.values():
                sc.mc = None  # uncertainty must be recomputed with new settings
            self._update_inst_label()
            self._refresh(refit=False)
            self.use_suggestion()
        elif first_run:
            self._save_instrument()  # keep defaults; don't ask again every launch
            self._status("Using default instrument settings: change them under Settings → Instrument.")

    def _update_inst_label(self):
        i = self.inst
        self.inst_label.setText(
            f"{i.um_per_div:g} µm/div · step {i.stage_step_um:g} µm · σx {i.position_u_um:.2g} µm\n"
            f"meter res {i.power_resolution_mw:g} mW · noise {i.power_noise_pct:.2g} %"
            + (f" + {i.power_noise_floor_mw:g} mW" if i.power_noise_floor_mw else ""))

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        left = QWidget()
        lv = QVBoxLayout(left)

        # --- Instrument summary
        ig = QGroupBox("Instrument")
        il = QHBoxLayout(ig)
        self.inst_label = QLabel()
        self.inst_label.setStyleSheet("color: #333; font-size: 11px;")
        ib = QPushButton("Edit…")
        ib.clicked.connect(lambda: self.edit_instrument())
        il.addWidget(self.inst_label, 1)
        il.addWidget(ib)
        lv.addWidget(ig)

        # --- Scan setup
        setup = QGroupBox("Scan setup")
        fl = QFormLayout(setup)
        self.session_edit = QLineEdit(f"{date.today():%Y%m%d}_knifeEdge")
        self.axis_combo = QComboBox(); self.axis_combo.addItems(["X", "Y"])
        self.dir_combo = QComboBox(); self.dir_combo.addItems(["increasing", "decreasing"])
        self.z_spin = dspin(-1e4, 1e4, 3, " mm")
        self.wl_spin = dspin(100, 20000, 1, " nm")
        self.laser_edit = QLineEdit(); self.laser_edit.setPlaceholderText("e.g. Excelsior 532")
        self.optic_edit = QLineEdit(); self.optic_edit.setPlaceholderText("e.g. Olympus 10X NA 0.25")
        self.unit_combo = QComboBox(); self.unit_combo.addItems(list(UNITS))
        self.step_spin = dspin(0.1, 1e5, 1, " µm", 250.0)
        fl.addRow("Session", self.session_edit)
        fl.addRow("Axis", self.axis_combo)
        fl.addRow("Direction", self.dir_combo)
        fl.addRow("z position", self.z_spin)
        fl.addRow("Wavelength", self.wl_spin)
        fl.addRow("Laser", self.laser_edit)
        fl.addRow("Optic", self.optic_edit)
        fl.addRow("Entry units", self.unit_combo)
        fl.addRow("Default step", self.step_spin)
        lv.addWidget(setup)

        # --- Point entry
        entry = QGroupBox("Add point")
        ev = QVBoxLayout(entry)
        ef = QFormLayout()
        self.pos_edit = QLineEdit()
        self.pwr_edit = QLineEdit(); self.pwr_edit.setPlaceholderText("mW, or 0.51, 0.512, 0.511")
        ef.addRow("Position", self.pos_edit)
        ef.addRow("Power (mW)", self.pwr_edit)
        ev.addLayout(ef)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add  ⏎"); self.add_btn.setDefault(True)
        self.use_sugg_btn = QPushButton("Use suggested")
        self.meter_btn = QPushButton("Read meter")
        self.meter_btn.setEnabled(self.meter.available)
        self.meter_btn.setToolTip("No power meter driver connected (see PowerMeter class)")
        for b in (self.add_btn, self.use_sugg_btn, self.meter_btn):
            row.addWidget(b)
        ev.addLayout(row)
        rrow = QHBoxLayout()
        self.ref_btn = QPushButton("Reference (knife out)")
        self.ref_btn.setToolTip("Pull the knife fully out, type the power above, click.\n"
                                "Do it at the start and end of the scan (and every ~10 points "
                                "on long scans).")
        self.drift_chk = QCheckBox("Correct drift")
        self.drift_chk.setChecked(True)
        rrow.addWidget(self.ref_btn); rrow.addWidget(self.drift_chk)
        ev.addLayout(rrow)
        self.drift_label = QLabel(); self.drift_label.setWordWrap(True)
        self.drift_label.setStyleSheet("font-size: 11px;")
        ev.addWidget(self.drift_label)
        self.sugg_label = QLabel(); self.sugg_label.setWordWrap(True)
        self.sugg_label.setStyleSheet("color: #b35900;")
        ev.addWidget(self.sugg_label)
        lv.addWidget(entry)

        # --- Data table
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["#", "Position (µm)", "Power (mW)",
                                              "Std (mW)", "N", "t (s)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        lv.addWidget(self.table, stretch=1)
        trow = QHBoxLayout()
        self.del_btn = QPushButton("Delete selected")
        self.undo_btn = QPushButton("Undo last")
        self.clear_btn = QPushButton("Clear scan")
        for b in (self.del_btn, self.undo_btn, self.clear_btn):
            trow.addWidget(b)
        lv.addLayout(trow)

        # --- Right side: plots + results
        self.tabs = QTabWidget()
        self.figs: dict[str, tuple[Figure, FigureCanvasQTAgg]] = {}
        for key, title in (("ke", "Knife edge"), ("lin", "Linearized"),
                           ("der", "Derivative"), ("prof", "Beam profile")):
            fig = Figure(figsize=(7, 5))
            canvas = FigureCanvasQTAgg(fig)
            tab = QWidget(); tv = QVBoxLayout(tab)
            tv.addWidget(NavigationToolbar2QT(canvas, self)); tv.addWidget(canvas)
            self.tabs.addTab(tab, title)
            self.figs[key] = (fig, canvas)
        self.tabs.currentChanged.connect(lambda _: self._draw_plots())

        res_box = QWidget(); rb = QVBoxLayout(res_box); rb.setContentsMargins(0, 0, 0, 0)
        brow = QHBoxLayout()
        self.check_label = QLabel()
        self.check_label.setStyleSheet("font-weight: bold; padding: 2px 6px;")
        self.mc_btn = QPushButton("Compute uncertainty (Monte Carlo)")
        self.mc_btn.setToolTip("Simulates the scan with your stage and detector errors "
                               "and refits it a few hundred times.")
        brow.addWidget(self.check_label, 1); brow.addWidget(self.mc_btn)
        rb.addLayout(brow)
        self.results_label = QLabel()
        self.results_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.results_label.setStyleSheet("font-family: Consolas, monospace; padding: 6px;")
        self.results_label.setWordWrap(True)
        rb.addWidget(self.results_label)

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.tabs); right.addWidget(res_box)
        right.setSizes([600, 280])

        split = QSplitter(); split.addWidget(left); split.addWidget(right)
        split.setSizes([440, 960])
        self.setCentralWidget(split)

        # --- Signals
        self.add_btn.clicked.connect(self.add_point)
        self.pwr_edit.returnPressed.connect(self.add_point)
        self.pos_edit.returnPressed.connect(self.pwr_edit.setFocus)
        self.use_sugg_btn.clicked.connect(self.use_suggestion)
        self.meter_btn.clicked.connect(self.read_meter)
        self.ref_btn.clicked.connect(self.add_reference)
        self.drift_chk.toggled.connect(self._drift_toggled)
        self.mc_btn.clicked.connect(self.compute_uncertainty)
        self.del_btn.clicked.connect(self.delete_selected)
        self.undo_btn.clicked.connect(self.undo_last)
        self.clear_btn.clicked.connect(self.clear_scan)
        self.axis_combo.currentTextChanged.connect(self._axis_changed)
        self.dir_combo.currentTextChanged.connect(self._meta_changed)
        for w in (self.z_spin, self.wl_spin):
            w.valueChanged.connect(self._meta_changed)
        for w in (self.laser_edit, self.optic_edit):
            w.editingFinished.connect(self._meta_changed)
        self.unit_combo.currentTextChanged.connect(self._units_changed)
        self.step_spin.valueChanged.connect(lambda _: self._refresh(refit=False))
        self._units_changed(self.unit_combo.currentText())

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        self._action(m, "&Import CSV into current axis…", self.import_csv, QKeySequence.StandardKey.Open)
        self._action(m, "&Save current scan CSV…", self.save_csv, QKeySequence.StandardKey.Save)
        m.addSeparator()
        self._action(m, "&Export results (JSON + MAT + PDFs)…", self.export_results, "Ctrl+E")
        self._action(m, "Set &autosave folder…", self.choose_autosave)
        m.addSeparator()
        self._action(m, "&Quit", self.close, QKeySequence.StandardKey.Quit)
        e = self.menuBar().addMenu("&Edit")
        self._action(e, "&Undo last point", self.undo_last, QKeySequence.StandardKey.Undo)
        s = self.menuBar().addMenu("&Settings")
        self._action(s, "&Instrument && calibration…", lambda: self.edit_instrument())
        self._action(s, "Measure laser &stability…", self.measure_stability)

    def _action(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)

    # ------------------------------------------------------------- helpers
    @property
    def scan(self) -> core.Scan:
        return self.scans[self.axis_combo.currentText()]

    def _factor(self) -> float:
        u = self.unit_combo.currentText()
        return self.inst.um_per_div if UNITS[u] is None else UNITS[u]

    def _status(self, msg, ms=6000):
        self.statusBar().showMessage(msg, ms)

    def _readings(self) -> list[float] | None:
        try:
            vals = parse_numbers(self.pwr_edit.text())
            if not vals:
                raise ValueError
            return vals
        except ValueError:
            self._status("Enter power in mW (comma-separate repeated readings).")
            self.pwr_edit.setFocus()
            return None

    # ------------------------------------------------------------- actions
    def add_point(self):
        try:
            pos_um = float(self.pos_edit.text().strip()) * self._factor()
        except ValueError:
            self._status("Enter a numeric position."); self.pos_edit.setFocus(); return
        readings = self._readings()
        if readings is None:
            return
        try:
            pt = self.scan.add_point(pos_um, readings)
        except ValueError as exc:
            self._status(str(exc)); return

        if pt.out_of_order:
            self._status("⚠ Point breaks the scan direction: backlash may bias it "
                         "(shown in red). Re-approach from the start side.", 10000)
        res = self.inst.stage_step_um
        if res > 0 and abs(pos_um / res - round(pos_um / res)) > 0.01:
            self._status(f"Note: {pos_um:g} µm is not a multiple of the stage step "
                         f"({res:g} µm). Check the reading.", 8000)
        self.pwr_edit.clear()
        self._refresh()
        self.use_suggestion()  # prefill next position; user confirms or overtypes
        self.pos_edit.setFocus(); self.pos_edit.selectAll()

    def add_reference(self):
        readings = self._readings()
        if readings is None:
            return
        ref = self.scan.add_ref(readings)
        self.pwr_edit.clear()
        n = len(self.scan.refs)
        self._status(f"Reference {n}: {ref.power_mw:.5g} mW (knife out)."
                     + ("  Take another at the end of the scan." if n == 1 else ""))
        self._refresh()

    def _drift_toggled(self, on: bool):
        for sc in self.scans.values():
            sc.drift_correct = on
        self._refresh()

    def use_suggestion(self):
        if self.suggestion_um is None:
            self.pos_edit.clear(); return
        val = self.suggestion_um / self._factor()
        self.pos_edit.setText(f"{val:.6g}")

    def read_meter(self):
        try:
            vals = self.meter.read(3)
            self.pwr_edit.setText(", ".join(f"{v:.6g}" for v in vals))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Power meter", str(exc))

    def measure_stability(self):
        d = StabilityDialog(self)
        if d.exec() and d.result_stats:
            self.inst.power_noise_pct = d.result_stats["noise_pct"]
            self._save_instrument()
            for sc in self.scans.values():
                sc.mc = None
            self._update_inst_label()
            self._refresh(refit=False)
            self._status(f"Power noise set to {self.inst.power_noise_pct:.3f} %.")

    def compute_uncertainty(self):
        sc = self.scan
        if sc.fit is None:
            self._status("Fit the scan first."); return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            sc.mc = core.monte_carlo(sc, self.inst, n=200)
        finally:
            QApplication.restoreOverrideCursor()
        self._refresh(refit=False)

    def delete_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.scan.remove_point(r)
        if rows:
            self._refresh()

    def undo_last(self):
        if self.scan.points:
            self.scan.remove_point(len(self.scan.points) - 1)
            self._refresh(); self.use_suggestion()

    def clear_scan(self):
        sc = self.scan
        if (sc.points or sc.refs) and QMessageBox.question(
                self, "Clear scan", f"Delete all {len(sc.points)} points and "
                f"{len(sc.refs)} references of the {sc.meta.axis} scan?"
        ) == QMessageBox.StandardButton.Yes:
            sc.clear(); self._refresh()

    def import_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import knife-edge CSV", "", "CSV (*.csv)")
        if not path:
            return
        if self.scan.points and QMessageBox.question(
                self, "Replace scan", "Replace the current points with the file contents?"
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            loaded = core.load_csv(path, meta=self.scan.meta)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import failed", str(exc)); return
        loaded.drift_correct = self.drift_chk.isChecked()
        self.scans[self.scan.meta.axis] = loaded
        self.session_edit.setText(Path(path).stem)
        self._load_meta_into_form()
        self._refresh()
        extra = f", {len(loaded.refs)} references" if loaded.refs else ""
        self._status(f"Imported {len(loaded.points)} points{extra} from {Path(path).name} "
                     "(positions read as µm, power as mW).")

    def save_csv(self):
        default = f"{self.session_edit.text()}_{self.scan.meta.axis}.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Save scan", default, "CSV (*.csv)")
        if path:
            core.save_csv(self.scan, path); self._status(f"Saved {path}")

    def export_results(self):
        if not any(s.fit for s in self.scans.values()):
            QMessageBox.information(self, "Export", "No fitted scan to export yet."); return
        folder = QFileDialog.getExistingDirectory(self, "Export folder", str(self.autosave_dir))
        if not folder:
            return
        base = Path(folder) / self.session_edit.text()
        src = self.session_edit.text()
        written = []
        for axis, sc in self.scans.items():
            if sc.points:
                p = base.with_name(f"{base.name}_{axis}.csv"); core.save_csv(sc, p); written.append(p)
        p = base.with_name(f"{base.name}_results.json")
        core.save_results_json(self.scans, p, src, self.inst); written.append(p)
        p = base.with_name(f"{base.name}_results.mat")
        core.save_results_mat(self.scans, p, src, self.inst); written.append(p)
        written += core.export_pdfs(self.scans, base)
        QMessageBox.information(self, "Export", "Wrote:\n" + "\n".join(x.name for x in written))

    def choose_autosave(self):
        d = QFileDialog.getExistingDirectory(self, "Autosave folder", str(self.autosave_dir))
        if d:
            self.autosave_dir = Path(d)
            self.settings.setValue("autosave_dir", d)
            self._autosave()

    # ----------------------------------------------------------- form sync
    def _axis_changed(self, _):
        self._load_meta_into_form(); self._refresh(refit=False); self.use_suggestion()

    def _load_meta_into_form(self):
        m = self.scan.meta
        widgets = (self.dir_combo, self.z_spin, self.wl_spin, self.laser_edit, self.optic_edit)
        for w in widgets:
            w.blockSignals(True)
        self.dir_combo.setCurrentText(m.direction)
        self.z_spin.setValue(m.z_mm); self.wl_spin.setValue(m.wavelength_nm)
        self.laser_edit.setText(m.laser); self.optic_edit.setText(m.optic)
        for w in widgets:
            w.blockSignals(False)

    def _meta_changed(self, *_):
        m = self.scan.meta
        direction_changed = m.direction != self.dir_combo.currentText()
        m.direction = self.dir_combo.currentText()
        m.z_mm = self.z_spin.value(); m.wavelength_nm = self.wl_spin.value()
        m.laser = self.laser_edit.text(); m.optic = self.optic_edit.text()
        if direction_changed:
            self.scan._reflag(); self._refresh(refit=False)

    def _units_changed(self, unit):
        self.pos_edit.setPlaceholderText(f"stage reading ({unit})")
        self.use_suggestion()

    # ------------------------------------------------------------- refresh
    def _refresh(self, refit: bool = True):
        sc = self.scan
        if refit:
            sc.refit()
        self.suggestion_um, msg = sc.suggest_next(self.step_spin.value(),
                                                  self.inst.stage_step_um)
        self.sugg_label.setText(
            msg if self.suggestion_um is None else
            f"Next ≈ {self.suggestion_um:.0f} µm "
            f"({self.suggestion_um / self._factor():.6g} {self.unit_combo.currentText()}). {msg}")

        self._fill_table()
        self._update_drift_label()
        self._draw_plots()
        self._update_results()
        self._autosave()

    def _draw_plots(self):
        """Redraw only the visible tab (keeps live entry fast)."""
        key = list(self.figs)[self.tabs.currentIndex()]
        fig, canvas = self.figs[key]
        if key == "ke":
            core.draw_knife_edge(fig, self.scan, self.suggestion_um)
        elif key == "lin":
            core.draw_linearized(fig, self.scan)
        elif key == "der":
            core.draw_derivative(fig, self.scan)
        else:
            core.draw_profile_2d(fig, self.scans)
        canvas.draw_idle()

    def _update_drift_label(self):
        info = self.scan.drift_info()
        n = info["n_refs"]
        if n == 0:
            txt, col = "No references yet: knife out → type power → 'Reference'.", "#666"
        elif not info["usable"]:
            txt, col = f"{n} reference. {info['reason']}", "#b35900"
        else:
            ch = info["change_pct"]
            applied = self.scan.drift_factors() is not None
            col = "#a00" if abs(ch) > 2 else ("#b35900" if abs(ch) > 0.5 else "#2a7a2a")
            txt = (f"{n} references: laser changed {ch:+.2f} % "
                   f"({info['slope_pct_per_min']:+.3f} %/min). "
                   f"{'Correction applied.' if applied else 'Correction OFF.'}")
        self.drift_label.setText(txt)
        self.drift_label.setStyleSheet(f"font-size: 11px; color: {col};")

    def _fill_table(self):
        pts = self.scan.points
        t0 = min((p.time_s for p in pts if math.isfinite(p.time_s)), default=math.nan)
        self.table.setRowCount(len(pts))
        for r, p in enumerate(pts):
            t = f"{p.time_s - t0:.0f}" if math.isfinite(p.time_s) and math.isfinite(t0) else "–"
            vals = [str(r + 1), f"{p.position_um:g}", f"{p.power_mw:.5g}",
                    f"{p.power_std_mw:.2g}" if p.n_readings > 1 else "–", str(p.n_readings), t]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if p.out_of_order:
                    it.setBackground(QColor(255, 220, 220))
                    it.setToolTip("Out of scan order (backlash risk)")
                self.table.setItem(r, c, it)
        if pts:
            self.table.scrollToBottom()

    def _update_results(self):
        sc = self.scan
        f = sc.fit
        lines = []
        if f is None:
            self.check_label.setText("")
            self.check_label.setStyleSheet("")
            lines.append(f"{sc.meta.axis}: {len(sc.points)} pts  {sc.fit_error or ''}")
        else:
            flag = "" if sc.fit_is_trusted() else "  [provisional]"
            lines.append(
                f"{sc.meta.axis} fit:  w = {f.w_um:.1f} ± {f.w_err_um:.1f} µm (fit)   "
                f"2w = {f.diameter_um/1000:.4f} mm   x0 = {f.x0_um/1000:.4f} mm   "
                f"P = {f.total_power_mw:.4g} mW   R² = {f.rsquare:.5f}   "
                f"RMSE = {f.rmse_mw*1000:.2f} µW{flag}")
            clip = core.clip_widths(sc)
            parts = []
            for lab, v in clip.items():
                parts.append(f"{lab}: {v['w_um']:.1f} ({100*(v['w_um']/f.w_um-1):+.1f} %)"
                             if v else f"{lab}: n/a")
            lines.append("Clip widths w:  " + "   ".join(parts))

            g = core.gaussian_check(sc, self.inst, clip)
            ok = g["verdict"] == "ok"
            self.check_label.setText("✔ Consistent with a Gaussian beam" if ok
                                     else "⚠ Check the scan (see notes)")
            self.check_label.setStyleSheet(
                "font-weight: bold; padding: 2px 6px; border-radius: 3px; color: white; "
                f"background: {'#2a7a2a' if ok else '#c0392b'};")
            lines += ["  • " + m for m in g["messages"]]

            mc = sc.mc
            if mc:
                lines.append(
                    f"Uncertainty (MC, n={mc['n']}):  u(w) = {mc['total_um']:.1f} µm "
                    f"({100*mc['total_um']/f.w_um:.2f} %)   "
                    f"[position {mc['position']['std_um']:.1f}, power {mc['power']['std_um']:.1f}, "
                    f"calibration {mc['scale_um']:.1f}, data scatter {mc['fit_um']:.1f} µm]   "
                    f"bias {mc['combined']['bias_um']:+.1f} µm")
                lines.append(f"  Dominant: {mc['dominant']}.  (Meter calibration "
                             f"±{self.inst.meter_accuracy_pct:g} % affects P only, not w.)")
            else:
                lines.append("Uncertainty: press 'Compute uncertainty' (fit error alone "
                             "ignores stage and calibration errors).")

        other = "Y" if sc.meta.axis == "X" else "X"
        of = self.scans[other].fit
        if of:
            lines.append(f"{other} fit:  w = {of.w_um:.1f} ± {of.w_err_um:.1f} µm")
        wx, wy = core.beam_radii(self.scans)
        if wx and wy:
            lines.append(f"Ellipticity wmin/wmax = {min(wx, wy) / max(wx, wy):.3f}")
        self.results_label.setText("\n".join(lines))

    def _autosave(self):
        try:
            self.autosave_dir.mkdir(parents=True, exist_ok=True)
            for axis, sc in self.scans.items():
                if sc.points or sc.refs:
                    core.save_csv(sc, self.autosave_dir / f"{self.session_edit.text()}_{axis}.csv")
        except OSError as exc:
            self._status(f"Autosave failed: {exc}")


def main():
    app = QApplication(sys.argv)
    w = KnifeEdgeWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
