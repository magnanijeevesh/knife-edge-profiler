"""
knife_edge_app.py -- PyQt6 GUI for manual-stage knife-edge beam profiling.

Run:  python run.py   (or: python -m knife_edge)

Workflow (manual micrometer stage):
  1. Pick the scan axis (X or Y), scan direction and metadata.
  2. Move the knife, type the position and the power-meter reading, press Enter.
     Several readings can be typed comma-separated: "0.512, 0.513, 0.511"
     -> stored as mean +- std and used as fit weights.
  3. The erf fit, residuals and the suggested next position update after
     every point. The table autosaves to CSV after every change.
  4. Export -> CSV (MATLAB-compatible), results JSON (for the bench app),
     results MAT, and publication PDFs.

All fitting/plotting lives in core.py (no Qt), so it can also be used
from scripts or notebooks.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

from PyQt6.QtCore import Qt, QStandardPaths
from PyQt6.QtGui import QAction, QColor, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from . import core

UNITS = {"µm": 1.0, "mm": 1000.0, "div": None}  # div -> uses µm/div spinbox


class PowerMeter:
    """Hook for automatic power readings. Replace read() with a real driver
    (e.g. Thorlabs PM100 via pyvisa/TLPM) and set available = True."""
    available = False

    def read(self, n: int = 1) -> list[float]:
        raise NotImplementedError


class KnifeEdgeWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Knife-Edge Beam Profiler")
        self.resize(1350, 820)

        self.scans: dict[str, core.Scan] = {"X": core.Scan(core.ScanMeta(axis="X")),
                                            "Y": core.Scan(core.ScanMeta(axis="Y"))}
        self.meter = PowerMeter()
        self.suggestion_um: float | None = None
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        self.autosave_dir = Path(docs) / "KnifeEdge"

        self._build_ui()
        self._build_menu()
        self._load_meta_into_form()
        self._refresh()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        left = QWidget()
        lv = QVBoxLayout(left)

        # --- Scan setup
        setup = QGroupBox("Scan setup")
        fl = QFormLayout(setup)
        self.session_edit = QLineEdit(f"{date.today():%Y%m%d}_knifeEdge")
        self.axis_combo = QComboBox(); self.axis_combo.addItems(["X", "Y"])
        self.dir_combo = QComboBox(); self.dir_combo.addItems(["increasing", "decreasing"])
        self.z_spin = self._dspin(-1e4, 1e4, 3, " mm")
        self.wl_spin = self._dspin(100, 20000, 1, " nm")
        self.laser_edit = QLineEdit(); self.laser_edit.setPlaceholderText("e.g. Excelsior 532")
        self.optic_edit = QLineEdit(); self.optic_edit.setPlaceholderText("e.g. Olympus 10X NA 0.25")
        self.unit_combo = QComboBox(); self.unit_combo.addItems(list(UNITS))
        self.div_spin = self._dspin(0.001, 1e4, 3, " µm/div"); self.div_spin.setValue(10.0)
        self.step_spin = self._dspin(0.1, 1e5, 1, " µm"); self.step_spin.setValue(250.0)
        fl.addRow("Session", self.session_edit)
        fl.addRow("Axis", self.axis_combo)
        fl.addRow("Direction", self.dir_combo)
        fl.addRow("z position", self.z_spin)
        fl.addRow("Wavelength", self.wl_spin)
        fl.addRow("Laser", self.laser_edit)
        fl.addRow("Optic", self.optic_edit)
        unit_row = QHBoxLayout(); unit_row.addWidget(self.unit_combo); unit_row.addWidget(self.div_spin)
        fl.addRow("Entry units", unit_row)
        fl.addRow("Default step", self.step_spin)
        lv.addWidget(setup)

        # --- Point entry
        entry = QGroupBox("Add point")
        ev = QVBoxLayout(entry)
        ef = QFormLayout()
        self.pos_edit = QLineEdit(); self.pos_edit.setPlaceholderText("stage reading")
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
        self.sugg_label = QLabel(); self.sugg_label.setWordWrap(True)
        self.sugg_label.setStyleSheet("color: #b35900;")
        ev.addWidget(self.sugg_label)
        lv.addWidget(entry)

        # --- Data table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Position (µm)", "Power (mW)", "Std (mW)", "N"])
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
        self.fig_ke = Figure(figsize=(7, 5))
        self.canvas_ke = FigureCanvasQTAgg(self.fig_ke)
        ke_tab = QWidget(); kv = QVBoxLayout(ke_tab)
        kv.addWidget(NavigationToolbar2QT(self.canvas_ke, self)); kv.addWidget(self.canvas_ke)

        self.fig_pr = Figure(figsize=(7, 5))
        self.canvas_pr = FigureCanvasQTAgg(self.fig_pr)
        pr_tab = QWidget(); pv = QVBoxLayout(pr_tab)
        pv.addWidget(NavigationToolbar2QT(self.canvas_pr, self)); pv.addWidget(self.canvas_pr)

        self.tabs = QTabWidget()
        self.tabs.addTab(ke_tab, "Knife edge")
        self.tabs.addTab(pr_tab, "Beam profile")

        self.results_label = QLabel()
        self.results_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.results_label.setStyleSheet("font-family: Consolas, monospace; padding: 6px;")
        right = QWidget(); rv = QVBoxLayout(right)
        rv.addWidget(self.tabs, stretch=1); rv.addWidget(self.results_label)

        split = QSplitter(); split.addWidget(left); split.addWidget(right)
        split.setSizes([430, 920])
        self.setCentralWidget(split)

        # --- Signals
        self.add_btn.clicked.connect(self.add_point)
        self.pwr_edit.returnPressed.connect(self.add_point)
        self.pos_edit.returnPressed.connect(self.pwr_edit.setFocus)
        self.use_sugg_btn.clicked.connect(self.use_suggestion)
        self.meter_btn.clicked.connect(self.read_meter)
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

    def _action(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)

    @staticmethod
    def _dspin(lo, hi, dec, suffix):
        s = QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setSuffix(suffix)
        s.setKeyboardTracking(False)
        return s

    # ------------------------------------------------------------- helpers
    @property
    def scan(self) -> core.Scan:
        return self.scans[self.axis_combo.currentText()]

    def _factor(self) -> float:
        u = self.unit_combo.currentText()
        return self.div_spin.value() if UNITS[u] is None else UNITS[u]

    def _status(self, msg, ms=6000):
        self.statusBar().showMessage(msg, ms)

    # ------------------------------------------------------------- actions
    def add_point(self):
        try:
            pos_um = float(self.pos_edit.text().strip()) * self._factor()
        except ValueError:
            self._status("Enter a numeric position."); self.pos_edit.setFocus(); return
        try:
            readings = [float(t) for t in self.pwr_edit.text().replace(";", ",").split(",") if t.strip()]
            pt = self.scan.add_point(pos_um, readings)
        except ValueError:
            self._status("Enter power in mW (comma-separate repeated readings).")
            self.pwr_edit.setFocus(); return

        if pt.out_of_order:
            self._status("⚠ Point breaks the scan direction: backlash may bias it "
                         "(shown in red). Re-approach from the start side.", 10000)
        self.pwr_edit.clear()
        self._refresh()
        self.use_suggestion()  # prefill next position; user confirms or overtypes
        self.pos_edit.setFocus(); self.pos_edit.selectAll()

    def use_suggestion(self):
        if self.suggestion_um is None:
            self.pos_edit.clear(); return
        val = self.suggestion_um / self._factor()
        self.pos_edit.setText(f"{val:.4g}")

    def read_meter(self):
        try:
            vals = self.meter.read(3)
            self.pwr_edit.setText(", ".join(f"{v:.6g}" for v in vals))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Power meter", str(exc))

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
        if self.scan.points and QMessageBox.question(
                self, "Clear scan", f"Delete all {len(self.scan.points)} points of the "
                f"{self.scan.meta.axis} scan?") == QMessageBox.StandardButton.Yes:
            self.scan.clear(); self._refresh()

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
        self.scans[self.scan.meta.axis] = loaded
        self.session_edit.setText(Path(path).stem)
        self._load_meta_into_form()
        self._refresh()
        self._status(f"Imported {len(loaded.points)} points from {Path(path).name} "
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
        p = base.with_name(f"{base.name}_results.json"); core.save_results_json(self.scans, p, src); written.append(p)
        p = base.with_name(f"{base.name}_results.mat"); core.save_results_mat(self.scans, p, src); written.append(p)
        written += core.export_pdfs(self.scans, base)
        QMessageBox.information(self, "Export", "Wrote:\n" + "\n".join(x.name for x in written))

    def choose_autosave(self):
        d = QFileDialog.getExistingDirectory(self, "Autosave folder", str(self.autosave_dir))
        if d:
            self.autosave_dir = Path(d); self._autosave()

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
        self.div_spin.setEnabled(UNITS[unit] is None)
        self.pos_edit.setPlaceholderText(f"stage reading ({unit})")
        self.use_suggestion()

    # ------------------------------------------------------------- refresh
    def _refresh(self, refit: bool = True):
        sc = self.scan
        if refit:
            sc.refit()
        self.suggestion_um, msg = sc.suggest_next(self.step_spin.value())
        self.sugg_label.setText(
            msg if self.suggestion_um is None else
            f"Next ≈ {self.suggestion_um:.0f} µm "
            f"({self.suggestion_um / self._factor():.4g} {self.unit_combo.currentText()}). {msg}")

        self._fill_table()
        core.draw_knife_edge(self.fig_ke, sc, self.suggestion_um)
        self.canvas_ke.draw_idle()
        core.draw_profile_2d(self.fig_pr, self.scans)
        self.canvas_pr.draw_idle()
        self.results_label.setText(self._results_text())
        self._autosave()

    def _fill_table(self):
        pts = self.scan.points
        self.table.setRowCount(len(pts))
        for r, p in enumerate(pts):
            vals = [str(r + 1), f"{p.position_um:g}", f"{p.power_mw:.5g}",
                    f"{p.power_std_mw:.2g}" if p.n_readings > 1 else "–", str(p.n_readings)]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if p.out_of_order:
                    it.setBackground(QColor(255, 220, 220))
                    it.setToolTip("Out of scan order (backlash risk)")
                self.table.setItem(r, c, it)
        if pts:
            self.table.scrollToBottom()

    def _results_text(self) -> str:
        lines = []
        for axis, sc in self.scans.items():
            f = sc.fit
            if f is None:
                lines.append(f"{axis}: {len(sc.points)} pts  {sc.fit_error or ''}")
                continue
            flag = "" if sc.fit_is_trusted() else "  [provisional]"
            lines.append(
                f"{axis}: 2w = {f.diameter_um/1000:.4f} ± {2*f.w_err_um/1000:.4f} mm   "
                f"x0 = {f.x0_um/1000:.4f} mm   P = {f.total_power_mw:.4g} mW   "
                f"R² = {f.rsquare:.5f}   {'weighted' if f.weighted else 'unweighted'}{flag}")
        wx, wy = core.beam_radii(self.scans)
        if wx and wy:
            lines.append(f"Ellipticity wmin/wmax = {min(wx, wy) / max(wx, wy):.3f}")
        return "\n".join(lines)

    def _autosave(self):
        try:
            self.autosave_dir.mkdir(parents=True, exist_ok=True)
            for axis, sc in self.scans.items():
                if sc.points:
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
