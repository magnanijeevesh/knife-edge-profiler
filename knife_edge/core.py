"""
core.py -- Knife-edge beam profiling core (no Qt dependency).

Model (same as knife_edge_gaussian_fit.m):
    P(x) = pOffset - (p/2) * erf((x - x0) / (w / sqrt(2)))

    w       : 1/e^2 intensity radius
    x0      : beam centre
    p       : signed power transition (|p| = total power)
    pOffset : baseline offset

Units used internally: position in um, power in mW.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf

import matplotlib
from matplotlib.figure import Figure

FIT_COLOR = (0 / 255, 158 / 255, 115 / 255)  # same green as the MATLAB script
MIN_POINTS = 5  # 4 free parameters -> need at least 5 points for any dof
PLATEAU_W = 1.75  # |x - x0| >= 1.75 w  ->  within 0.1 % of the plateau


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def knife_edge_model(x, p_offset, p, x0, w):
    return p_offset - (p / 2.0) * erf((x - x0) / (w / math.sqrt(2.0)))


# ----------------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------------
@dataclass
class Point:
    position_um: float
    power_mw: float
    power_std_mw: float = 0.0  # std of repeated readings (0 if single reading)
    n_readings: int = 1
    out_of_order: bool = False  # flagged if it breaks the one-direction rule


@dataclass
class FitResult:
    p_offset_mw: float
    p_mw: float
    x0_um: float
    w_um: float
    x0_err_um: float
    w_err_um: float
    total_power_mw: float
    rsquare: float
    adj_rsquare: float
    rmse_mw: float
    dof: int
    weighted: bool

    @property
    def diameter_um(self) -> float:
        return 2.0 * self.w_um

    @property
    def peak_intensity_mw_per_mm2(self) -> float:
        w_mm = self.w_um / 1000.0
        return 2.0 * self.total_power_mw / (math.pi * w_mm ** 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["diameter_um"] = self.diameter_um
        d["peak_intensity_mw_per_mm2"] = self.peak_intensity_mw_per_mm2
        return d


@dataclass
class ScanMeta:
    axis: str = "X"  # "X" or "Y"
    z_mm: float = 0.0  # position along the beam
    wavelength_nm: float = 532.0
    laser: str = ""
    optic: str = ""  # e.g. objective / lens in front of the knife
    direction: str = "increasing"  # scan direction for backlash control
    notes: str = ""


@dataclass
class Scan:
    meta: ScanMeta = field(default_factory=ScanMeta)
    points: list[Point] = field(default_factory=list)
    fit: FitResult | None = None
    fit_error: str = ""

    # -- editing ---------------------------------------------------------
    def add_point(self, position_um: float, readings_mw: list[float]) -> Point:
        arr = np.asarray(readings_mw, dtype=float)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("Power readings must be finite numbers.")
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        pt = Point(position_um=float(position_um), power_mw=float(arr.mean()),
                   power_std_mw=std, n_readings=int(arr.size))
        pt.out_of_order = self._breaks_direction(pt.position_um)
        self.points.append(pt)
        return pt

    def remove_point(self, index: int) -> None:
        del self.points[index]
        self._reflag()

    def clear(self) -> None:
        self.points.clear()
        self.fit = None
        self.fit_error = ""

    def _breaks_direction(self, pos: float) -> bool:
        if not self.points:
            return False
        last = self.points[-1].position_um
        if self.meta.direction == "increasing":
            return pos <= last
        return pos >= last

    def _reflag(self) -> None:
        pts, self.points = self.points, []
        for p in pts:
            p.out_of_order = self._breaks_direction(p.position_um)
            self.points.append(p)

    # -- arrays ----------------------------------------------------------
    def arrays(self):
        x = np.array([p.position_um for p in self.points], dtype=float)
        y = np.array([p.power_mw for p in self.points], dtype=float)
        s = np.array([p.power_std_mw for p in self.points], dtype=float)
        return x, y, s

    # -- fitting ---------------------------------------------------------
    def refit(self) -> FitResult | None:
        self.fit, self.fit_error = fit_knife_edge(*self.arrays())
        return self.fit

    # -- guidance for a manual stage ------------------------------------
    def suggest_next(self, default_step_um: float) -> tuple[float | None, str]:
        """Next position to move to, honouring one-direction scanning.

        Before a fit exists: last + default step.
        With a fit: fine steps (w/5) within +-2w of x0, coarse (w/2) outside,
        and report when both plateaus have been reached.
        """
        if not self.points:
            return None, "Enter the first point."
        sign = 1.0 if self.meta.direction == "increasing" else -1.0
        last = self.points[-1].position_um
        f = self.fit
        if not self.fit_is_trusted():
            msg = ("Collecting points (no fit yet)." if f is None else
                   "Edge not bracketed yet: fit is provisional, keep default step.")
            return last + sign * default_step_um, msg

        w, x0 = f.w_um, f.x0_um
        x, _, _ = self.arrays()
        edge = PLATEAU_W * w
        before = np.any(sign * (x - x0) <= -edge)
        after = np.any(sign * (x - x0) >= edge)
        if before and after and sign * (last - x0) >= edge:
            return None, "Scan complete: both plateaus sampled (beyond x0 ± 1.75w)."

        in_edge = abs(last - x0) < edge
        step = min(default_step_um, max(w / 8.0, 1.0)) if in_edge else default_step_um
        note = "" if before else "  (first plateau not sampled: start further back next time)"
        return last + sign * step, (f"{'Transition' if in_edge else 'Plateau'}: "
                                    f"step {step:.0f} µm.{note}")

    def fit_is_trusted(self) -> bool:
        """Fit counts as reliable once the transition is bracketed by data."""
        f = self.fit
        if f is None:
            return False
        x, y, _ = self.arrays()
        swing = np.ptp(y)
        return (x.min() < f.x0_um < x.max()          # centre lies inside the data
                and swing >= 0.5 * np.max(np.abs(y))  # a real edge, not plateau noise
                and swing >= 0.5 * f.total_power_mw   # at least half the edge observed
                and f.w_err_um < 0.25 * f.w_um)


# ----------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------
def initial_guess(x: np.ndarray, y: np.ndarray):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    pmin, pmax = ys.min(), ys.max()
    prange = pmax - pmin
    p_guess = -prange if ys[-1] >= ys[0] else prange
    p_offset = (pmax + pmin) / 2.0
    x0 = xs[np.argmin(np.abs(ys - p_offset))]
    w = max(np.ptp(xs) / 4.0, 1e-6)
    return [p_offset, p_guess, x0, w]


def fit_knife_edge(x, y, sigma=None) -> tuple[FitResult | None, str]:
    """Returns (FitResult, "") or (None, reason)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if sigma is not None:
        sigma = np.asarray(sigma, float)[ok]

    if x.size < MIN_POINTS:
        return None, f"Need at least {MIN_POINTS} points (have {x.size})."
    if np.ptp(y) <= 0:
        return None, "Power does not change across the scan."

    # Weight only if every point has a real std estimate.
    weighted = sigma is not None and np.all(sigma > 0)
    s = sigma if weighted else None

    p0 = initial_guess(x, y)
    bounds = ([-np.inf, -np.inf, -np.inf, 1e-9], [np.inf, np.inf, np.inf, np.inf])
    try:
        popt, pcov = curve_fit(knife_edge_model, x, y, p0=p0, sigma=s,
                               absolute_sigma=False, bounds=bounds, maxfev=20000)
    except Exception as exc:  # noqa: BLE001
        return None, f"Fit failed: {exc}"

    resid = y - knife_edge_model(x, *popt)
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    n, k = x.size, 4
    dof = n - k
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    adj = 1.0 - (1.0 - r2) * (n - 1) / dof if dof > 0 else float("nan")
    rmse = math.sqrt(sse / dof) if dof > 0 else float("nan")
    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else [np.nan] * 4

    return FitResult(
        p_offset_mw=float(popt[0]), p_mw=float(popt[1]),
        x0_um=float(popt[2]), w_um=float(popt[3]),
        x0_err_um=float(perr[2]), w_err_um=float(perr[3]),
        total_power_mw=float(abs(popt[1])),
        rsquare=r2, adj_rsquare=adj, rmse_mw=rmse, dof=dof, weighted=bool(weighted),
    ), ""


# ----------------------------------------------------------------------------
# CSV I/O  (compatible with the MATLAB script: Position [um], Power [mW])
# ----------------------------------------------------------------------------
def load_csv(path: str | Path, meta: ScanMeta | None = None) -> Scan:
    scan = Scan(meta=meta or ScanMeta())
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip(): c for c in (reader.fieldnames or [])}
        if "Position" not in cols or "Power" not in cols:
            raise ValueError(
                'CSV must contain "Position" and "Power" columns. '
                f"Found: {', '.join(cols) or 'none'}")
        for row in reader:
            try:
                pos = float(row[cols["Position"]])
                pwr = float(row[cols["Power"]])
            except (TypeError, ValueError):
                continue  # skip blank / malformed rows like the MATLAB isfinite filter
            if not (math.isfinite(pos) and math.isfinite(pwr)):
                continue
            std = _optional_float(row, cols, "PowerStd")
            n = _optional_float(row, cols, "N")
            pt = Point(pos, pwr, std or 0.0, int(n) if n else 1)
            scan.points.append(pt)

    # Imported files may have been taken in either direction; infer it.
    if len(scan.points) >= 2:
        first, last = scan.points[0].position_um, scan.points[-1].position_um
        scan.meta.direction = "increasing" if last >= first else "decreasing"
    scan._reflag()
    return scan


def _optional_float(row, cols, name):
    if name not in cols:
        return None
    try:
        v = float(row[cols[name]])
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def save_csv(scan: Scan, path: str | Path) -> None:
    """Writes Position,Power (MATLAB-compatible) plus PowerStd,N."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Position", "Power", "PowerStd", "N"])
        for p in scan.points:
            wr.writerow([f"{p.position_um:g}", f"{p.power_mw:.6g}",
                         f"{p.power_std_mw:.6g}", p.n_readings])


# ----------------------------------------------------------------------------
# Results export (JSON for the bench app, MAT for MATLAB)
# ----------------------------------------------------------------------------
def results_dict(scans: dict[str, Scan], source: str = "") -> dict:
    out = {"created": datetime.now().isoformat(timespec="seconds"),
           "source": source, "units": {"position": "um", "power": "mW",
                                       "intensity": "mW/mm^2"}, "scans": {}}
    for axis, sc in scans.items():
        if not sc.points:
            continue
        x, y, s = sc.arrays()
        out["scans"][axis] = {
            "meta": asdict(sc.meta),
            "data": {"position_um": x.tolist(), "power_mw": y.tolist(),
                     "power_std_mw": s.tolist(),
                     "n_readings": [p.n_readings for p in sc.points]},
            "fit": sc.fit.to_dict() if sc.fit else None,
            "fit_error": sc.fit_error,
        }
    wx, wy = beam_radii(scans)
    out["beam"] = {"wx_um": wx, "wy_um": wy,
                   "circular_assumed": (wx is None) != (wy is None),
                   "ellipticity": (min(wx, wy) / max(wx, wy)) if wx and wy else None}
    return out


def save_results_json(scans, path, source=""):
    Path(path).write_text(json.dumps(results_dict(scans, source), indent=2))


def save_results_mat(scans, path, source=""):
    from scipy.io import savemat

    def clean(o):  # savemat dislikes None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return np.nan if o is None else o

    savemat(str(path), {"results": clean(results_dict(scans, source))},
            long_field_names=True)


def beam_radii(scans: dict[str, Scan]):
    wx = scans["X"].fit.w_um if "X" in scans and scans["X"].fit else None
    wy = scans["Y"].fit.w_um if "Y" in scans and scans["Y"].fit else None
    return wx, wy


# ----------------------------------------------------------------------------
# Figures (plain matplotlib Figures -> embeddable in Qt or saved headless)
# ----------------------------------------------------------------------------
def _style_axes(ax, fontsize=11):
    ax.tick_params(direction="out", labelsize=fontsize, width=1.2)
    for sp in ax.spines.values():
        sp.set_linewidth(1.2)


def draw_knife_edge(fig: Figure, scan: Scan, suggestion_um: float | None = None,
                    publication: bool = False) -> None:
    fig.clear()
    fs = 16 if publication else 10
    if publication:
        ax = fig.add_subplot(111)
        axr = None
    else:
        gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharex=ax)

    x, y, s = scan.arrays()
    xm = x / 1000.0
    if x.size:
        ok = np.array([not p.out_of_order for p in scan.points])
        if np.any(s > 0):
            ax.errorbar(xm, y, yerr=s, fmt="none", ecolor="0.4", elinewidth=1, capsize=2)
        ax.scatter(xm[ok], y[ok], s=55 if publication else 30, facecolor="white",
                   edgecolor="black", linewidth=1.2, zorder=3, label="Experiment")
        if np.any(~ok):
            ax.scatter(xm[~ok], y[~ok], s=40, facecolor="white", edgecolor="tab:red",
                       linewidth=1.4, zorder=3, label="Out of scan order")

    f = scan.fit
    if f is not None:
        xf = np.linspace(x.min(), x.max(), 800)
        ax.plot(xf / 1000.0, knife_edge_model(xf, f.p_offset_mw, f.p_mw, f.x0_um, f.w_um),
                color=FIT_COLOR, lw=2.2, label="Gaussian fit", zorder=2)
        ax.axvline(f.x0_um / 1000.0, color="0.6", ls=":", lw=1)
        ax.axvspan((f.x0_um - f.w_um) / 1000.0, (f.x0_um + f.w_um) / 1000.0,
                   color=FIT_COLOR, alpha=0.07, lw=0)
        txt = (rf"$2w = {f.diameter_um/1000:.3f}\ \mathrm{{mm}}$"
               if publication else
               f"2w = {f.diameter_um/1000:.4f} ± {2*f.w_err_um/1000:.4f} mm\n"
               f"x0 = {f.x0_um/1000:.4f} mm   R² = {f.rsquare:.5f}")
        ax.text(0.97, 0.95, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=fs + (4 if publication else 0))
        if axr is not None:
            resid = y - knife_edge_model(x, f.p_offset_mw, f.p_mw, f.x0_um, f.w_um)
            axr.axhline(0, color="0.5", lw=1)
            axr.plot(xm, resid * 1000.0, "o", ms=4, mfc="white", mec="black")
            axr.set_ylabel("Resid. (µW)", fontsize=fs)
            _style_axes(axr, fs)
    elif scan.fit_error and x.size:
        ax.text(0.97, 0.95, scan.fit_error, transform=ax.transAxes, ha="right",
                va="top", fontsize=fs, color="0.35")

    if suggestion_um is not None:
        ax.axvline(suggestion_um / 1000.0, color="tab:orange", ls="--", lw=1.4,
                   label=f"Next ≈ {suggestion_um:.0f} µm")

    ax.set_ylabel("Power (mW)", fontsize=fs + 2)
    (axr or ax).set_xlabel("Knife-edge position (mm)", fontsize=fs + 2)
    if axr is not None:
        ax.tick_params(labelbottom=False)
    _style_axes(ax, fs)
    if x.size or suggestion_um is not None:
        ax.legend(loc="lower left" if (f and f.p_mw > 0) else "upper left",
                  frameon=False, fontsize=fs)
    if not x.size:
        ax.text(0.5, 0.5, "No data yet: enter a point or import a CSV",
                transform=ax.transAxes, ha="center", va="center", color="0.5")
    if publication:
        fig.set_layout_engine("constrained")


def draw_profile_2d(fig: Figure, scans: dict[str, Scan], publication: bool = False) -> None:
    """3D Gaussian reconstruction. Elliptical if both X and Y fits exist."""
    fig.clear()
    wx, wy = beam_radii(scans)
    if wx is None and wy is None:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Fit an X and/or Y scan to see the beam profile.",
                ha="center", va="center", color="0.5", transform=ax.transAxes)
        return

    circular = wx is None or wy is None
    wx_mm = (wx or wy) / 1000.0
    wy_mm = (wy or wx) / 1000.0
    fits = [s.fit for s in scans.values() if s.fit]
    p_tot = float(np.mean([f.total_power_mw for f in fits]))
    i0 = 2.0 * p_tot / (math.pi * wx_mm * wy_mm)
    ie2 = i0 * math.exp(-2)

    r = 2.5 * max(wx_mm, wy_mm)
    g = np.linspace(-r, r, 160)
    X, Y = np.meshgrid(g, g)
    Z = i0 * np.exp(-2 * (X ** 2 / wx_mm ** 2 + Y ** 2 / wy_mm ** 2))

    fs = 14 if publication else 9
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, color=FIT_COLOR, alpha=0.35, linewidth=0, antialiased=True)
    ax.plot_wireframe(X, Y, Z, rstride=8, cstride=8, color=FIT_COLOR, linewidth=0.5)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(wx_mm * np.cos(t), wy_mm * np.sin(t), np.full_like(t, ie2), "k--", lw=1.5)
    ax.plot(wx_mm * np.cos(t), wy_mm * np.sin(t), np.zeros_like(t), "k--", lw=1.0)
    ax.plot([0, 0], [0, 0], [0, i0], "k--", lw=1.0)
    ax.scatter([0], [0], [i0], color="white", edgecolor="black", s=30, depthshade=False)
    ax.set_xlabel("x (mm)", fontsize=fs)
    ax.set_ylabel("y (mm)", fontsize=fs)
    ax.set_zlabel("Intensity (mW mm$^{-2}$)", fontsize=fs)
    ax.set_zlim(0, 1.1 * i0)
    ax.view_init(elev=28, azim=45)
    ax.tick_params(labelsize=fs - 1)
    label = (f"Circular assumed: 2w = {2*wx_mm:.3f} mm" if circular else
             f"2wx = {2*wx_mm:.3f} mm, 2wy = {2*wy_mm:.3f} mm")
    ax.set_title(f"{label}\nI$_{{max}}$ = {i0:.3g} mW mm$^{{-2}}$, P = {p_tot:.3g} mW",
                 fontsize=fs)


def export_pdfs(scans: dict[str, Scan], base: str | Path) -> list[Path]:
    """Publication PDFs, named like the MATLAB outputs."""
    base = Path(base)
    out = []
    for axis, sc in scans.items():
        if not sc.fit:
            continue
        fig = Figure(figsize=(7, 6))
        draw_knife_edge(fig, sc, publication=True)
        p = base.with_name(f"{base.name}_{axis}_knifeEdge.pdf")
        fig.savefig(p, bbox_inches="tight")
        out.append(p)
    if any(s.fit for s in scans.values()):
        fig = Figure(figsize=(7, 6))
        draw_profile_2d(fig, scans, publication=True)
        p = base.with_name(f"{base.name}_GaussProfile.pdf")
        fig.savefig(p, bbox_inches="tight")
        out.append(p)
    return out
