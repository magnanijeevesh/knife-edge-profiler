"""
core.py -- Knife-edge beam profiling core (no Qt dependency).

Model (same as knife_edge_gaussian_fit.m):
    P(x) = pOffset - (p/2) * erf((x - x0) / (w / sqrt(2)))

    w       : 1/e^2 intensity radius
    x0      : beam centre
    p       : signed power transition (|p| = total power)
    pOffset : baseline offset

Units used internally: position in um, power in mW, time in s.

Analysis tools (all work on a fitted Scan):
    clip_widths      10-90 / 16-84 / 5-95 widths with exact Gaussian factors
    gaussian_check   clip-width agreement, residual runs test, excess scatter
    linearized       inverse-erf transform (straight line <=> Gaussian)
    derivative       numerical dP/dx (display only; noisy by nature)
    monte_carlo      uncertainty of w from declared stage/detector errors
    drift model      pull-out reference readings -> per-point correction
    stability_stats  laser noise/drift from a series of unblocked readings
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import curve_fit
from scipy.special import erf, erfinv

FIT_COLOR = (0 / 255, 158 / 255, 115 / 255)  # same green as the MATLAB script
MIN_POINTS = 5  # 4 free parameters -> need at least 5 points for any dof
PLATEAU_W = 1.75  # |x - x0| >= 1.75 w  ->  within 0.1 % of the plateau
SQRT2 = math.sqrt(2.0)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def knife_edge_model(x, p_offset, p, x0, w):
    return p_offset - (p / 2.0) * erf((x - x0) / (w / SQRT2))


def knife_edge_slope(x, p_offset, p, x0, w):
    """dP/dx of the model (a Gaussian line profile)."""
    s = w / SQRT2
    return -(p / 2.0) * (2.0 / math.sqrt(math.pi)) * np.exp(-((x - x0) / s) ** 2) / s


# ----------------------------------------------------------------------------
# Instrument description (stage + detector)
# ----------------------------------------------------------------------------
@dataclass
class Instrument:
    """What the hardware can do and how well. Feeds suggestions and uncertainty."""

    um_per_div: float = 10.0          # micrometer calibration (for 'div' entry)
    stage_step_um: float = 10.0       # smallest movement you can set and read
    position_u_um: float = 2.9        # random std of one position reading
    scale_u_pct: float = 0.0          # calibration uncertainty of um/div (systematic)
    power_resolution_mw: float = 0.001  # last displayed digit of the power meter
    power_noise_pct: float = 0.5      # random reading-to-reading noise (relative)
    power_noise_floor_mw: float = 0.0  # random noise floor (absolute, e.g. dark)
    meter_accuracy_pct: float = 3.0   # absolute calibration: does NOT affect w

    @staticmethod
    def default_position_u(step_um: float) -> float:
        """Reading to the nearest step -> uniform error -> std = step / sqrt(12)."""
        return step_um / math.sqrt(12.0)

    def power_sigma(self, p_mw) -> np.ndarray:
        p = np.abs(np.asarray(p_mw, float))
        return np.sqrt((self.power_noise_pct / 100.0 * p) ** 2
                       + self.power_noise_floor_mw ** 2
                       + self.power_resolution_mw ** 2 / 12.0)

    @classmethod
    def from_dict(cls, d: dict) -> "Instrument":
        known = {k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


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
    time_s: float = math.nan  # when it was recorded (for drift correction)


@dataclass
class RefReading:
    """Unblocked ('knife pulled out') power, used to track laser drift."""
    time_s: float
    power_mw: float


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
    def params(self):
        return self.p_offset_mw, self.p_mw, self.x0_um, self.w_um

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
    refs: list[RefReading] = field(default_factory=list)
    drift_correct: bool = True
    fit: FitResult | None = None
    fit_error: str = ""
    mc: dict | None = None  # last Monte Carlo result (cleared on refit)

    # -- editing ---------------------------------------------------------
    def add_point(self, position_um: float, readings_mw: list[float],
                  t: float | None = None) -> Point:
        arr = _readings(readings_mw)
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        pt = Point(position_um=float(position_um), power_mw=float(arr.mean()),
                   power_std_mw=std, n_readings=int(arr.size),
                   time_s=time.time() if t is None else float(t))
        pt.out_of_order = self._breaks_direction(pt.position_um)
        self.points.append(pt)
        return pt

    def add_ref(self, readings_mw: list[float], t: float | None = None) -> RefReading:
        arr = _readings(readings_mw)
        ref = RefReading(time_s=time.time() if t is None else float(t),
                         power_mw=float(arr.mean()))
        self.refs.append(ref)
        return ref

    def remove_point(self, index: int) -> None:
        del self.points[index]
        self._reflag()

    def clear(self) -> None:
        self.points.clear()
        self.refs.clear()
        self.fit = None
        self.fit_error = ""
        self.mc = None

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

    # -- drift -----------------------------------------------------------
    def drift_info(self) -> dict:
        """Linear laser-power trend from reference readings.

        Returns {"usable": bool, "reason": str, "slope_pct_per_min": float,
                 "change_pct": float, "n_refs": int}.
        """
        info = {"usable": False, "reason": "", "n_refs": len(self.refs),
                "slope_pct_per_min": math.nan, "change_pct": math.nan}
        refs = [r for r in self.refs if math.isfinite(r.time_s)]
        if len(refs) < 2:
            info["reason"] = (f"{len(refs)} reference reading(s); need 2 "
                              "(knife pulled out at start and end).")
            return info
        t = np.array([r.time_s for r in refs])
        p = np.array([r.power_mw for r in refs])
        if np.ptp(t) <= 0:
            info["reason"] = "Reference readings have identical times."
            return info
        b, a = np.polyfit(t, p, 1)  # p = a + b t
        p_start = a + b * t.min()
        info["slope_pct_per_min"] = 100.0 * b * 60.0 / p_start
        info["change_pct"] = 100.0 * b * np.ptp(t) / p_start
        if not all(math.isfinite(pt.time_s) for pt in self.points):
            info["reason"] = "Some points have no timestamp (imported without Time_s)."
            return info
        info.update(usable=True, a=float(a), b=float(b), t_ref=float(t.min()))
        return info

    def drift_factors(self) -> np.ndarray | None:
        """Per-point multiplicative correction P_ref(t_start) / P_ref(t)."""
        info = self.drift_info()
        if not (self.drift_correct and info["usable"]):
            return None
        a, b, t0 = info["a"], info["b"], info["t_ref"]
        t = np.array([p.time_s for p in self.points])
        return (a + b * t0) / (a + b * t)

    # -- arrays ----------------------------------------------------------
    def arrays(self, corrected: bool = True):
        x = np.array([p.position_um for p in self.points], dtype=float)
        y = np.array([p.power_mw for p in self.points], dtype=float)
        s = np.array([p.power_std_mw for p in self.points], dtype=float)
        if corrected:
            f = self.drift_factors()
            if f is not None:
                y, s = y * f, s * f
        return x, y, s

    # -- fitting ---------------------------------------------------------
    def refit(self) -> FitResult | None:
        self.fit, self.fit_error = fit_knife_edge(*self.arrays())
        self.mc = None
        return self.fit

    # -- guidance for a manual stage ------------------------------------
    def suggest_next(self, default_step_um: float,
                     resolution_um: float = 0.0) -> tuple[float | None, str]:
        """Next position to move to, honouring one-direction scanning.

        Before the edge is bracketed: last + default step.
        In the transition (|x - x0| < 1.75 w): step w/8 (never below the
        stage resolution). Positions are rounded to the stage resolution.
        """
        if not self.points:
            return None, "Enter the first point."
        sign = 1.0 if self.meta.direction == "increasing" else -1.0
        last = self.points[-1].position_um
        f = self.fit

        if not self.fit_is_trusted():
            msg = ("Collecting points (no fit yet)." if f is None else
                   "Edge not bracketed yet: fit is provisional, keep default step.")
            return _round_step(last, sign, default_step_um, resolution_um), msg

        w, x0 = f.w_um, f.x0_um
        x, _, _ = self.arrays()
        edge = PLATEAU_W * w
        before = np.any(sign * (x - x0) <= -edge)
        after = np.any(sign * (x - x0) >= edge)
        if before and after and sign * (last - x0) >= edge:
            return None, "Scan complete: both plateaus sampled (beyond x0 ± 1.75w)."

        in_edge = abs(last - x0) < edge
        step = min(default_step_um, max(w / 8.0, 1.0)) if in_edge else default_step_um
        step = max(step, resolution_um)
        coarse = resolution_um > 0 and resolution_um > w / 4.0
        note = "" if before else "  (first plateau not sampled: start further back next time)"
        if coarse:
            note += "  ⚠ stage step > w/4: transition will be under-sampled."
        return (_round_step(last, sign, step, resolution_um),
                f"{'Transition' if in_edge else 'Plateau'}: step {step:.0f} µm.{note}")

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


def _readings(readings_mw) -> np.ndarray:
    arr = np.asarray(readings_mw, dtype=float).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Power readings must be finite numbers.")
    return arr


def _round_step(last: float, sign: float, step: float, res: float) -> float:
    nxt = last + sign * step
    if res > 0:
        nxt = round(nxt / res) * res
        if sign * (nxt - last) < 0.5 * res:  # rounding must not stall the scan
            nxt = last + sign * res
    return nxt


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


def fit_knife_edge(x, y, sigma=None, p0=None) -> tuple[FitResult | None, str]:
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

    p0 = initial_guess(x, y) if p0 is None else list(p0)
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
# 1. Clip-level widths
# ----------------------------------------------------------------------------
# (label, lower transmitted fraction, upper transmitted fraction)
CLIP_LEVELS = (("10–90", 0.10, 0.90),
               ("16–84", 0.158655, 0.841345),  # = +-1 sigma -> exactly 1.00 w
               ("5–95", 0.05, 0.95))


def clip_factor(lo: float, hi: float) -> float:
    """For a Gaussian, x(hi) - x(lo) = factor * w."""
    return float((erfinv(2 * hi - 1) - erfinv(2 * lo - 1)) / SQRT2)


def transmitted_fraction(scan: Scan) -> tuple[np.ndarray, np.ndarray] | None:
    """Data normalised to 0 (blocked) .. 1 (open) using the fitted plateaus."""
    f = scan.fit
    if f is None:
        return None
    x, y, _ = scan.arrays()
    lo_level = f.p_offset_mw - abs(f.p_mw) / 2.0
    frac = (y - lo_level) / abs(f.p_mw)
    order = np.argsort(x)
    return x[order], frac[order]


def _crossing(x: np.ndarray, frac: np.ndarray, level: float) -> float | None:
    """Mean x where the (sorted) data cross `level`, by linear interpolation."""
    d = frac - level
    xs = []
    for i in range(len(x) - 1):
        if d[i] == 0:
            xs.append(x[i])
        elif d[i] * d[i + 1] < 0:
            xs.append(x[i] + (x[i + 1] - x[i]) * d[i] / (d[i] - d[i + 1]))
    return float(np.mean(xs)) if xs else None


def clip_widths(scan: Scan) -> dict:
    """{label: {"w_um", "dx_um", "factor", "n_crossings_ok"} or None}."""
    tf = transmitted_fraction(scan)
    out: dict = {}
    for label, lo, hi in CLIP_LEVELS:
        if tf is None:
            out[label] = None
            continue
        x, frac = tf
        xa, xb = _crossing(x, frac, lo), _crossing(x, frac, hi)
        if xa is None or xb is None:
            out[label] = None  # data do not reach this level
            continue
        k = clip_factor(lo, hi)
        dx = abs(xb - xa)
        out[label] = {"w_um": dx / k, "dx_um": dx, "factor": k}
    return out


# ----------------------------------------------------------------------------
# 2. Gaussian check
# ----------------------------------------------------------------------------
def runs_test(resid: np.ndarray) -> dict:
    """Wald-Wolfowitz runs test on residual signs (in scan order of x).

    Too few runs (z << 0) means residuals are structured (wave / trend).
    """
    s = np.sign(resid[resid != 0])
    n1, n2 = int(np.sum(s > 0)), int(np.sum(s < 0))
    n = n1 + n2
    if n1 < 2 or n2 < 2:
        return {"runs": None, "expected": None, "z": None}
    runs = 1 + int(np.sum(s[1:] != s[:-1]))
    mu = 2.0 * n1 * n2 / n + 1.0
    var = (mu - 1.0) * (mu - 2.0) / (n - 1.0)
    z = (runs - mu) / math.sqrt(var) if var > 0 else 0.0
    return {"runs": runs, "expected": mu, "z": z}


def gaussian_check(scan: Scan, inst: Instrument | None = None,
                   clip: dict | None = None) -> dict:
    """Is this scan consistent with a Gaussian beam and the declared noise?

    Returns {"verdict": "ok"|"warn"|"n/a", "messages": [...], details...}.
    """
    f = scan.fit
    if f is None:
        return {"verdict": "n/a", "messages": ["No fit yet."]}
    inst = inst or Instrument()
    clip = clip if clip is not None else clip_widths(scan)
    msgs, warn = [], False

    # (a) clip widths agree with the fit?
    rel = {k: v["w_um"] / f.w_um - 1.0 for k, v in clip.items() if v}
    u_rel = f.w_err_um / f.w_um if math.isfinite(f.w_err_um) else 0.0
    tol = max(0.03, 3.0 * u_rel)
    if rel:
        worst = max(rel, key=lambda k: abs(rel[k]))
        if abs(rel[worst]) > tol:
            warn = True
            msgs.append(f"Clip widths disagree with the fit ({worst}: "
                        f"{100*rel[worst]:+.1f} %, limit ±{100*tol:.1f} %): "
                        "profile not Gaussian, or offset/plateaus poorly sampled.")
        else:
            msgs.append(f"Clip widths agree with the fit within ±{100*tol:.1f} %.")
    else:
        msgs.append("Data do not reach the 10/90 % levels: clip check skipped.")

    # (b) residual structure (runs test, in order of position)
    x, y, _ = scan.arrays()
    order = np.argsort(x)
    resid = (y - knife_edge_model(x, *f.params))[order]
    rt = runs_test(resid)
    if rt["z"] is not None and len(resid) >= 10:
        if rt["z"] < -2.5:
            warn = True
            msgs.append(f"Residuals are structured: {rt['runs']} sign runs vs "
                        f"{rt['expected']:.0f} expected (z = {rt['z']:.1f}). "
                        "Typical causes: laser drift, non-Gaussian wings, stage non-linearity.")
        else:
            msgs.append(f"Residuals look random (runs z = {rt['z']:.1f}).")

    # (c) scatter compared with what the detector should give
    expected = float(np.sqrt(np.mean(inst.power_sigma(y) ** 2)))
    ratio = f.rmse_mw / expected if expected > 0 else math.nan
    if math.isfinite(ratio):
        if ratio > 2.0:
            warn = True
            msgs.append(f"Residual RMS is {ratio:.1f}× the declared detector noise: "
                        "an error source is missing (drift, beam shape, or noise set too low).")
        elif ratio < 0.3:
            msgs.append(f"Residual RMS is only {ratio:.2f}× the declared detector noise: "
                        "your noise setting may be too pessimistic.")
        else:
            msgs.append(f"Residual RMS ≈ {ratio:.1f}× declared detector noise (consistent).")

    return {"verdict": "warn" if warn else "ok", "messages": msgs,
            "clip_rel": rel, "tolerance": tol, "runs": rt, "noise_ratio": ratio}


# ----------------------------------------------------------------------------
# 3. Linearized (inverse-erf) view and 4. derivative
# ----------------------------------------------------------------------------
def linearized(scan: Scan, clip: float = 0.97):
    """u = erfinv((pOffset - P)/(p/2)) = (x - x0)/(w/sqrt2): straight line if Gaussian.

    Returns (x, u) for points with |argument| < clip (tails are too noisy).
    """
    f = scan.fit
    if f is None:
        return None
    x, y, _ = scan.arrays()
    arg = (f.p_offset_mw - y) / (f.p_mw / 2.0)
    m = np.abs(arg) < clip
    return x[m], erfinv(arg[m])


def derivative(scan: Scan):
    """Numerical -dP/dx (sign chosen so the profile peak is positive).

    Display only: differentiation amplifies noise (sigma' ~ sqrt2 sigma / step).
    """
    if len(scan.points) < 3:
        return None
    x, y, _ = scan.arrays()
    order = np.argsort(x)
    x, y = x[order], y[order]
    keep = np.concatenate([[True], np.diff(x) > 0])  # drop duplicate positions
    x, y = x[keep], y[keep]
    if x.size < 3:
        return None
    d = np.gradient(y, x)
    sign = -np.sign(scan.fit.p_mw) if scan.fit else (1.0 if y[-1] >= y[0] else -1.0)
    return x, sign * d


# ----------------------------------------------------------------------------
# 5. Monte Carlo uncertainty
# ----------------------------------------------------------------------------
def monte_carlo(scan: Scan, inst: Instrument, n: int = 200, seed: int = 0) -> dict | None:
    """Uncertainty of w from the declared stage and detector errors.

    Simulates the measurement n times with the fitted beam as 'truth':
      position : each reading off by N(0, position_u_um)
      power    : each reading off by N(0, power_sigma(P))
    and refits. Returns std (= standard uncertainty) and bias for each source
    alone and combined, plus the systematic scale term and a combined u(w).
    """
    f = scan.fit
    if f is None:
        return None
    rng = np.random.default_rng(seed)
    x, _, _ = scan.arrays()
    truth = f.params
    y_true = knife_edge_model(x, *truth)
    sig_p = inst.power_sigma(y_true)

    def run(pos: bool, pwr: bool):
        ws = []
        for _ in range(n):
            xx = x + rng.normal(0, inst.position_u_um, x.size) if pos else x
            yy = knife_edge_model(xx, *truth)
            if pwr:
                yy = yy + rng.normal(0, 1, x.size) * sig_p
            r, _ = fit_knife_edge(x, yy, p0=truth)
            if r is not None:
                ws.append(r.w_um)
        ws = np.asarray(ws)
        if ws.size < max(10, n // 2):
            return {"std_um": math.nan, "bias_um": math.nan, "n_ok": int(ws.size)}
        return {"std_um": float(ws.std(ddof=1)), "bias_um": float(ws.mean() - f.w_um),
                "n_ok": int(ws.size)}

    res = {"n": n,
           "position": run(True, False) if inst.position_u_um > 0 else
           {"std_um": 0.0, "bias_um": 0.0, "n_ok": n},
           "power": run(False, True),
           "combined": run(True, True)}
    u_scale = f.w_um * inst.scale_u_pct / 100.0
    u_mc = res["combined"]["std_um"]
    u_fit = f.w_err_um if math.isfinite(f.w_err_um) else 0.0
    # Use the larger of (what the declared errors predict) and (what the data
    # actually scatter): under-declared noise must not shrink the error bar.
    u_random = max(u_mc, u_fit) if math.isfinite(u_mc) else u_fit
    res.update(scale_um=u_scale, fit_um=u_fit, random_um=u_random,
               total_um=math.hypot(u_random, u_scale),
               dominant=_dominant(res["position"]["std_um"], res["power"]["std_um"],
                                  u_scale, u_fit, u_mc))
    return res


def _dominant(pos, pwr, scale, fit, mc) -> str:
    terms = {"stage position reading": pos, "power reading noise": pwr,
             "micrometer calibration": scale}
    terms = {k: v for k, v in terms.items() if math.isfinite(v)}
    if math.isfinite(mc) and fit > 1.5 * mc:
        return ("data scatter larger than declared errors (drift, beam shape, "
                "or noise settings too low)")
    return max(terms, key=terms.get) if terms else "unknown"


# ----------------------------------------------------------------------------
# 7. Laser stability from a series of unblocked readings
# ----------------------------------------------------------------------------
def stability_stats(readings_mw, interval_s: float = 1.0) -> dict:
    """Noise (detrended std) and drift (linear slope) of the laser power."""
    p = _readings(readings_mw)
    if p.size < 3:
        raise ValueError("Enter at least 3 readings.")
    t = np.arange(p.size) * float(interval_s)
    b, a = np.polyfit(t, p, 1)
    detr = p - (a + b * t)
    mean = float(p.mean())
    return {"n": int(p.size), "duration_s": float(t[-1]), "mean_mw": mean,
            "std_mw": float(p.std(ddof=1)),
            "noise_pct": float(100.0 * detr.std(ddof=2) / mean) if p.size > 2 else math.nan,
            "drift_pct_per_min": float(100.0 * b * 60.0 / mean)}


# ----------------------------------------------------------------------------
# CSV I/O  (compatible with the MATLAB script: Position [um], Power [mW])
# ----------------------------------------------------------------------------
def refs_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(f"{p.stem}_refs.csv")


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
            t = _optional_float(row, cols, "Time_s")
            scan.points.append(Point(pos, pwr, std or 0.0, int(n) if n else 1,
                                     time_s=t if t is not None else math.nan))

    rp = refs_path(path)
    if rp.exists():
        with open(rp, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                try:
                    scan.refs.append(RefReading(float(row["Time_s"]), float(row["Power"])))
                except (KeyError, TypeError, ValueError):
                    continue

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


def _time_origin(scan: Scan) -> float:
    ts = [p.time_s for p in scan.points] + [r.time_s for r in scan.refs]
    ts = [t for t in ts if math.isfinite(t)]
    return min(ts) if ts else 0.0


def save_csv(scan: Scan, path: str | Path) -> None:
    """Position,Power (MATLAB-compatible) + PowerStd,N,Time_s; refs to *_refs.csv."""
    t0 = _time_origin(scan)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Position", "Power", "PowerStd", "N", "Time_s"])
        for p in scan.points:
            t = f"{p.time_s - t0:.2f}" if math.isfinite(p.time_s) else ""
            wr.writerow([f"{p.position_um:g}", f"{p.power_mw:.6g}",
                         f"{p.power_std_mw:.6g}", p.n_readings, t])
    rp = refs_path(path)
    if scan.refs:
        with open(rp, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["Time_s", "Power"])
            for r in scan.refs:
                wr.writerow([f"{r.time_s - t0:.2f}", f"{r.power_mw:.6g}"])
    elif rp.exists():
        rp.unlink()


# ----------------------------------------------------------------------------
# Results export (JSON for the bench app, MAT for MATLAB)
# ----------------------------------------------------------------------------
def analyse(scan: Scan, inst: Instrument) -> dict:
    """Everything derived from one fitted scan (no Monte Carlo: that is on demand)."""
    clip = clip_widths(scan)
    return {"clip_widths": clip, "gaussian_check": gaussian_check(scan, inst, clip),
            "drift": {k: v for k, v in scan.drift_info().items()
                      if k in ("usable", "reason", "n_refs", "slope_pct_per_min",
                               "change_pct")},
            "drift_corrected": scan.drift_factors() is not None}


def results_dict(scans: dict[str, Scan], source: str = "",
                 inst: Instrument | None = None) -> dict:
    inst = inst or Instrument()
    out = {"created": datetime.now().isoformat(timespec="seconds"),
           "source": source, "instrument": asdict(inst),
           "units": {"position": "um", "power": "mW", "time": "s",
                     "intensity": "mW/mm^2"}, "scans": {}}
    for axis, sc in scans.items():
        if not sc.points:
            continue
        x_raw, y_raw, s = sc.arrays(corrected=False)
        _, y_cor, _ = sc.arrays()
        t0 = _time_origin(sc)
        entry = {
            "meta": asdict(sc.meta),
            "data": {"position_um": x_raw.tolist(), "power_mw": y_raw.tolist(),
                     "power_corrected_mw": y_cor.tolist(),
                     "power_std_mw": s.tolist(),
                     "n_readings": [p.n_readings for p in sc.points],
                     "time_s": [p.time_s - t0 for p in sc.points]},
            "refs": [{"time_s": r.time_s - t0, "power_mw": r.power_mw} for r in sc.refs],
            "fit": sc.fit.to_dict() if sc.fit else None,
            "fit_error": sc.fit_error,
            "monte_carlo": sc.mc,
        }
        if sc.fit:
            entry["analysis"] = analyse(sc, inst)
        out["scans"][axis] = entry
    wx, wy = beam_radii(scans)
    out["beam"] = {"wx_um": wx, "wy_um": wy,
                   "circular_assumed": (wx is None) != (wy is None),
                   "ellipticity": (min(wx, wy) / max(wx, wy)) if wx and wy else None}
    return out


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_results_json(scans, path, source="", inst=None):
    Path(path).write_text(json.dumps(_json_safe(results_dict(scans, source, inst)), indent=2))


def save_results_mat(scans, path, source="", inst=None):
    from scipy.io import savemat

    def key(k: str) -> str:  # MATLAB field names: letters, digits, _ ; start with a letter
        k = "".join(c if c.isascii() and c.isalnum() else "_" for c in str(k))
        return k if k[:1].isalpha() else f"w{k}"  # "10–90" -> "w10_90"

    def clean(o):  # savemat dislikes None
        if isinstance(o, dict):
            return {key(k): clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        return np.nan if o is None else o

    savemat(str(path), {"results": clean(_json_safe(results_dict(scans, source, inst)))},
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


def _empty(fig: Figure, text: str):
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color="0.5", transform=ax.transAxes)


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
    corrected = scan.drift_factors() is not None
    if x.size:
        if corrected and not publication:
            _, y_raw, _ = scan.arrays(corrected=False)
            ax.scatter(xm, y_raw, s=12, color="0.75", zorder=1, label="Raw (before drift corr.)")
        ok = np.array([not p.out_of_order for p in scan.points])
        if np.any(s > 0):
            ax.errorbar(xm, y, yerr=s, fmt="none", ecolor="0.4", elinewidth=1, capsize=2)
        ax.scatter(xm[ok], y[ok], s=55 if publication else 30, facecolor="white",
                   edgecolor="black", linewidth=1.2, zorder=3,
                   label="Experiment" + (" (drift-corrected)" if corrected else ""))
        if np.any(~ok):
            ax.scatter(xm[~ok], y[~ok], s=40, facecolor="white", edgecolor="tab:red",
                       linewidth=1.4, zorder=3, label="Out of scan order")

    f = scan.fit
    if f is not None:
        xf = np.linspace(x.min(), x.max(), 800)
        ax.plot(xf / 1000.0, knife_edge_model(xf, *f.params),
                color=FIT_COLOR, lw=2.2, label="Gaussian fit", zorder=2)
        ax.axvline(f.x0_um / 1000.0, color="0.6", ls=":", lw=1)
        ax.axvspan((f.x0_um - f.w_um) / 1000.0, (f.x0_um + f.w_um) / 1000.0,
                   color=FIT_COLOR, alpha=0.07, lw=0)
        u = scan.mc["total_um"] if scan.mc else f.w_err_um
        txt = (rf"$2w = {f.diameter_um/1000:.3f}\ \mathrm{{mm}}$"
               if publication else
               f"2w = {f.diameter_um/1000:.4f} ± {2*u/1000:.4f} mm"
               f"{' (MC)' if scan.mc else ''}\n"
               f"x0 = {f.x0_um/1000:.4f} mm   R² = {f.rsquare:.5f}")
        ax.text(0.97, 0.95, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=fs + (4 if publication else 0))
        if axr is not None:
            resid = y - knife_edge_model(x, *f.params)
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


def draw_linearized(fig: Figure, scan: Scan) -> None:
    fig.clear()
    lin = linearized(scan)
    if lin is None or lin[0].size < 2:
        _empty(fig, "Needs a fit with points inside the transition.")
        return
    x, u = lin
    f = scan.fit
    ax = fig.add_subplot(111)
    ax.plot(x / 1000.0, u, "o", ms=5, mfc="white", mec="black", label="Data")
    xl = np.linspace(x.min(), x.max(), 50)
    ax.plot(xl / 1000.0, (xl - f.x0_um) / (f.w_um / SQRT2), color=FIT_COLOR, lw=2,
            label="Gaussian (slope √2/w)")
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_xlabel("Knife-edge position (mm)")
    ax.set_ylabel("erf⁻¹(normalised power)")
    ax.set_title("Straight line ⇔ Gaussian.  S-shape: non-Gaussian wings.  "
                 "Bend at one end: drift or offset.", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax, 10)


def draw_derivative(fig: Figure, scan: Scan) -> None:
    fig.clear()
    d = derivative(scan)
    if d is None:
        _empty(fig, "Needs at least 3 points.")
        return
    x, dy = d
    ax = fig.add_subplot(111)
    ax.plot(x / 1000.0, dy * 1000.0, "o-", ms=4, color="0.3", lw=0.8, mfc="white",
            label="−dP/dx of data")
    f = scan.fit
    if f is not None:
        xf = np.linspace(x.min(), x.max(), 600)
        g = -np.sign(f.p_mw) * knife_edge_slope(xf, *f.params)
        ax.plot(xf / 1000.0, g * 1000.0, color=FIT_COLOR, lw=2, label="Gaussian from fit")
    ax.set_xlabel("Knife-edge position (mm)")
    ax.set_ylabel("Line profile (µW/µm)")
    ax.set_title("Display only: differentiating amplifies noise. "
                 "The width comes from the erf fit.", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    _style_axes(ax, 10)


def draw_profile_2d(fig: Figure, scans: dict[str, Scan], publication: bool = False) -> None:
    """3D Gaussian reconstruction (a model drawing, not a measured image)."""
    fig.clear()
    wx, wy = beam_radii(scans)
    if wx is None and wy is None:
        _empty(fig, "Fit an X and/or Y scan to see the reconstructed profile.")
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
    ax.set_title(f"Reconstruction from fitted widths (not a measured image)\n{label}, "
                 f"I$_{{max}}$ = {i0:.3g} mW mm$^{{-2}}$, P = {p_tot:.3g} mW", fontsize=fs)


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
