"""Tests for the Phase 1 analysis tools. Run: pytest"""
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from knife_edge import core

DATA = Path(__file__).parent / "data" / "20261002_HB_OlympusObj10X_NA0_25.csv"
W_TRUE, X0_TRUE = 1874.0, 3700.0


def synthetic(noise=0.001, step=100, seed=0, profile=None, drift_pct=0.0, dt=20.0):
    """Knife-edge scan of a known beam. drift_pct: linear laser change over the scan."""
    rng = np.random.default_rng(seed)
    s = core.Scan()
    xs = np.arange(0, 7600, step, dtype=float)
    span = dt * len(xs)
    gain = lambda t: 1.0 + drift_pct / 100.0 * t / span  # noqa: E731
    s.add_ref([gain(-dt / 2)], t=-dt / 2)
    for i, x in enumerate(xs):
        t = dt * i
        p = profile(x) if profile else core.knife_edge_model(x, 0.5, 1.0, X0_TRUE, W_TRUE)
        s.add_point(x, [p * gain(t) + rng.normal(0, noise)], t=t)
    s.add_ref([gain(span + dt / 2)], t=span + dt / 2)
    s.refit()
    return s


def two_gaussian_profile(x):
    """Transmitted power of a beam with broad wings (sum of two Gaussians)."""
    return (core.knife_edge_model(x, 0.4, 0.8, X0_TRUE, 1500)
            + core.knife_edge_model(x, 0.1, 0.2, X0_TRUE, 4000))


# --- 1. clip widths -----------------------------------------------------------
def test_clip_factors_are_exact():
    f = {lab: core.clip_factor(lo, hi) for lab, lo, hi in core.CLIP_LEVELS}
    assert f["10–90"] == pytest.approx(1.2816, abs=1e-4)
    assert f["16–84"] == pytest.approx(1.0000, abs=1e-4)
    assert f["5–95"] == pytest.approx(1.6449, abs=1e-4)


def test_clip_widths_match_true_w_for_gaussian():
    s = synthetic(noise=0.0005, step=50)
    for lab, v in core.clip_widths(s).items():
        assert v["w_um"] == pytest.approx(W_TRUE, rel=0.02), lab


# --- 2. Gaussian check ----------------------------------------------------------
def test_gaussian_scan_passes_check():
    s = synthetic(noise=0.001)
    g = core.gaussian_check(s, core.Instrument(power_noise_pct=0.0, power_noise_floor_mw=0.001,
                                               power_resolution_mw=0.0))
    assert g["verdict"] == "ok", g["messages"]


def test_broad_wings_fail_check():
    s = synthetic(noise=0.001, profile=two_gaussian_profile)
    g = core.gaussian_check(s, core.Instrument(power_noise_floor_mw=0.001))
    assert g["verdict"] == "warn"


def test_runs_test_detects_a_wave():
    wave = np.sin(np.linspace(0, 3 * np.pi, 40))
    rnd = np.random.default_rng(3).normal(size=40)
    assert core.runs_test(wave)["z"] < -2.5
    assert core.runs_test(rnd)["z"] > -2.5


# --- 3. linearized / 4. derivative ---------------------------------------------
def test_linearized_is_straight_with_slope_sqrt2_over_w():
    s = synthetic(noise=0.0002)
    x, u = core.linearized(s)
    slope = np.polyfit(x, u, 1)[0]
    assert slope == pytest.approx(math.sqrt(2) / W_TRUE, rel=0.01)  # u = (x - x0)/(w/√2)


def test_derivative_peaks_at_beam_centre():
    s = synthetic(noise=0.0, step=50)
    x, d = core.derivative(s)
    assert x[np.argmax(d)] == pytest.approx(X0_TRUE, abs=60)
    assert np.max(d) > 0


# --- 5. Monte Carlo -------------------------------------------------------------
def test_monte_carlo_scales_with_noise_and_flags_scale_error():
    s = synthetic(noise=0.001)
    lo = core.monte_carlo(s, core.Instrument(position_u_um=1, power_noise_pct=0.1), n=80)
    hi = core.monte_carlo(s, core.Instrument(position_u_um=1, power_noise_pct=1.0), n=80)
    assert hi["power"]["std_um"] > 3 * lo["power"]["std_um"]
    cal = core.monte_carlo(s, core.Instrument(position_u_um=1, power_noise_pct=0.1,
                                              scale_u_pct=2.0), n=40)
    assert cal["scale_um"] == pytest.approx(0.02 * s.fit.w_um)
    assert cal["dominant"] == "micrometer calibration"


def test_position_noise_biases_w_upward():
    s = synthetic(noise=0.0)
    mc = core.monte_carlo(s, core.Instrument(position_u_um=150, power_noise_pct=0.0,
                                             power_resolution_mw=0.0), n=150)
    assert mc["position"]["bias_um"] > 0


def test_reference_scan_flags_its_own_structure():
    s = core.load_csv(DATA)
    s.refit()
    g = core.gaussian_check(s, core.Instrument(power_noise_pct=0.3))
    assert g["verdict"] == "warn"  # wings wider than Gaussian + structured residuals
    clip = core.clip_widths(s)
    assert clip["16–84"]["w_um"] < clip["10–90"]["w_um"] < clip["5–95"]["w_um"]


# --- 6/7. drift and stability ---------------------------------------------------
def test_drift_correction_recovers_w():
    s = synthetic(noise=0.0005, drift_pct=-5.0)
    s.drift_correct = False
    s.refit()
    w_raw = s.fit.w_um
    s.drift_correct = True
    s.refit()
    assert abs(w_raw - W_TRUE) > 15
    assert s.fit.w_um == pytest.approx(W_TRUE, abs=5)
    assert s.drift_info()["change_pct"] == pytest.approx(-5.0, abs=0.5)


def test_drift_needs_two_references():
    s = core.Scan()
    s.add_ref([1.0], t=0)
    assert not s.drift_info()["usable"]
    assert s.drift_factors() is None


def test_stability_separates_noise_from_drift():
    t = np.arange(30)
    p = 1.0 + 0.0005 * t + np.random.default_rng(0).normal(0, 0.002, t.size)
    st = core.stability_stats(p, interval_s=1.0)
    assert st["noise_pct"] == pytest.approx(0.2, rel=0.35)
    assert st["drift_pct_per_min"] == pytest.approx(3.0, rel=0.3)


# --- 9. calibration / stage resolution -------------------------------------------
def test_suggestions_round_to_stage_resolution():
    assert core._round_step(1000, 1, 23, 10) == 1020
    assert core._round_step(1000, 1, 3, 10) == 1010  # never below one step
    assert core._round_step(1000, -1, 250, 10) == 750
    s = synthetic()
    nxt, _ = s.suggest_next(250, resolution_um=10)
    assert nxt is None or nxt % 10 == 0


def test_default_position_uncertainty_is_step_over_sqrt12():
    assert core.Instrument.default_position_u(10) == pytest.approx(2.887, abs=1e-3)


def test_instrument_round_trip():
    i = core.Instrument(um_per_div=5, stage_step_um=2, power_noise_pct=0.7)
    assert core.Instrument.from_dict({**i.__dict__, "junk": 1}) == i


# --- I/O ----------------------------------------------------------------------------
def test_times_and_refs_survive_csv_round_trip(tmp_path):
    s = synthetic(drift_pct=-3)
    p = tmp_path / "scan.csv"
    core.save_csv(s, p)
    assert core.refs_path(p).exists()
    r = core.load_csv(p)
    r.refit()
    assert len(r.refs) == 2
    assert r.fit.w_um == pytest.approx(s.fit.w_um, abs=0.5)


def test_mat_export_has_valid_field_names(tmp_path):
    s = synthetic()
    s.mc = core.monte_carlo(s, core.Instrument(), n=20)
    p = tmp_path / "r.mat"
    core.save_results_mat({"X": s}, p, inst=core.Instrument())
    m = loadmat(p, simplify_cells=True)
    clip = m["results"]["scans"]["X"]["analysis"]["clip_widths"]
    assert "w10_90" in clip and "w16_84" in clip
