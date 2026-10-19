"""Regression tests for the fit. Run: pytest"""
from pathlib import Path

import numpy as np
import pytest

from knife_edge import core

DATA = Path(__file__).parent / "data" / "20261002_HB_OlympusObj10X_NA0_25.csv"


@pytest.fixture
def scan():
    s = core.load_csv(DATA)
    s.refit()
    return s


def test_reference_scan_matches_matlab(scan):
    # Reference values from the Olympus 10X / NA 0.25 scan (2026-10-02)
    f = scan.fit
    assert f.w_um == pytest.approx(1874.0, abs=1.0)
    assert f.x0_um == pytest.approx(3703.8, abs=1.0)
    assert f.total_power_mw == pytest.approx(1.0575, abs=1e-3)
    assert f.rsquare > 0.9999


def test_recovers_synthetic_beam_with_weights():
    rng = np.random.default_rng(0)
    s = core.Scan()
    for x in range(0, 7600, 250):
        true = core.knife_edge_model(x, 0.5, -1.0, 3700, 1874)  # rising edge
        s.add_point(x, list(true + rng.normal(0, 0.004, 3)))
    s.refit()
    assert s.fit.weighted
    assert s.fit.w_um == pytest.approx(1874, rel=0.01)


def test_noise_on_first_plateau_is_not_trusted(scan):
    live = core.Scan()
    for p in scan.points[:6]:  # only the flat start of the scan
        live.add_point(p.position_um, [p.power_mw])
    live.refit()
    assert not live.fit_is_trusted()
    nxt, _ = live.suggest_next(250)
    assert nxt == pytest.approx(1500)  # falls back to the default step


def test_scan_complete_detected(scan):
    nxt, msg = scan.suggest_next(250)
    assert nxt is None and "complete" in msg


def test_out_of_order_point_flagged():
    s = core.Scan()
    s.add_point(1000, [1.0])
    s.add_point(500, [1.0])
    assert s.points[-1].out_of_order


def test_csv_round_trip(tmp_path, scan):
    p = tmp_path / "rt.csv"
    core.save_csv(scan, p)
    assert len(core.load_csv(p).points) == len(scan.points)


def test_rejects_csv_without_required_columns(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("x,y\n1,2\n")
    with pytest.raises(ValueError):
        core.load_csv(p)
