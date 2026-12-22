"""UT4 against its round-PSF twin, on fixtures with known answers.

Run with: python -m pytest results/test_psf_shape_comparison.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_fixture import TRUTH, build  # noqa: E402
from psf_shape_comparison import BINS, main  # noqa: E402

M_PSFEX = 0.004


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    # the PSFEx run: elliptical PSFs and a ShearNet m; the Gaussian run: round
    # PSFs, no m, other galaxies' noise
    build(6000, seed=5, shearnet_m=M_PSFEX, kappa=0.0).writeto(root / "fourth.fits")
    build(6000, seed=6, kappa=0.0, round_psf=True).writeto(root / "fourth_gausspsf.fits")
    out = root / "out" / "psf_shape_comparison.json"
    main(["--runs", str(root), "--out", str(out), "--njack", "10"])
    return json.loads(out.read_text()), out


def _within(x, expected, k=3.0):
    return abs(x[0] - expected) < k * x[1] + 1e-9


def test_the_shift_is_the_psfex_runs_bias(result):
    data, _ = result
    shift = data["comparison"]["bias"]
    for q in ("m1", "m2"):
        assert _within(shift["shearnet"][q], M_PSFEX)
        assert _within(shift["ngmix"][q], 0.0)
        assert _within(shift["difference"][q], M_PSFEX)


def test_a_round_psf_leaves_no_leakage_and_all_of_c_is_the_rest(result):
    data, _ = result
    gauss = data["runs"]["gaussian"]
    for est in ("shearnet", "ngmix"):
        for k, comp in (("g1", 1), ("g2", 0)):
            d = gauss["c_decomposition"][est][k]
            assert d["round_psf"] and d["alpha"]["value"][0][0] is None
            assert d["c_psf"]["value"] == [0.0, 0.0]
            assert d["c_rest"]["value"][comp] == pytest.approx(
                gauss["bias"][est][f"c{comp + 1}"][0], abs=2e-4)


def test_the_psfex_leakage_is_c_psf_and_its_remainder_matches_the_round_run(result):
    data, _ = result
    check = data["comparison"]["c_check"]["shearnet"]["c2"]
    # ShearNet leaks rho <e^PSF_2> / R in the fixture, and nothing else
    mean_psf_g2 = -0.005
    expected = TRUTH["shearnet"]["rho"] * mean_psf_g2 / TRUTH["shearnet"]["R"]
    assert _within(check["psfex_c_psf"], expected)
    assert _within(check["psfex_c_rest_minus_gaussian_c"], 0.0)
    assert data["runs"]["psfex"]["c_decomposition"]["shearnet"]["g1"]["round_psf"] is False


def test_the_report_has_every_resolution_bin(result):
    data, out = result
    assert list(data["comparison"]["bins"]) == list(BINS)
    for name in BINS:
        for key in ("psfex", "gaussian"):
            assert data["runs"][key]["bins"][name]["n"] > 0
    text = out.with_suffix(".txt").read_text()
    assert "3. additive bias" in text and np.all([name in text for name in BINS])
