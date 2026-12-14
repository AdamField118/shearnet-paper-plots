"""The selection, responses and shear bias, against a catalog with known answers.

Run with: python -m pytest results/test_shear_stats.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))

import shear_stats  # noqa: E402
from catalog import Catalog, CatalogError, find_run  # noqa: E402
from make_fixture import STEP, TRUTH, build  # noqa: E402
from shear_stats import (PAPER_CUT, SelectionCut, Sample, cut_from_name,  # noqa: E402
                         leakage_inputs, ngmix_passes, responses, shear_bias)

PAIR = ["zero", "g1_plus", "g1_minus"]


@pytest.fixture(scope="module")
def fixture_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("cat") / "fixture.fits"
    build(20000, seed=3).writeto(path)
    return path


@pytest.fixture(scope="module")
def cat(fixture_path):
    return Catalog(fixture_path)


def _value(result, key):
    return float(np.asarray(result[key][0]))


def _error(result, key):
    return float(np.asarray(result[key][1]))


# --------------------------------------------------------------------------
# the cut reads ngmix's own fit, of the right product, with strict inequalities
# --------------------------------------------------------------------------

def test_paper_cut_is_t_ratio_one_and_s2n_ten():
    assert PAPER_CUT == SelectionCut(min_t_ratio=0.5, min_s2n=10.0)
    assert cut_from_name("metacal") == PAPER_CUT
    assert cut_from_name("none") is None
    assert cut_from_name("metacal", min_s2n=15).min_s2n == 15
    with pytest.raises(ValueError):
        cut_from_name("superbit")


def test_each_product_is_cut_on_its_own_fit(tmp_path):
    hdul = build(200, seed=1, kappa=0.0)
    ngmix = hdul["NGMIX"].data
    # every object passes everywhere, then break exactly one thing per product
    hdul["STAMP"].data["psf_T_admom"][:] = 1.0
    for t in ("noshear", "1p", "1m", "2p", "2m"):
        ngmix[f"s2n_{t}"][:] = 50.0
        ngmix[f"T_{t}"][:] = 1.0
    ngmix["s2n_1p"][0] = 10.0          # == threshold: fails (strict)
    ngmix["T_1m"][1] = 0.5             # T/Tpsf == 0.5: fails (strict)
    ngmix["flags_2p"][2] = 4           # ngmix failed on that product
    ngmix["s2n_noshear"][3] = 10.0001  # just passes
    path = tmp_path / "c.fits"
    hdul.writeto(path)
    cat = Catalog(path)
    scene = ["zero"]
    flat = {}
    Tpsf = cat.columns("STAMP", ["psf_T_admom"], scene)["psf_T_admom"]
    for t in ("noshear", "1p", "1m", "2p", "2m"):
        ngmix_cols = cat.columns("NGMIX", shear_stats._cut_columns(t), scene)
        flat[t] = ngmix_passes(ngmix_cols, t, PAPER_CUT, Tpsf).reshape(-1)
    assert not flat["1p"][0] and flat["noshear"][0]
    assert not flat["1m"][1] and flat["noshear"][1]
    assert not flat["2p"][2] and flat["noshear"][2]
    assert flat["noshear"][3]
    assert all(flat[t][4:].all() for t in flat)


def test_each_product_is_cut_on_its_own_tpsf_when_the_catalog_says_so(tmp_path):
    """TPSFDEF = 'superbit' catalogs carry Tpsf per product as superbit-lensing
    measures it, and each product is cut on its own (its compute_R_S); older
    catalogs are cut on STAMP.psf_T_admom for every product."""
    from shear_stats import SELECTION_TYPES
    hdul = build(200, seed=1, kappa=0.0)
    ngmix = hdul["NGMIX"].data
    hdul["STAMP"].data["psf_T_admom"][:] = 1.0
    for t in SELECTION_TYPES:
        ngmix[f"T_{t}"][:] = 1.0
        ngmix[f"s2n_{t}"][:] = 50.0
        ngmix[f"Tpsf_{t}"][:] = 1.0
    ngmix["Tpsf_1p"][0] = 4.0          # T_1p / Tpsf_1p = 0.25: fails, if it is read
    ngmix["Tpsf_noshear"][1] = 4.0     # noshear's own Tpsf
    old, new = tmp_path / "old.fits", tmp_path / "new.fits"
    hdul.writeto(old)
    hdul[0].header["TPSFDEF"] = "superbit"
    hdul.writeto(new)
    for path, per_product in ((old, False), (new, True)):
        sample = Sample(Catalog(path), ["zero"], cut=PAPER_CUT)
        flat = {t: sample.select[t].reshape(-1) for t in SELECTION_TYPES}
        assert flat["noshear"][0] and flat["1m"][0]
        assert flat["1p"][0] == (not per_product)
        assert flat["noshear"][1] == (not per_product) and flat["1p"][1]


def test_the_cut_divides_by_the_psf_adaptive_moments_not_ngmix_tpsf(tmp_path):
    """An em5 mixture's T (NGMIX Tpsf_t) is ~8x the PSF's size; it must not set the cut."""
    hdul = build(500, seed=2)
    path_a, path_b, path_c = (tmp_path / f"{x}.fits" for x in "abc")
    hdul.writeto(path_a)
    for t in ("noshear", "1p", "1m", "2p", "2m"):
        hdul["NGMIX"].data[f"Tpsf_{t}"][:] *= 8.0
    hdul.writeto(path_b)
    hdul["STAMP"].data["psf_T_admom"][:] *= 8.0
    hdul.writeto(path_c)
    a, b, c = (Sample(Catalog(p), PAIR).select["noshear"] for p in (path_a, path_b, path_c))
    assert np.array_equal(a, b)
    assert c.sum() < a.sum()


def test_selection_ignores_truth_and_stamp_quantities(tmp_path):
    """Scrambling every non-ngmix size or S/N must not change the sample."""
    hdul = build(500, seed=2)
    path_a, path_b = tmp_path / "a.fits", tmp_path / "b.fits"
    hdul.writeto(path_a)
    hdul["STAMP"].data["s2n_stamp"][:] = 0.0
    hdul["TRUTH"].data["e_prepsf"][:] = 0.0
    hdul.writeto(path_b)
    a = Sample(Catalog(path_a), PAIR).select["noshear"]
    b = Sample(Catalog(path_b), PAIR).select["noshear"]
    assert np.array_equal(a, b) and 0 < a.mean() < 1


# --------------------------------------------------------------------------
# responses
# --------------------------------------------------------------------------

def test_responses_recover_the_injected_matrices(cat):
    sample = Sample(cat, PAIR, cut=None)
    for est in ("ngmix", "shearnet"):
        r = responses(sample, est)
        assert np.allclose(r["Rg"][0], TRUTH[est]["R"] * np.eye(2), atol=1e-9)
        assert np.allclose(r["Rp"][0], TRUTH[est]["rho"] * np.eye(2), atol=1e-9)
        assert np.allclose(r["RS"][0], 0.0)          # no cut, no selection response


def test_the_cut_creates_a_selection_response_of_the_right_sign(cat):
    """S/N grows with measured g1, so a lower effective threshold under +g1
    admits galaxies with *lower* g1: R^S_11 < 0, R^S_22 ~ 0."""
    r = responses(Sample(cat, PAIR, cut=PAPER_CUT), "ngmix")
    rs, err = r["RS"]
    assert rs[0, 0] < -10 * err[0, 0]
    assert abs(rs[1, 1]) < 4 * err[1, 1] + 1e-12
    assert np.allclose(r["R"][0], r["Rg"][0] + r["RS"][0])


# --------------------------------------------------------------------------
# m and c
# --------------------------------------------------------------------------

def test_m_is_exact_without_a_cut(tmp_path):
    path = tmp_path / "m.fits"
    build(3000, seed=4, shearnet_m=0.02).writeto(path)
    sample = Sample(Catalog(path), PAIR, cut=None)
    assert abs(_value(shear_bias(sample, "ngmix"), "m")) < 1e-9
    assert _value(shear_bias(sample, "shearnet"), "m") == pytest.approx(0.02, abs=1e-9)


def test_selection_response_removes_the_selection_bias(cat):
    sample = Sample(cat, PAIR, cut=PAPER_CUT)
    for est in ("ngmix", "shearnet"):
        b = shear_bias(sample, est)
        # without R^S the cut biases m by ~ R^S / R, i.e. tens of percent
        assert _value(b, "m_without_RS") < -0.1
        # with it, m is the injected zero
        assert abs(_value(b, "m")) < 3.5 * _error(b, "m")
        assert _error(b, "m") < 0.01


def test_only_ngmix_is_psf_corrected_by_default():
    assert shear_stats.PSF_CORRECTED == {"ngmix": True, "shearnet": False}


@pytest.mark.parametrize("est", ["ngmix", "shearnet"])
def test_the_psf_correction_removes_the_leak_from_c(cat, est):
    sample = Sample(cat, PAIR, cut=None)
    corrected = _value(shear_bias(sample, est, psf_corrected=True), "c")
    raw = _value(shear_bias(sample, est, psf_corrected=False), "c")
    mean_psf_g2 = float(np.mean(sample.psf_g[..., 1]))
    expected_leak = TRUTH[est]["rho"] * mean_psf_g2 / TRUTH[est]["R"]
    assert raw - corrected == pytest.approx(expected_leak, rel=1e-6)
    assert abs(corrected) < 1e-3


def test_shearnet_is_calibrated_on_its_noshear_shape(tmp_path):
    """R^gamma describes the estimator on reconvolved images, so the shape it
    calibrates must be measured on one too: a g_original response that differs
    from it must not leak into m."""
    path = tmp_path / "m.fits"
    build(3000, seed=4).writeto(path)
    sample = Sample(Catalog(path), PAIR, cut=None)
    assert np.array_equal(sample.shape["shearnet"], sample.g["shearnet"]["noshear"])
    assert abs(_value(shear_bias(sample, "shearnet"), "m")) < 1e-9


def test_the_jackknife_drops_whole_objects_from_every_scene(cat):
    blocks = shear_stats._Blocks(cat.n_objects, 20)
    assert len(blocks.starts) == 20 and blocks.starts[0] == 0
    sample = Sample(cat, PAIR, cut=PAPER_CUT)
    blocks.count("n", sample.select["noshear"])
    # one block's sum is per scene, so deleting it removes those objects
    # from the +g and -g populations together
    assert blocks.sums["n"].shape == (len(PAIR), 20)


# --------------------------------------------------------------------------
# Figure 5 input
# --------------------------------------------------------------------------

def test_leakage_keeps_only_ring_complete_objects_and_the_same_ones(cat):
    sample = Sample(cat, PAIR, cut=PAPER_CUT)
    a = leakage_inputs(sample, "ngmix")
    b = leakage_inputs(sample, "shearnet")
    complete = sample.select["noshear"][0].all(axis=0)
    assert a["n_objects"] == b["n_objects"] == complete.sum() < cat.n_objects
    assert np.array_equal(a["e1_psf"], b["e1_psf"])


def test_leakage_slope_is_in_the_raw_original_shape(cat):
    sample = Sample(cat, PAIR, cut=None)
    for est in ("ngmix", "shearnet"):
        d = leakage_inputs(sample, est)
        for i, x in ((0, "e1"), (1, "e2")):
            slope = np.polyfit(d[f"{x}_psf"], d[f"{x}_gal"], 1)[0]
            assert slope == pytest.approx(TRUTH[est]["alpha"][i], abs=0.01)


# --------------------------------------------------------------------------
# the reader
# --------------------------------------------------------------------------

def test_old_layout_files_are_refused(tmp_path):
    path = tmp_path / "old.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column(name="x", array=np.zeros(3), format="D")], name="TAB_P")]).writeto(path)
    with pytest.raises(CatalogError, match="shearnet-eval"):
        Catalog(path)


def test_columns_reshape_to_scene_station_object(cat):
    rows = cat.column("TRUTH", "catalog_row", ["g1_minus"])
    assert rows.shape == (1, cat.n_rotations, cat.n_objects)
    assert np.array_equal(rows[0, 2], np.arange(cat.n_objects))
    g = cat.column("TRUTH", "g_applied", ["g1_plus", "g1_minus"])
    assert np.all(g[0, ..., 0] == 0.01) and np.all(g[1, ..., 0] == -0.01)
    assert cat.step == STEP


def test_find_run_reads_a_shearnet_runs_directory(tmp_path, fixture_path):
    import os

    run = tmp_path / "unit_tests" / "third"
    for i, generation in enumerate(("generation-old", "generation-new", "generation-busy")):
        (run / generation).mkdir(parents=True)
        (run / generation / "merged.fits").symlink_to(fixture_path)
        if generation != "generation-busy":  # its merge has not finished
            (run / generation / "merge.completed").write_text("complete\n")
            os.utime(run / generation / "merge.completed", (i, i))
    target = run / "generation-new" / "merged.fits"
    assert find_run(tmp_path, "third") == target
    assert find_run(tmp_path / "unit_tests", "third") == target
    assert find_run(tmp_path, "first") is None
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "fourth.fits").symlink_to(fixture_path)
    assert find_run(flat, "fourth") == flat / "fourth.fits"


# --------------------------------------------------------------------------
# Figure 5 calibrated: ngmix R^PSF-corrected, ShearNet not
# --------------------------------------------------------------------------

@pytest.mark.parametrize("est", ["ngmix", "shearnet"])
def test_calibrated_leakage_hands_over_noshear_over_r(cat, est):
    from shear_stats import calibrated_leakage_inputs

    sample = Sample(cat, PAIR, cut=None)
    d = calibrated_leakage_inputs(sample, est)
    assert d["correct_psf_leakage"] is (est == "ngmix")
    assert d["R"] == pytest.approx((TRUTH[est]["R"],) * 2)

    # what PSFLeakagePanelMaker(correct_psf_leakage=True) does, with one bin:
    # e - R^PSF e^PSF. The inputs are already / R, so this is (e - R^PSF e^PSF) / R.
    # Slope noise here is ~0.01 for ngmix and ~0.004 for ShearNet (20000 objects).
    for i, x in ((0, "e1"), (1, "e2")):
        raw_slope = np.polyfit(d[f"{x}_psf"], d[f"{x}_gal"], 1)[0]
        assert raw_slope == pytest.approx(TRUTH[est]["rho"] / TRUTH[est]["R"], abs=0.04)
        r = d[f"r{i + 1}{i + 1}_psf"]
        corrected = d[f"{x}_gal"] - r.mean() * d[f"{x}_psf"]
        assert np.polyfit(d[f"{x}_psf"], corrected, 1)[0] == pytest.approx(0.0, abs=0.04)


def test_figure_5_turns_the_upstream_correction_on_for_ngmix_only(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    import psf_leakage

    path = tmp_path / "fourth.fits"
    build(3000, seed=9).writeto(path)
    seen = {}

    class FakeMaker:
        def __init__(self, **kwargs):
            seen[len(seen)] = kwargs

        def make_panel(self, ax, x_psf, xlab, return_data):
            return {f"alpha_full_{k}": 0.0 for k in (1, 2)} | {
                f"alpha_err_{k}": 1.0 for k in (1, 2)}

    def fake_compare(*args, **kwargs):
        plt.subplots(1, 2)

    monkeypatch.setattr(psf_leakage, "_import_superbit",
                        lambda: (FakeMaker, lambda *a, **k: None, fake_compare))
    psf_leakage.main(["--fits", str(path), "--out", str(tmp_path / "leak"),
                      "--format", "png"])
    shearnet_kwargs, ngmix_kwargs = seen[0], seen[1]
    assert shearnet_kwargs["correct_psf_leakage"] is False
    assert ngmix_kwargs["correct_psf_leakage"] is True
    # each is handed its metacal noshear shape over its own R
    sample = Sample(Catalog(path), ["zero"])
    keep = sample.select["noshear"][0].all(axis=0)
    for est, kwargs in (("shearnet", shearnet_kwargs), ("ngmix", ngmix_kwargs)):
        e = sample.g[est]["noshear"][0][:, keep].mean(axis=0)[:, 0]
        r = responses(sample, est, pair=("zero", "zero"))["R"][0][0, 0]
        np.testing.assert_allclose(kwargs["e1_gal"], e / r)


@pytest.mark.parametrize("rpsf, expected", [("on", True), ("off", False)])
def test_figure_5_rpsf_switch_sets_both_estimators(tmp_path, monkeypatch, rpsf, expected):
    """--rpsf on/off overrides the paper's per-estimator choice for both, and
    the legend says which; the R each shape is divided by follows the choice."""
    import matplotlib.pyplot as plt

    import psf_leakage

    path = tmp_path / "second.fits"
    build(3000, seed=9).writeto(path)
    seen, legend = {}, {}

    class FakeMaker:
        def __init__(self, **kwargs):
            seen[len(seen)] = kwargs

        def make_panel(self, ax, x_psf, xlab, return_data):
            return {f"alpha_full_{k}": 0.0 for k in (1, 2)} | {
                f"alpha_err_{k}": 1.0 for k in (1, 2)}

    def fake_compare(*args, **kwargs):
        legend.update(kwargs)
        plt.subplots(1, 2)

    monkeypatch.setattr(psf_leakage, "_import_superbit",
                        lambda: (FakeMaker, lambda *a, **k: None, fake_compare))
    psf_leakage.main(["--fits", str(path), "--out", str(tmp_path / "leak"),
                      "--format", "png", "--rpsf", rpsf])
    assert [seen[i]["correct_psf_leakage"] for i in (0, 1)] == [expected, expected]
    tag = "-corrected" if expected else "no $R^{\\rm PSF}$"
    assert tag in legend["label_nfw"] and tag in legend["label_nonfw"]
    sample = Sample(Catalog(path), ["zero"])
    keep = sample.select["noshear"][0].all(axis=0)
    for i, est in enumerate(("shearnet", "ngmix")):
        e = sample.g[est]["noshear"][0][:, keep].mean(axis=0)[:, 0]
        r = responses(sample, est, pair=("zero", "zero"),
                      psf_corrected=expected)["R"][0][0, 0]
        np.testing.assert_allclose(seen[i]["e1_gal"], e / r)


def test_ngmix_selection_response_is_measured_on_the_rpsf_corrected_shape(cat, monkeypatch):
    """R^S differences the mean shape over the 1p/1m selections; for ngmix that
    shape is R^PSF-corrected, so R^S moves by <R^PSF> (<e^PSF>_1p - <e^PSF>_1m) / 2 step."""
    sample = Sample(cat, PAIR, cut=PAPER_CUT)
    corrected = responses(sample, "ngmix")["RS"][0]
    monkeypatch.setitem(shear_stats.PSF_CORRECTED, "ngmix", False)
    uncorrected = responses(sample, "ngmix")["RS"][0]

    p, q = sample.scene_index("g1_plus"), sample.scene_index("g1_minus")
    rho = TRUTH["ngmix"]["rho"]
    expected = np.zeros((2, 2))
    for s in (p, q):
        for j, (plus, minus) in enumerate((("1p", "1m"), ("2p", "2m"))):
            psf_p = sample.psf_g[s][sample.select[plus][s]].mean(axis=0)
            psf_m = sample.psf_g[s][sample.select[minus][s]].mean(axis=0)
            expected[:, j] += 0.5 * rho * (psf_p - psf_m) / (2 * STEP)
    np.testing.assert_allclose(uncorrected - corrected, expected, rtol=1e-6, atol=1e-12)
    assert abs(expected[0, 0]) > 0      # the fixture's selection does see e^PSF
