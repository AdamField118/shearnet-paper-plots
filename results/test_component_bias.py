"""Both components, one jackknife, against a catalog with known answers.

Run with: python -m pytest results/test_component_bias.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from catalog import Catalog  # noqa: E402
from component_bias import (DESIGNS, SCENES, collect_run, design_mask,  # noqa: E402
                            joint_bias)
from make_fixture import TRUTH, build  # noqa: E402
from shear_stats import ESTIMATORS, PAPER_CUT, Sample, shear_bias  # noqa: E402

M_INJECTED = 0.004


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    out = tmp_path_factory.mktemp("cat") / "fixture.fits"
    build(8000, seed=5, shearnet_m=M_INJECTED, kappa=0.0).writeto(out)
    return out


@pytest.fixture(scope="module")
def sample(path):
    return Sample(Catalog(path), list(SCENES), cut=PAPER_CUT, estimators=ESTIMATORS)


def test_joint_bias_reproduces_shear_bias_for_both_components(sample):
    joint = joint_bias(sample, njack=10)
    for est in ESTIMATORS:
        one = shear_bias(sample, est, njack=10)
        two = shear_bias(sample, est, njack=10, pair=("g2_plus", "g2_minus"), component=1)
        for q, ref in (("m1", one["m"]), ("c2", one["c"]), ("m2", two["m"]), ("c1", two["c"])):
            assert joint[est][q][0] == pytest.approx(float(ref[0]), abs=1e-12)
            assert joint[est][q][1] == pytest.approx(float(ref[1]), rel=1e-9)


def test_injected_m_is_recovered_in_both_components_and_dm_vanishes(sample):
    joint = joint_bias(sample, njack=10)
    for q in ("m1", "m2"):
        assert joint["shearnet"][q][0] == pytest.approx(M_INJECTED, abs=3e-4)
        assert joint["ngmix"][q][0] == pytest.approx(0.0, abs=3e-4)
        assert joint["difference"][q][0] == pytest.approx(M_INJECTED, abs=3e-4)
    assert abs(joint["shearnet"]["dm"][0]) < 3 * joint["shearnet"]["dm"][1] + 1e-9


def test_design_masks_keep_the_stated_fraction_of_images(sample):
    for design, fraction in DESIGNS.items():
        keep = design_mask(sample, design)
        assert keep.mean() == pytest.approx(fraction, abs=1e-3)
    unpaired = design_mask(sample, "unpaired")
    plus, minus = sample.scene_index("g1_plus"), sample.scene_index("g1_minus")
    assert not (unpaired[plus] & unpaired[minus]).any()


def test_report_recovers_the_injected_psf_responses(path):
    row = collect_run(path, PAPER_CUT, njack=10)
    for est, expected in (("shearnet", TRUTH["shearnet"]["rho"] / TRUTH["shearnet"]["R"]),
                          ("ngmix", 0.0)):
        # ShearNet is not R^PSF-corrected, so its slope is rho / R; ngmix's
        # correction removes exactly the response the fixture injected
        alpha = row["leakage"][est]["complete rings"]["alpha"]
        for i in range(2):
            assert abs(alpha["value"][i][i] - expected) < 3 * alpha["error"][i][i]
            assert alpha["error"][i][i] < 0.03
    d = row["c_decomposition"]["ngmix"]["g1"]
    total = d["c_psf"]["value"][1] + d["c_rest"]["value"][1]
    assert total == pytest.approx(row["bias"]["ngmix"]["c2"][0], abs=2e-4)
