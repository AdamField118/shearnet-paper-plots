"""Where does a unit test's shear bias come from? Selection, response, or chance.

Run from shearnet-paper-plots/results:

    python ut_diagnostics.py --runs ~/weak_lensing/ShearNet/runs/unit_tests --run third
    python ut_diagnostics.py --fits path/to/merged.fits
    python ut_diagnostics.py --runs ... --run fourth --pair g2     # m2 and c1

For one catalog it prints m1 and c2 (Equation 3, the g1 pair, 20-block
jackknife -- exactly :func:`shear_stats.shear_bias`) for every estimator under
a list of selections, plus how often each estimator's fits fail. ``--pair g2``
measures m2 and c1 on the g2 pair instead.

THE TRUTH ROW
-------------
Besides ShearNet and ngmix, every selection is also applied to the *true*
pre-PSF shapes (``TRUTH.e_prepsf``), whose response to shear is known exactly:
the derivative of the Seitz & Schneider composition at the record's source
shape (the paper's Equation 2). Calibrated with that analytic response plus the
metacal ``R^S`` of the same selection, the truth has no measurement error and no
noise bias, so

* ``m_truth ~ 0``: metacal's ``R^S`` describes what the selection does to the
  shapes; a bias in the estimators is then in their own ``R^gamma`` or shapes;
* ``m_truth ~ m_estimators``: the bias is in the selection / ``R^S`` -- any
  estimator, a perfect one included, would show it with this cut.

The same reading applies to ``c2``: a ``c2_truth`` equal to the estimators' says
the additive bias is made by *which galaxies the cut keeps* (their intrinsic
shapes no longer cancel), not by how they are measured.

THE SELECTIONS
--------------
``none`` (every measurable record), ``paper`` (the adopted cut), each half of it
alone, the old ``T/Tpsf > 1`` cut, ``T/Tpsf`` bins with ``s2n > 10``, and the
paper cut and the ``T/Tpsf > 1`` cut kept only on complete rings (a galaxy
counts in a selection only if all its ring stations pass it, so its intrinsic
shape cancels). Every selection
is applied the metacal way: to the noshear fit for the sample and to each
sheared product's own fit for ``R^S``, and only to records every estimator
measured (``Sample.valid``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from catalog import Catalog, find_run
from shear_stats import (METACAL_SHEARED, PAPER_CUT, SELECTION_TYPES, Sample, read_tpsf,
                         shear_bias)

#: --pair -> (populations, sheared component index)
PAIRS = {"g1": (("g1_plus", "g1_minus"), 0), "g2": (("g2_plus", "g2_minus"), 1)}

#: name -> (min T/Tpsf, max T/Tpsf, min s2n, complete rings only)
SELECTIONS = {
    "none": None,
    "paper": (PAPER_CUT.min_t_ratio, np.inf, PAPER_CUT.min_s2n, False),
    "s2n>10 only": (-np.inf, np.inf, 10.0, False),
    "T/Tpsf>0.5 only": (0.5, np.inf, -np.inf, False),
    "T/Tpsf>1, s2n>10": (1.0, np.inf, 10.0, False),
    "T/Tpsf 0.5-0.7": (0.5, 0.7, 10.0, False),
    "T/Tpsf 0.7-1.0": (0.7, 1.0, 10.0, False),
    "T/Tpsf 1.0-1.5": (1.0, 1.5, 10.0, False),
    "T/Tpsf >1.5": (1.5, np.inf, 10.0, False),
    "paper, complete rings": (PAPER_CUT.min_t_ratio, np.inf, PAPER_CUT.min_s2n, True),
    "T/Tpsf>1, s2n>10, complete rings": (1.0, np.inf, 10.0, True),
}
PRODUCTS = ("original", "noshear") + METACAL_SHEARED + ("1p_psf", "1m_psf", "2p_psf", "2m_psf")


def analytic_response(e_source):
    """``R[..., i, j] = d e_i / d g_j`` at ``g = 0`` (the paper's Equation 2)."""
    a, b = e_source[..., 0], e_source[..., 1]
    R = np.empty(e_source.shape[:-1] + (2, 2))
    R[..., 0, 0] = 1.0 - a * a + b * b
    R[..., 1, 1] = 1.0 + a * a - b * b
    R[..., 0, 1] = R[..., 1, 0] = -2.0 * a * b
    return R


def source_shape(e, g):
    """Invert the composition: ``e_s = (e - g) / (1 - conj(g) e)``."""
    ec, gc = e[..., 0] + 1j * e[..., 1], g[..., 0] + 1j * g[..., 1]
    es = (ec - gc) / (1.0 - np.conj(gc) * ec)
    return np.stack([es.real, es.imag], axis=-1)


def selection(sample, ngmix, Tpsf, spec):
    """``{product: mask}`` for one entry of :data:`SELECTIONS`."""
    if spec is None:
        return {t: sample.valid.copy() for t in SELECTION_TYPES}
    lo, hi, smin, rings = spec
    out = {}
    for t in SELECTION_TYPES:
        T, s2n, flags = ngmix[f"T_{t}"], ngmix[f"s2n_{t}"], ngmix[f"flags_{t}"]
        ok = (sample.valid & (flags == 0) & np.isfinite(T) & np.isfinite(s2n)
              & np.isfinite(Tpsf[t]) & (Tpsf[t] > 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = T / Tpsf[t]
        ok &= (ratio > lo) & (ratio <= hi) & (s2n > smin)
        if rings:  # (scene, station, object): every station of the object
            ok &= ok.all(axis=1, keepdims=True)
        out[t] = ok
    return out


def uncut_sample(cat, scenes):
    """``(sample, ngmix, Tpsf)`` for :func:`selection`: every measurable record,
    with the true pre-PSF shapes added as the estimator ``"truth"``."""
    sample = Sample(cat, scenes, cut=None)
    truth = cat.columns("TRUTH", [c for c in ("e_prepsf", "g_applied", "e_source")
                                  if cat.has("TRUTH", c)], scenes)
    es = truth["e_source"] if "e_source" in truth else source_shape(
        truth["e_prepsf"], truth["g_applied"])
    sample.shape["truth"] = truth["e_prepsf"]
    sample.r_gamma["truth"] = analytic_response(es)
    sample.r_psf["truth"] = np.zeros_like(sample.r_gamma["truth"])
    ngmix = cat.columns("NGMIX", [f"{q}_{t}" for t in SELECTION_TYPES
                                  for q in ("T", "s2n", "flags")], scenes)
    return sample, ngmix, read_tpsf(cat, scenes)


def failure_rates(cat, scenes):
    """Fraction of records with nonzero flags, per estimator, scene and product."""
    rows = []
    for table in ("SHEARNET", "NGMIX"):
        names = [f"flags_{p}" for p in PRODUCTS if cat.has(table, f"flags_{p}")]
        flags = cat.columns(table, names, scenes)
        for name in names:
            per_scene = [(flags[name][i] != 0).mean() for i in range(len(scenes))]
            rows.append((table, name[6:], per_scene))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fits", type=Path)
    source.add_argument("--runs", type=Path)
    p.add_argument("--run", default="third")
    p.add_argument("--njack", type=int, default=20)
    p.add_argument("--only", nargs="*", help="run only these selections (names as printed)")
    p.add_argument("--pair", choices=sorted(PAIRS), default="g1",
                   help="g1: m1 and c2 (the paper's); g2: m2 and c1")
    args = p.parse_args(argv)
    path = args.fits or find_run(args.runs, args.run)
    if path is None:
        p.error(f"no completed {args.run} catalog under {args.runs}")
    pair, component = PAIRS[args.pair]
    scenes = list(pair)
    m_name, c_name = f"m{component + 1}", f"c{2 - component}"
    with Catalog(path) as cat:
        print(f"{path}\n{cat!r}")
        print("\nfit failures (fraction of records with flags != 0), "
              + " / ".join(scenes))
        for table, product, rates in failure_rates(cat, scenes):
            print(f"  {table:8s} {product:8s} " + "  ".join(f"{r:.5f}" for r in rates))

        sample, ngmix, Tpsf = uncut_sample(cat, scenes)

        estimators = [("ShearNet", "shearnet", False), ("ngmix", "ngmix", True),
                      ("ngmix no R^PSF", "ngmix", False), ("truth", "truth", False)]
        print(f"\n{m_name} [1e-3], {c_name} [1e-5] and R^S_{component + 1}{component + 1} per "
              f"selection; {args.njack}-block "
              "jackknife; n = selected records in the two populations")
        for name, spec in SELECTIONS.items():
            if args.only and name not in args.only:
                continue
            sample.select = selection(sample, ngmix, Tpsf, spec)
            n = int(sample.select["noshear"].sum())
            print(f"\n{name}   (n = {n}, {n / sample.valid.size:.1%} of records)")
            for label, est, corrected in estimators:
                b = shear_bias(sample, est, args.njack, pair=pair, component=component,
                               psf_corrected=corrected)
                (m, dm), (c, dc), (rs, drs) = b["m"], b["c"], b["RS_aa"]
                print(f"  {label:15s} {m_name} = {1e3 * m:+7.2f} +/- {1e3 * dm:5.2f}   "
                      f"{c_name} = {1e5 * c:+8.2f} +/- {1e5 * dc:6.2f}   "
                      f"R^S = {rs:+.4f} +/- {drs:.4f}")


if __name__ == "__main__":
    main()
