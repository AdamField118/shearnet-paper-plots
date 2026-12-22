"""UT4 against UT4 with UT1's round Gaussian PSF: what the SuperBIT PSFs do.

Run from shearnet-paper-plots/results, on a compute node (it reads the four
sheared populations of each run at once, ~3 GB per run):

    python psf_shape_comparison.py --runs ~/weak_lensing/ShearNet/runs/unit_tests \\
        --out ../output/psf_shape_comparison.json

``fourth_gausspsf`` is ``fourth`` -- the same catalog galaxies, sizes and
fluxes, the same model and training recipe -- with every PSF the circular 0.5"
FWHM Gaussian of UT1, and a network trained on that PSF. Noise, offsets and fits
are fresh draws. Every comparison is PSFEx (``fourth``) minus Gaussian
(``fourth_gausspsf``), with the two runs' jackknife errors added in quadrature.
That is conservative: the shared galaxies correlate the two runs positively.

1. POPULATION
   The median T^PSF, and the fraction of measurable records the cut keeps.
   The two PSFs differ in size, so the same T/Tpsf cut keeps different galaxies;
   (4) compares like with like.

2. BIAS
   m1, m2, dm, c1, c2 for each estimator, and ShearNet - ngmix. The shift is
   what the PSFEx PSFs cost. With a Gaussian PSF ngmix's em5 PSF model is
   exact, so ngmix's shift is the price of PSF modelling. The ShearNet - ngmix
   shift asks whether the network pays more or less than the fit for realistic
   PSFs.

3. ADDITIVE BIAS WITHOUT A PSF TO LEAK
   A round PSF has no ellipticity, so the Gaussian run's c is, by construction,
   not PSF leakage. It is set beside UT4's leakage decomposition
   (:func:`component_bias.c_decomposition`). If UT4's ``c_rest`` agrees with
   the Gaussian run's c, the split of UT4's c into ``alpha <e^PSF>`` and a
   remainder is confirmed by an independent experiment. ``dm`` likewise: with a
   round PSF only the pixel grid tells e1 from e2, so a ``dm`` in UT4 that
   vanishes here comes from the PSFs' anisotropy.

4. BIAS AT MATCHED RESOLUTION
   m1 and c2 (the g1 pair, s2n > 10) in the T/Tpsf bins of :mod:`ut_diagnostics`,
   both runs, with the truth row. A low-resolution excursion seen at the same
   T/Tpsf in both runs follows resolution, not the PSF profile; one only in UT4
   is the PSFEx PSFs'. A truth row that shows it too puts it in the selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from catalog import Catalog, find_run
from component_bias import SCENES, _clean, c_decomposition, joint_bias
from shear_stats import (DEFAULT_NJACK, ESTIMATORS, G1_PAIR, PSF_CORRECTED, Sample,
                         cut_from_name, shear_bias)
from ut_diagnostics import SELECTIONS, selection, uncut_sample

DEFAULT_RUNS = {"psfex": "fourth", "gaussian": "fourth_gausspsf"}
#: the selections of (4), from :data:`ut_diagnostics.SELECTIONS`
BINS = ("paper", "T/Tpsf 0.5-0.7", "T/Tpsf 0.7-1.0", "T/Tpsf 1.0-1.5", "T/Tpsf >1.5")
QUANTITIES = ("m1", "m2", "dm", "c1", "c2")


def _value(x):
    return [float(x[0]), float(x[1])]


def collect(path: Path, cut, njack: int) -> dict:
    with Catalog(path) as cat:
        row = {"source": str(path.resolve()), "run_name": cat.run_name}
        sample = Sample(cat, list(SCENES), cut=cut, estimators=ESTIMATORS)
        Tpsf = cat.columns("STAMP", ["psf_T_admom"], ["zero"])["psf_T_admom"]
        row["population"] = {
            "median_Tpsf": float(np.median(Tpsf[np.isfinite(Tpsf)])),
            "kept_fraction": float(sample.select["noshear"].sum() / sample.valid.sum()),
        }
        row["bias"] = joint_bias(sample, njack)
        row["c_decomposition"] = c_decomposition(sample, njack)
        del sample

        sample, ngmix, tpsf = uncut_sample(cat, list(G1_PAIR))
        row["bins"] = {}
        for name in BINS:
            sample.select = selection(sample, ngmix, tpsf, SELECTIONS[name])
            entry = {"n": int(sample.select["noshear"].sum())}
            for est in ESTIMATORS + ("truth",):
                b = shear_bias(sample, est, njack, psf_corrected=PSF_CORRECTED.get(est, False))
                entry[est] = {"m1": _value(b["m"]), "c2": _value(b["c"])}
            row["bins"][name] = entry
    return row


def shift(a, b):
    """``a - b`` with the errors in quadrature."""
    return [a[0] - b[0], float(np.hypot(a[1], b[1]))]


def compare(runs: dict) -> dict:
    p, g = runs["psfex"], runs["gaussian"]
    out = {"bias": {}, "c_check": {}, "bins": {}}
    for group in ESTIMATORS + ("difference",):
        out["bias"][group] = {q: shift(p["bias"][group][q], g["bias"][group][q])
                              for q in QUANTITIES}
    for est in ESTIMATORS:
        out["c_check"][est] = {}
        for k, comp in (("g1", 1), ("g2", 0)):
            d = p["c_decomposition"][est][k]
            rest = [d["c_rest"]["value"][comp], d["c_rest"]["error"][comp]]
            psf = [d["c_psf"]["value"][comp], d["c_psf"]["error"][comp]]
            gauss = g["bias"][est][f"c{comp + 1}"]
            out["c_check"][est][f"c{comp + 1}"] = {
                "psfex_c_psf": psf, "psfex_c_rest": rest, "gaussian_c": gauss,
                "psfex_c_rest_minus_gaussian_c": shift(rest, gauss)}
    for name in BINS:
        out["bins"][name] = {est: shift(p["bins"][name][est]["m1"], g["bins"][name][est]["m1"])
                             for est in ESTIMATORS + ("truth",)}
    return out


def _f(x, scale, width=7, digits=2):
    return f"{scale * x[0]:+{width}.{digits}f} +/- {scale * x[1]:.{digits}f}"


def report(data: dict) -> str:
    runs, cmp = data["runs"], data["comparison"]
    lines = [f"cut: {data['cut']}; {data['njack']}-block jackknife; "
             f"PSFEx = {data['names']['psfex']}, Gaussian = {data['names']['gaussian']}",
             "\n1. population"]
    for key, row in runs.items():
        pop = row["population"]
        lines.append(f"  {key:9s} median Tpsf = {pop['median_Tpsf']:.4f} arcsec^2;"
                     f" the cut keeps {pop['kept_fraction']:.1%} of measurable records")
    lines.append("\n2. bias: m [1e-3], c [1e-5]; shift = PSFEx - Gaussian")
    for group in ESTIMATORS + ("difference",):
        label = "SN - ngmix" if group == "difference" else group
        for key in ("psfex", "gaussian"):
            b = runs[key]["bias"][group]
            lines.append(f"  {label:10s} {key:9s}" + "".join(
                f"  {q} {_f(b[q], 1e3 if q[0] in 'md' else 1e5)}" for q in QUANTITIES))
        s = cmp["bias"][group]
        lines.append(f"  {label:10s} {'shift':9s}" + "".join(
            f"  {q} {_f(s[q], 1e3 if q[0] in 'md' else 1e5)}" for q in QUANTITIES))
    lines.append("\n3. additive bias [1e-5]: UT4's c = c_psf + c_rest against the round-PSF c")
    for est in ESTIMATORS:
        for c, v in cmp["c_check"][est].items():
            lines.append(f"  {est:8s} {c}: PSFEx c_psf {_f(v['psfex_c_psf'], 1e5)},"
                         f" c_rest {_f(v['psfex_c_rest'], 1e5)};"
                         f" Gaussian c {_f(v['gaussian_c'], 1e5)};"
                         f" c_rest - Gaussian c {_f(v['psfex_c_rest_minus_gaussian_c'], 1e5)}")
    lines.append("\n4. m1 [1e-3] at matched resolution (g1 pair, s2n > 10)")
    for name in BINS:
        n = {k: runs[k]["bins"][name]["n"] for k in runs}
        lines.append(f"  {name:16s} n = {n['psfex']} / {n['gaussian']}")
        for est in ESTIMATORS + ("truth",):
            lines.append(f"    {est:8s} PSFEx {_f(runs['psfex']['bins'][name][est]['m1'], 1e3)}"
                         f"   Gaussian {_f(runs['gaussian']['bins'][name][est]['m1'], 1e3)}"
                         f"   shift {_f(cmp['bins'][name][est], 1e3)}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, required=True,
                   help="a directory of <name>.fits, or runs/unit_tests")
    p.add_argument("--psfex", default=DEFAULT_RUNS["psfex"], help="the PSFEx run (default fourth)")
    p.add_argument("--gaussian", default=DEFAULT_RUNS["gaussian"],
                   help="the round-PSF run (default fourth_gausspsf)")
    p.add_argument("--out", type=Path, required=True, help="JSON; the report goes next to it")
    p.add_argument("--njack", type=int, default=DEFAULT_NJACK)
    p.add_argument("--cut", choices=("metacal", "none"), default="metacal")
    p.add_argument("--min-t-ratio", type=float, default=None)
    p.add_argument("--min-s2n", type=float, default=None)
    args = p.parse_args(argv)
    cut = cut_from_name(args.cut, args.min_t_ratio, args.min_s2n)
    names = {"psfex": args.psfex, "gaussian": args.gaussian}
    data = {"cut": cut.describe() if cut else "none", "njack": args.njack, "names": names,
            "runs": {}}
    for key, name in names.items():
        path = find_run(args.runs, name)
        if path is None:
            p.error(f"no finished {name} catalog under {args.runs}")
        print(f"{key}: {path}", flush=True)
        data["runs"][key] = collect(Path(path), cut, args.njack)
    data["comparison"] = compare(data["runs"])
    text = report(data)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_clean(data), indent=2, allow_nan=False) + "\n")
    args.out.with_suffix(".txt").write_text(text + "\n")
    print(f"wrote {args.out} and {args.out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
