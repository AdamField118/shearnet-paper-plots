"""Both shear components, both estimators, one jackknife; what the ring and the
shear pairing buy; and how much of each additive bias the PSF explains.

Run from shearnet-paper-plots/results, on a compute node (it reads the four
sheared populations of a catalog at once, ~3 GB per run):

    python component_bias.py --runs ~/weak_lensing/ShearNet/runs/unit_tests \
        --out ../output/component_bias.json
    python component_bias.py --runs DIR --out ../output/component_bias_xeval.json \
        --names fourth fourth_gaussnet_on_exp fourth_gaussgal fourth_expnet_on_gaussgal

Everything goes through :mod:`shear_stats` -- the same selection, ``R^gamma +
R^S`` calibration, ``R^PSF`` choice per estimator and 20-block jackknife over
objects as Table 3 -- so ``m1``/``c2`` here reproduce ``unit_test_bias.json``.

1. BOTH COMPONENTS (``bias``)
   ``m1``, ``c2`` from the ``g1`` pair and ``m2``, ``c1`` from the ``g2`` pair
   (Equation 3 with the components swapped), plus ``dm = m2 - m1``. All
   populations share galaxies, offsets, PSFs and noise, and one jackknife
   carries every statistic, so ``dm`` is much better determined than either m.
   ngmix's ``dm`` is the control: a fit treats every orientation alike up to
   pixelization, so the part of ShearNet's ``dm`` beyond ngmix's is the network.

2. ESTIMATOR DIFFERENCES (``difference``)
   ``shearnet - ngmix`` for m1, c2, m2, c1 in the same jackknife. Both measure
   the same images, so a common excursion (UT3; UT4 at T/Tpsf > 0.75) cancels.

3. WHAT THE RING AND THE PAIRING BUY (``design``)
   The bias is re-measured on subsets of the same catalog:
     one orientation  -- only ring station 0 (each galaxy at one random angle)
     unpaired         -- the + population from even catalog rows, the -
                         population from odd ones (independent galaxies)
     both             -- the two together
   ``sigma_equal_cost`` rescales each uncertainty to the number of images the
   full design renders (x sqrt(fraction of images used)), so
   ``gain = sigma_equal_cost / sigma_full`` is how much larger the uncertainty
   would be with the same simulation budget spent on randomly oriented,
   unpaired galaxies.

4. PSF LEAKAGE AND THE ADDITIVE BIAS (``leakage``, ``c_decomposition``)
   A least-squares fit per record, ``e_i = beta_i + A_ij e^PSF_j``, with
   jackknife errors. ``alpha_ij = A_ij / R_ii`` (minus ``R^PSF_ij / R_ii`` where
   the estimator is R^PSF-corrected). It is a mean-based slope; Figure 6's is a
   median in bins, so expect agreement in sign and size, not to the digit.
     leakage         -- on the zero-shear scene, complete rings (as Figure 6)
                        and station 0 only, so the ring's gain on alpha is
                        measured the same way as in (3)
     c_decomposition -- on the records c2 (g1 pair) and c1 (g2 pair) are
                        measured on: ``c_psf = alpha <e^PSF>`` is the part of the
                        mean additive bias the PSF population's mean ellipticity
                        predicts, ``c_rest`` the remainder.
   A round PSF (UT1's, fourth_gausspsf) has no ellipticity to regress on: the
   slope is undefined (reported as NaN / null), ``c_psf`` is 0 and all of c is
   ``c_rest``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from catalog import RUNS, Catalog, find_run
from shear_stats import (DEFAULT_NJACK, ESTIMATORS, PSF_CORRECTED, Sample, _Blocks,
                         _calibrated, _population_means, cut_from_name, responses)

PAIRS = {"g1": ("g1_plus", "g1_minus"), "g2": ("g2_plus", "g2_minus")}
SCENES = PAIRS["g1"] + PAIRS["g2"]
#: The runs the paper reports, in its order.
DEFAULT_NAMES = RUNS + ("fourth_worstpsf", "fourth_gaussgal", "fourth_gausspsf")
#: PSF ellipticity spread below which a population counts as round (no slope)
ROUND_PSF = 1e-4
#: subset -> fraction of the rendered images it uses (see DESIGN in the docstring)
DESIGNS = {"full": 1.0, "one orientation": 0.25, "unpaired": 0.5, "both": 0.125}


def _num(x):
    x = float(np.asarray(x))
    return x if np.isfinite(x) else None


def _clean(x):
    """JSON-safe: numpy scalars to floats, NaN and inf to None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return _num(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _pair(x):
    value, error = x
    return [_num(value), _num(error)]


def design_mask(sample: Sample, design: str) -> np.ndarray:
    """``(scene, station, object)`` records a design keeps."""
    keep = np.ones(sample.valid.shape, dtype=bool)
    if design in ("one orientation", "both"):
        keep[:, 1:, :] = False
    if design in ("unpaired", "both"):
        odd = (np.arange(keep.shape[2]) % 2).astype(bool)
        for plus, minus in PAIRS.values():
            keep[sample.scene_index(plus)][:, odd] = False
            keep[sample.scene_index(minus)][:, ~odd] = False
    return keep


def _sub(t: dict, prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in t.items() if k.startswith(prefix)}


def joint_bias(sample: Sample, njack: int = DEFAULT_NJACK, keep=None) -> dict:
    """m1, c2, m2, c1 and dm for every estimator, and their shearnet - ngmix
    differences, from one jackknife. ``keep`` restricts the records."""
    saved = sample.select
    if keep is not None:
        sample.select = {t: m & keep for t, m in saved.items()}
    try:
        blocks = _Blocks(sample.cat.n_objects, njack)
        for est in sample.estimators:
            _population_means(sample, est, blocks, prefix=f"{est}/")
        idx = {k: [sample.scene_index(s) for s in pair] for k, pair in PAIRS.items()}
        half = {k: 0.5 * (sample.cat.scenes[pair[0]][k] - sample.cat.scenes[pair[1]][k])
                for k, pair in PAIRS.items()}

        def fn(t):
            out = {}
            for est in sample.estimators:
                c = _calibrated(_sub(t, f"{est}/"), sample.step, PSF_CORRECTED[est])
                e, R = c["e"], c["R"]
                for k, a in (("g1", 0), ("g2", 1)):
                    p, q = idx[k]
                    b = 1 - a
                    out[f"{est}/m{a + 1}"] = ((e[p, a] - e[q, a])
                                             / (half[k] * (R[p, a, a] + R[q, a, a])) - 1.0)
                    out[f"{est}/c{b + 1}"] = (e[p, b] + e[q, b]) / (R[p, b, b] + R[q, b, b])
                out[f"{est}/dm"] = out[f"{est}/m2"] - out[f"{est}/m1"]
            if set(ESTIMATORS) <= set(sample.estimators):
                for q in ("m1", "c2", "m2", "c1", "dm"):
                    out[f"difference/{q}"] = out[f"shearnet/{q}"] - out[f"ngmix/{q}"]
            return out

        stats = blocks.estimate(fn)
        n = {k: int(sample.select["noshear"][i].sum()) for k, i in idx.items()}
    finally:
        sample.select = saved
    result = {"n_selected": n}
    for name, value in stats.items():
        group, q = name.split("/")
        result.setdefault(group, {})[q] = _pair(value)
    return result


def leakage_fit(sample: Sample, est: str, mask: np.ndarray, R: np.ndarray,
                njack: int = DEFAULT_NJACK) -> dict:
    """``e_i = beta_i + A_ij e^PSF_j`` over the records in ``mask``, calibrated by
    the diagonal of ``R``; see 4. in the module docstring."""
    e, p = sample.shape[est], sample.psf_g
    blocks = _Blocks(sample.cat.n_objects, njack)
    blocks.count("n", mask)
    blocks.add("e", e, mask)
    blocks.add("p", p, mask)
    blocks.add("pp", p[..., :, None] * p[..., None, :], mask)
    blocks.add("ep", e[..., :, None] * p[..., None, :], mask)
    blocks.add("Rp", sample.r_psf[est], mask)
    corrected = PSF_CORRECTED[est]
    Rdiag = np.diag(R)[:, None]
    round_psf = not mask.any() or bool(np.all(np.ptp(p[mask], axis=0) < ROUND_PSF))

    def fn(t):
        n = t["n"].sum()
        mp, me = t["p"].sum(axis=0) / n, t["e"].sum(axis=0) / n
        if round_psf:
            nan = np.full((2, 2), np.nan)
            return {"alpha": nan, "alpha_uncorrected": nan, "mean_epsf": mp,
                    "c_psf": np.zeros(2), "c_rest": me / Rdiag[:, 0]}
        cov_pp = t["pp"].sum(axis=0) / n - np.outer(mp, mp)
        cov_ep = t["ep"].sum(axis=0) / n - np.outer(me, mp)
        A = cov_ep @ np.linalg.inv(cov_pp)
        Rp = t["Rp"].sum(axis=0) / n
        alpha = (A - Rp) / Rdiag if corrected else A / Rdiag
        beta = me - A @ mp
        return {"alpha": alpha, "alpha_uncorrected": A / Rdiag, "mean_epsf": mp,
                "c_psf": alpha @ mp, "c_rest": beta / Rdiag[:, 0]}

    stats = blocks.estimate(fn)
    out = {"n_records": int(mask.sum()), "Rpsf_corrected": corrected, "round_psf": round_psf}
    for name, (value, error) in stats.items():
        out[name] = {"value": np.round(value, 8).tolist(), "error": np.round(error, 8).tolist()}
    return out


def c_decomposition(sample: Sample, njack: int = DEFAULT_NJACK) -> dict:
    """``{est: {pair: leakage_fit}}`` on the records each pair's c is measured on."""
    out = {}
    for est in ESTIMATORS:
        out[est] = {}
        for k, pair in PAIRS.items():
            R = responses(sample, est, njack=2, pair=pair)["R"][0]
            idx = [sample.scene_index(s) for s in pair]
            mask = np.zeros(sample.valid.shape, dtype=bool)
            mask[idx] = sample.select["noshear"][idx]
            out[est][k] = leakage_fit(sample, est, mask, R, njack)
    return out


def collect_run(path: Path, cut, njack: int) -> dict:
    catalog = Catalog(path)
    row = {"source": str(path.resolve()), "run_name": catalog.run_name,
           "checkpoint_sha256": catalog.header.get("CKPTSHA"), "rotations_deg":
           catalog.rotations_deg.tolist()}
    sample = Sample(catalog, list(SCENES), cut=cut, estimators=ESTIMATORS)
    row["bias"] = joint_bias(sample, njack)
    row["design"] = {}
    for design, fraction in DESIGNS.items():
        stats = joint_bias(sample, njack, keep=design_mask(sample, design))
        row["design"][design] = {"fraction_of_images": fraction, "n_selected":
                                 stats["n_selected"]}
        for est in ESTIMATORS:
            row["design"][design][est] = {
                q: {"value": stats[est][q][0], "sigma": stats[est][q][1],
                    "sigma_equal_cost": stats[est][q][1] * np.sqrt(fraction)}
                for q in ("m1", "c2", "m2", "c1")}
    for design in DESIGNS:
        for est in ESTIMATORS:
            for q, v in row["design"][design][est].items():
                full = row["design"]["full"][est][q]["sigma"]
                v["gain"] = v["sigma_equal_cost"] / full if full else None
    row["c_decomposition"] = c_decomposition(sample, njack)
    del sample

    zero = Sample(catalog, ["zero"], cut=cut, estimators=ESTIMATORS)
    rings = zero.select["noshear"].all(axis=1, keepdims=True) & zero.select["noshear"]
    station0 = np.zeros_like(rings)
    station0[:, 0] = zero.select["noshear"][:, 0]
    row["leakage"] = {}
    for est in ESTIMATORS:
        R = responses(zero, est, njack=2, pair=("zero", "zero"))["R"][0]
        ring = leakage_fit(zero, est, rings, R, njack)
        one = leakage_fit(zero, est, station0, R, njack)
        gain = (0.5 * np.asarray(one["alpha"]["error"])
                / np.where(np.asarray(ring["alpha"]["error"]) > 0,
                           np.asarray(ring["alpha"]["error"]), np.nan))
        row["leakage"][est] = {"complete rings": ring, "one orientation": one,
                               "alpha_gain": np.round(gain, 3).tolist()}
    del zero
    catalog.close()
    return row


def _gain(g) -> str:
    return "n/a" if g is None or not np.isfinite(g) else f"{g:.2f}x"


def report(data: dict) -> str:
    lines = [f"cut: {data['cut']}; {data['njack']}-block jackknife"]
    for name, row in data["runs"].items():
        if "bias" not in row:
            lines.append(f"\n{name}: not found")
            continue
        b = row["bias"]
        lines.append(f"\n{name}  ({row['run_name']}; n = {b['n_selected']})")
        for group in list(ESTIMATORS) + (["difference"] if "difference" in b else []):
            v = b[group]
            label = "SN - ngmix" if group == "difference" else group
            lines.append(
                f"  {label:10s} m1 = {1e3 * v['m1'][0]:+6.2f} +/- {1e3 * v['m1'][1]:4.2f}"
                f"  m2 = {1e3 * v['m2'][0]:+6.2f} +/- {1e3 * v['m2'][1]:4.2f}"
                f"  dm = {1e3 * v['dm'][0]:+6.2f} +/- {1e3 * v['dm'][1]:4.2f}  [1e-3]"
                f"   c2 = {1e5 * v['c2'][0]:+7.1f} +/- {1e5 * v['c2'][1]:5.1f}"
                f"  c1 = {1e5 * v['c1'][0]:+7.1f} +/- {1e5 * v['c1'][1]:5.1f}  [1e-5]")
        lines.append("  equal-cost uncertainty gain of the full design over each subset"
                     " (m1, c2):")
        for design in list(DESIGNS)[1:]:
            parts = []
            for est in ESTIMATORS:
                d = row["design"][design][est]
                parts.append(f"{est} {_gain(d['m1']['gain'])}, {_gain(d['c2']['gain'])}")
            lines.append(f"    {design:16s} " + ";  ".join(parts))
        for est in ESTIMATORS:
            lk = row["leakage"][est]
            a = lk["complete rings"]["alpha"]
            if lk["complete rings"]["round_psf"]:
                lines.append(f"  {est:8s} round PSF: no leakage slope, all of c is c_rest")
            else:
                lines.append(
                    f"  {est:8s} OLS alpha_11 = {a['value'][0][0]:+.4f} +/- {a['error'][0][0]:.4f},"
                    f" alpha_22 = {a['value'][1][1]:+.4f} +/- {a['error'][1][1]:.4f}"
                    f" (complete rings); ring gain on alpha {lk['alpha_gain'][0][0]:.2f}x,"
                    f" {lk['alpha_gain'][1][1]:.2f}x")
            for k, comp in (("g1", 1), ("g2", 0)):
                d = row["c_decomposition"][est][k]
                lines.append(
                    f"           c{comp + 1}: PSF part {1e5 * d['c_psf']['value'][comp]:+7.1f}"
                    f" +/- {1e5 * d['c_psf']['error'][comp]:5.1f}, remainder"
                    f" {1e5 * d['c_rest']['value'][comp]:+7.1f} +/- "
                    f"{1e5 * d['c_rest']['error'][comp]:5.1f} [1e-5];"
                    f" <e^PSF> = ({d['mean_epsf']['value'][0]:+.4f},"
                    f" {d['mean_epsf']['value'][1]:+.4f})")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", type=Path, help="a directory of <name>.fits, or runs/unit_tests")
    src.add_argument("--fits", type=Path, help="one merged catalog")
    p.add_argument("--names", nargs="+", default=list(DEFAULT_NAMES),
                   help="runs under --runs (default: the paper's seven)")
    p.add_argument("--out", type=Path, required=True, help="JSON; the report goes next to it")
    p.add_argument("--njack", type=int, default=DEFAULT_NJACK)
    p.add_argument("--cut", choices=("metacal", "none"), default="metacal")
    p.add_argument("--min-t-ratio", type=float, default=None)
    p.add_argument("--min-s2n", type=float, default=None)
    args = p.parse_args(argv)
    cut = cut_from_name(args.cut, args.min_t_ratio, args.min_s2n)
    data = {"cut": cut.describe() if cut else "none", "njack": args.njack, "runs": {}}
    targets = ({args.fits.stem: args.fits} if args.fits
               else {name: find_run(args.runs, name) for name in args.names})
    for name, path in targets.items():
        if path is None or not Path(path).is_file():
            print(f"{name}: no finished catalog, skipped")
            data["runs"][name] = {}
            continue
        print(f"{name}: {path}", flush=True)
        data["runs"][name] = collect_run(Path(path), cut, args.njack)
    text = report(data)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_clean(data), indent=2, allow_nan=False) + "\n")
    args.out.with_suffix(".txt").write_text(text + "\n")
    print(f"wrote {args.out} and {args.out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
