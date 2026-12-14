"""Flux and circularized half-light-radius residuals on the original UT4 stamps.

The signed histograms follow ShearNet's notebooks/comparison.ipynb (1bea72b).
Compare the same selected zero-shear stamps in both panels, before metacalibration.
A residual is predicted - true. A strip above each histogram marks, per
estimator, the median, the mean and the central 68% of the residuals (the
1 sigma region, 15.9th to 84.1th percentile); those numbers and the RMSE are
printed, not drawn. --flux-unit draws and prints the flux residual in counts,
nJy (F_nu = counts x 2.943) or magnitudes (m = -2.5 log10(counts) + 30.228, so
the residual is -2.5 log10(pred / true); stamps where either estimator's flux
is not positive have no magnitude and are left out of that panel).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import yaml

from catalog import Catalog, find_run
from paper_colors import COLORS
from shear_stats import PAPER_CUT, cut_from_name, ngmix_passes, read_tpsf

MARKERS = {"shearnet": "o", "ngmix": "^"}
LINES = {"shearnet": "-", "ngmix": "--"}
NAMES = {"shearnet": "ShearNet", "ngmix": "ngmix"}
ONE_SIGMA = (15.865, 84.135)  # percentiles bounding the central 68.27%
NJY_PER_COUNT = 2.943
MAG_ZEROPOINT = 30.228  # cancels in a magnitude residual
FLUX_LABELS = {"counts": "Flux residual [counts]", "nJy": "Flux residual [nJy]",
               "mag": "Magnitude residual [mag]"}


def gaussian_hlr(T, g):
    """Area-equivalent Gaussian HLR from its trace and reduced ellipticity."""
    norm2 = np.sum(g * g, axis=-1)
    valid = np.isfinite(norm2) & (norm2 < 1) & np.isfinite(T) & (T > 0)
    radius = np.full(T.shape, np.nan)
    # T = a^2 + b^2; (1-|g|^2)/(1+|g|^2) = 2ab/T.
    radius[valid] = np.sqrt(np.log(2) * T[valid] * (1 - norm2[valid]) / (1 + norm2[valid]))
    return radius


def residuals(cat, cut=PAPER_CUT, chunk=4096):
    """Return matched (stamp, quantity) residuals and truth, keeping scalar columns only."""
    cfg = yaml.safe_load(cat.key_values("CONFIG")["evaluation"])
    model = cfg["evaluation"]["ngmix"]["gal_model"]
    if model != "gauss":
        raise ValueError(f"expected a Gaussian ngmix galaxy fit for the radius conversion; got {model!r}")
    parts = []
    for start in range(0, cat.n_objects, chunk):
        rows = slice(start, start + chunk)

        def read(table, names):
            return cat.columns(table, names, ["zero"], objects=rows)

        truth = read("TRUTH", ["flux_model", "hlr"])
        sn = read("SHEARNET", ["flags_original", "flux_original", "hlr_original"])
        columns = ["flags_original", "flux_original", "T_original", "g_original"]
        if cut is not None:
            columns += ["flags_noshear", "T_noshear", "s2n_noshear"]
        ng = read("NGMIX", columns)
        ok = (sn["flags_original"] == 0) & (ng["flags_original"] == 0)
        if cut is not None:
            psf_T = read_tpsf(cat, ["zero"], ["noshear"], objects=rows)["noshear"]
            ok &= ngmix_passes(ng, "noshear", cut, psf_T)
        target = np.stack((truth["flux_model"], truth["hlr"]), axis=-1)
        pred_sn = np.stack((sn["flux_original"], sn["hlr_original"]), axis=-1)
        pred_ng = np.stack((ng["flux_original"], gaussian_hlr(ng["T_original"], ng["g_original"])),
                           axis=-1)
        ok &= np.all((target > 0) & np.isfinite(target) & np.isfinite(pred_sn)
                     & np.isfinite(pred_ng), axis=-1)
        if ok.any():
            target = target[ok]
            parts.append((pred_sn[ok] - target, pred_ng[ok] - target, target))
    if not parts:
        raise ValueError("no matched zero-shear stamps survive the requested selection")
    return tuple(np.concatenate(group) for group in zip(*parts))


def summary(residual):
    """Mean, median, central-68% bounds, sigma_68 and RMSE of one residual column."""
    lo, median, hi = np.percentile(residual, [ONE_SIGMA[0], 50, ONE_SIGMA[1]])
    return {"mean": float(np.mean(residual)), "median": float(median), "lo": float(lo),
            "hi": float(hi), "sigma68": float((hi - lo) / 2),
            "rmse": float(np.sqrt(np.mean(residual ** 2)))}


def flux_residuals(sn, ng, truth, unit="counts"):
    """Both estimators' flux residuals (predicted - true) in ``unit``."""
    flux = truth[:, 0]
    if unit == "counts":
        return sn[:, 0], ng[:, 0]
    if unit == "nJy":
        return NJY_PER_COUNT * sn[:, 0], NJY_PER_COUNT * ng[:, 0]
    if unit != "mag":
        raise ValueError(f"unknown flux unit {unit!r}")
    ok = (sn[:, 0] + flux > 0) & (ng[:, 0] + flux > 0)

    def mag(counts):
        return -2.5 * np.log10(counts) + MAG_ZEROPOINT

    return tuple(mag(r[ok, 0] + flux[ok]) - mag(flux[ok]) for r in (sn, ng))


def plot(sn, ng, truth, flux_unit="counts"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), layout="constrained")
    axes[0].set_ylabel("Stamps per bin")
    panels = (flux_residuals(sn, ng, truth, flux_unit), (sn[:, 1], ng[:, 1]))
    for i, (ax, xlabel, (r_sn, r_ng)) in enumerate(zip(
        axes, (FLUX_LABELS[flux_unit], "Half-light radius residual [arcsec]"), panels,
    )):
        lo, hi = np.percentile(np.r_[r_sn, r_ng], [1, 99])
        lo, hi = min(lo, 0.), max(hi, 0.)
        padding = .025 * (hi - lo) if hi > lo else np.finfo(float).eps
        edges = np.linspace(lo - padding, hi + padding, 51)
        ax.axvline(0, color=".3", ls=":", lw=.9, zorder=3)
        peak = 0.0
        for values, est in ((r_sn, "shearnet"), (r_ng, "ngmix")):
            counts = np.histogram(values, bins=edges)[0] / len(values)
            ax.stairs(counts, edges, fill=True, color=COLORS[est], alpha=.6, lw=0)
            ax.stairs(counts, edges, color=COLORS[est], linestyle=LINES[est], lw=1.4)
            peak = max(peak, counts.max())
        # one strip per estimator above the histograms: the bar spans the central
        # 68% of the residuals, the open diamond is the mean, the marker the median
        for row, (values, est) in enumerate(((r_sn, "shearnet"), (r_ng, "ngmix"))):
            s = summary(values)
            y = peak * (1.1 + .11 * row)
            bar = ax.errorbar(s["median"], y,
                              xerr=[[s["median"] - s["lo"]], [s["hi"] - s["median"]]],
                              fmt="none", ecolor=COLORS[est], elinewidth=1.8, capsize=2.5,
                              capthick=1.4)
            bar[2][0].set_linestyle(LINES[est])
            ax.plot(s["mean"], y, "D", mfc="white", mec=COLORS[est], mew=1.3, ms=6.5, zorder=4)
            ax.plot(s["median"], y, MARKERS[est], color=COLORS[est], ms=4.5, zorder=5)
        ax.set(xlabel=xlabel, xlim=(edges[0], edges[-1]), ylim=(0, peak * 1.3))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", color=".88", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if i == 0 and flux_unit != "mag":
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    handles = [Patch(facecolor=to_rgba(COLORS[est], .6), edgecolor=COLORS[est],
                     linestyle=LINES[est], lw=1.4) for est in ("shearnet", "ngmix")]
    labels = [NAMES["shearnet"], NAMES["ngmix"]]
    marks = [Line2D([], [], color=".35", marker="o", ls="none", ms=4.5),
             Line2D([], [], color=".35", marker="D", mfc="white", mew=1.3, ls="none", ms=6),
             Line2D([], [], color=".35", marker="|", ms=7, mew=1.4, lw=1.8)]
    axes[0].legend(handles + marks, labels + ["median", "mean", "central 68%"],
                   # a flux underestimate is a negative flux but a positive magnitude
                   # residual, so the empty side of the flux panel swaps
                   loc="center right" if flux_unit == "mag" else "upper left",
                   frameon=False, fontsize=8, handlelength=1.8,
                   borderaxespad=.2, labelspacing=.3)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fits", type=Path, help="merged fiducial UT4 catalog")
    source.add_argument("--runs", type=Path, help="find the completed fourth run here")
    p.add_argument("--cut", choices=("metacal", "none"), default="metacal")
    p.add_argument("--min-t-ratio", type=float)
    p.add_argument("--min-s2n", type=float)
    p.add_argument("--flux-unit", choices=tuple(FLUX_LABELS), default="counts",
                   help="unit of the flux residual (default counts)")
    p.add_argument("--out", type=Path, default=Path("output/paper/flux_hlr_residuals.pdf"))
    args = p.parse_args(argv)
    path = args.fits or find_run(args.runs, "fourth")
    if path is None:
        p.error(f"no completed fourth catalog under {args.runs}")
    cut = cut_from_name(args.cut, args.min_t_ratio, args.min_s2n)
    with Catalog(path) as cat:
        sn, ng, truth = residuals(cat, cut)
    fig = plot(sn, ng, truth, args.flux_unit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"{path}: {len(truth)} paired zero-shear stamps")
    flux = dict(zip(("ShearNet", "ngmix"), flux_residuals(sn, ng, truth, args.flux_unit)))
    if args.flux_unit == "mag":
        print(f"magnitudes: {len(truth) - len(flux['ShearNet'])} stamps with a non-positive "
              "predicted flux (either estimator) left out of the flux panel")
    for name, r in (("ShearNet", sn), ("ngmix", ng)):
        frac_flux, frac_hlr = 100 * np.median(np.abs(r) / truth, axis=0)
        print(f"{name}: median absolute fractional error: flux {frac_flux:.4g}%, "
              f"HLR {frac_hlr:.4g}%")
        for quantity, values in ((f"flux [{args.flux_unit}]", flux[name]),
                                 ("HLR [arcsec]", r[:, 1])):
            s = summary(values)
            print(f"  {quantity}: mean {s['mean']:+.4g}, median {s['median']:+.4g}, central 68% "
                  f"[{s['lo']:+.4g}, {s['hi']:+.4g}] (sigma_68 {s['sigma68']:.4g}), "
                  f"RMSE {s['rmse']:.4g}")
    # Both journal versions quote this same measurement; changing the sample
    # changes the sentence as well as the figure.
    fs, fn = (100 * np.median(np.abs(r[:, 0]) / truth[:, 0]) for r in (sn, ng))
    sentence = (rf"The median absolute fractional flux error is {fs:.3g}\% for "
                rf"\textsc{{ShearNet}} and {fn:.3g}\% for \textsc{{ngmix}}.")
    args.out.with_suffix(".tex").write_text(sentence + "\n", encoding="utf-8")
    print(f"wrote {args.out} and {args.out.with_suffix('.tex')}")


if __name__ == "__main__":
    main()
