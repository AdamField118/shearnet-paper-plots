"""Cut sweep: R^S_11, m1 and c2 against the T/Tpsf threshold, at a fixed S/N cut.

    python cut_sweep.py --runs ~/weak_lensing/ShearNet/runs/unit_tests --run third fourth \
        --out ../output/cut_sweep.pdf
    python cut_sweep.py --runs ~/weak_lensing/ShearNet/runs/unit_tests --run fourth \
        --min-s2n 5 --out ../output/cut_sweep_ut4_s2n5.pdf

One column per run, on the g1 pair (``shear_stats.shear_bias``, jackknife
errors). ``none`` is no cut at all; each threshold ``t`` is the paper cut's form
with ``T/Tpsf > t`` and ``s2n > --min-s2n``, applied the metacal way (noshear fit
for the sample, each sheared product's own fit for R^S) with each product's
``Tpsf`` as :func:`shear_stats.read_tpsf` reads it. ngmix is R^PSF-corrected and
ShearNet is not, as in the paper. Above each column: the fraction of measurable
records the noshear cut keeps. A JSON of every number is written next to the
figure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from catalog import Catalog, find_run
from paper_colors import COLORS
from shear_stats import (ESTIMATORS, G1_PAIR, SELECTION_TYPES, Sample, SelectionCut,
                         ngmix_passes, read_tpsf, shear_bias)

NAMES = {"shearnet": "ShearNet", "ngmix": "ngmix"}
STYLE = {"shearnet": dict(marker="o", ls="-"), "ngmix": dict(marker="^", ls="--")}
#: (key in shear_bias, label, scale)
PANELS = (("RS_aa", r"$R^{\rm S}_{11}$", 1.0), ("m", r"$m_1$ $(10^{-3})$", 1e3),
          ("c", r"$c_2$ $(10^{-5})$", 1e5))


def run_label(name):
    base, _, variant = name.partition("_")
    label = {"first": "UT1", "second": "UT2", "third": "UT3", "fourth": "UT4"}.get(base, base)
    extra = {"worstpsf": "Abell 3411 PSF", "gaussgal": "Gaussian galaxies"}.get(variant, variant)
    return f"{label} ({extra})" if variant else label


def sweep(path, thresholds, min_s2n, njack):
    """Every number of one column: ``{"rows": [{threshold, kept, estimators}]}``."""
    scenes = list(G1_PAIR)
    with Catalog(path) as cat:
        sample = Sample(cat, scenes, cut=None)
        ngmix = cat.columns("NGMIX", [f"{q}_{t}" for t in SELECTION_TYPES
                                      for q in ("T", "s2n", "flags")], scenes)
        Tpsf = read_tpsf(cat, scenes)
        rows = []
        for threshold in [None] + list(thresholds):
            if threshold is None:
                sample.select = {t: sample.valid for t in SELECTION_TYPES}
            else:
                cut = SelectionCut(min_t_ratio=threshold, min_s2n=min_s2n)
                sample.select = {t: sample.valid & ngmix_passes(ngmix, t, cut, Tpsf[t])
                                 for t in SELECTION_TYPES}
            row = {"threshold": threshold,
                   "kept": float(sample.select["noshear"].sum() / sample.valid.sum()),
                   "estimators": {}}
            for est in ESTIMATORS:
                b = shear_bias(sample, est, njack)
                row["estimators"][est] = {key: [float(b[key][0]), float(b[key][1])]
                                          for key, _, _ in PANELS}
            rows.append(row)
        return {"run": cat.run_name, "source": str(Path(path).resolve()),
                "tpsf": cat.header.get("TPSFDEF", "STAMP.psf_T_admom"), "rows": rows}


def draw(columns, min_s2n):
    with plt.rc_context({"font.family": "DejaVu Serif", "font.size": 11,
                         "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(len(PANELS), len(columns), sharex=True, sharey="row",
                                 figsize=(4.6 * len(columns) + 0.6, 8.2), squeeze=False,
                                 layout="constrained")
        for j, (label, column) in enumerate(columns):
            rows = column["rows"]
            x = np.arange(len(rows))
            for i, (key, ylabel, scale) in enumerate(PANELS):
                ax = axes[i, j]
                for k, est in enumerate(ESTIMATORS):
                    y = np.array([r["estimators"][est][key] for r in rows]) * scale
                    ax.errorbar(x + (k - 0.5) * 0.06, y[:, 0], yerr=y[:, 1], color=COLORS[est],
                                mfc="white", mew=1.4, ms=7, lw=1.8, capsize=3, elinewidth=1.4,
                                label=NAMES[est], **STYLE[est])
                if key != "RS_aa":
                    ax.axhline(0, color="0.4", lw=0.8, zorder=0)
                if j == 0:
                    ax.set_ylabel(ylabel)
            top = axes[0, j]
            top.set_title(label, pad=18)
            for xi, r in zip(x, rows):
                top.text(xi, 1.02, f"{100 * r['kept']:.0f}%", transform=top.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=9)
            bottom = axes[-1, j]
            bottom.set_xticks(x, ["none"] + [f"{r['threshold']:g}" for r in rows[1:]])
            bottom.set_xlabel(r"$T/T_{\rm PSF}$ threshold")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False,
                   title=f"S/N > {min_s2n:g}; fraction kept above each column")
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, required=True,
                   help="a directory of <name>.fits, or ShearNet's runs/unit_tests")
    p.add_argument("--run", nargs="+", default=["third", "fourth"])
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.75, 1.0])
    p.add_argument("--min-s2n", type=float, default=10.0)
    p.add_argument("--njack", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    columns = []
    for name in args.run:
        path = find_run(args.runs, name)
        if path is None:
            p.error(f"no completed {name} catalog under {args.runs}")
        column = sweep(path, args.thresholds, args.min_s2n, args.njack)
        columns.append((run_label(name), column))
        print(f"{name}: {path}  (T_PSF from {column['tpsf']})")
        for r in column["rows"]:
            t = "none" if r["threshold"] is None else f"T/Tpsf > {r['threshold']:g}"
            print(f"  {t:13s} kept {100 * r['kept']:5.1f}%  " + "  ".join(
                f"{NAMES[e]}: m1 {1e3 * v['m'][0]:+6.2f}+/-{1e3 * v['m'][1]:4.2f}e-3 "
                f"c2 {1e5 * v['c'][0]:+7.1f}+/-{1e5 * v['c'][1]:4.1f}e-5 "
                f"R^S {v['RS_aa'][0]:+.4f}" for e, v in r["estimators"].items()))
    fig = draw(columns, args.min_s2n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    data = {"min_s2n": args.min_s2n, "thresholds": args.thresholds, "njack": args.njack,
            "runs": {name: column for name, (_, column) in zip(args.run, columns)}}
    args.out.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
