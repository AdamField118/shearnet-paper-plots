# shearnet-paper-plots

Figure-generation code for the ShearNet paper. Each subdirectory produces one
family of figures; rendered output is written to `figures/` (git-ignored, so the
repo stays free of binary churn — regenerate rather than commit).

## Manuscript figure notation

The generators apply the audited manuscript's notation to returned Matplotlib text
artists, after directly calling the upstream plotters. Numerical calculations and
the current branch's binning, corrections, and scatter rasterization are retained.
See [PAPER_FIGURES.md](PAPER_FIGURES.md) for regeneration commands and the separate
checksum-verified replay of the five current manuscript figures.

## House rule: never reimplement a plot that already exists

**Any plot one of our own repos already knows how to make is made by calling that
code, not by writing it again here.** These figures sit next to the SuperBIT
weak-lensing paper, and a second implementation of the same diagnostic is a second
thing that can silently disagree with it. Scripts in this repo are thin: they resolve
inputs, cache expensive intermediate products, and save output. The moment fitting,
colour maps, colour limits and panel layout come from upstream.

Look in this order, highest priority first, and stop at the first hit:

| | source | what it covers |
|---|---|---|
| 1 | [`s-Sayan/LITB-III-plots`](https://github.com/s-Sayan/LITB-III-plots) | the SuperBIT paper's own final figures |
| 2 | [`superbit-collaboration/superbit-lensing`](https://github.com/superbit-collaboration/superbit-lensing) | `superbit_lensing.plotter` — the pipeline's plot helpers |
| 3 | `ShearNet:research/shear_bias/plots_from_fits.ipynb` | the working notebook these runs were read with |
| 4 | *(only if 1–3 have nothing)* | write it here, and say in the docstring what you looked at |

**Use the exact implementation — never wrap it.** Call the upstream function and pass
it data; do not re-spell its styling, re-derive its fit, or hide it behind a local
shim that will drift. `results/plotstyle.py` is the shape that is allowed: it answers
an *environment* question (can TeX render here?), and every figure still calls
`pub_rc` itself.

Each script that took a plotter from one of these says so at the top of its
docstring — which level it came from, and what the higher levels turned out not to
have, so the next person does not repeat the search. `results/response_vs_snr.py` is
the worked example.

The practical consequence is that upstream's choices win even when they are
inconvenient — see the note on hard-coded colour limits under `psf/` below. If one of
those choices needs to change, change it upstream so both papers move together.

### Postprocessing returned artists

Manuscript label edits also act on the returned artists; they do not wrap or
reimplement an upstream plotter. The fit coefficients and error estimates still
come from the upstream call.

## ShearNet dependency

Most of this repo does **not** import ShearNet. One notebook does
(`architecture/draw_single_stamp.ipynb`), because it renders stamps through
ShearNet's own dataset generator rather than reimplementing the simulation.

> **Pinned ShearNet version**
>
> | | |
> |---|---|
> | repository | `s-Sayan/ShearNet` |
> | commit | **`f60d0c447c666eabdbaa388e9ec0b8be8a15bb52`** (`f60d0c4`) |
> | commit subject | *working to standardize the way we measure responses across the board* |
> | date pinned | 2026-08-27 |

Pin it explicitly before installing:

```bash
git clone https://github.com/s-Sayan/ShearNet.git
cd ShearNet
git checkout f60d0c447c666eabdbaa388e9ec0b8be8a15bb52
pip install -e .          # into the shearnet-plots env, see below
```

**Why an exact commit, not a version range.** ShearNet is not released to PyPI and
its `pyproject.toml` version (`0.1.0`) has not moved across many breaking changes to
the dataset and response APIs. The notebook depends on API that is specific and
recent — `DatasetSpec.from_config`, the `paths.*` unit-test config schema, and
per-object seeding in `generate_dataset` — so a commit hash is the only meaningful
pin. The notebook records the commit it actually ran against into every `.npz` it
writes, so a stamp file can always be traced back to the code that produced it.

When you bump the pin, update the table above and re-run the notebook: the stored
provenance and this README should never disagree.

## superbit_lensing dependency

The PSF figures import `superbit_lensing` (see the house rule above).

> **Pinned superbit-lensing version**
>
> | | |
> |---|---|
> | repository | `superbit-collaboration/superbit-lensing` |
> | commit | **`69a4e5d9812239b01c9c58bbc0cf09bf01e0508b`** (`69a4e5d`) |
> | commit subject | *long due update* |
> | date pinned | 2026-08-28 |

```bash
git clone https://github.com/superbit-collaboration/superbit-lensing.git
cd superbit-lensing
git checkout 69a4e5d9812239b01c9c58bbc0cf09bf01e0508b
pip install -e .
```

It is not on PyPI either, so the same commit-pin reasoning applies. If you would
rather not install it, point `SUPERBIT_LENSING_DIR` at the checkout and the scripts
will add it to `sys.path`:

```bash
export SUPERBIT_LENSING_DIR=/path/to/superbit-lensing
```

Its import chain pulls in several packages beyond ShearNet's own dependency list —
`psfex`, `piff`, `treecorr`, `pyregion`, `shapely`, `colossus`, `astroquery`, `ipdb`.
`psfex` is not on PyPI; install it from conda-forge (`conda install -c conda-forge
psfex`).

## Environment

One environment, `environment.yml` → **`shearnet-plots`**, covering both the plotting
stack and the simulation stack (Jupyter, GalSim, ngmix, JAX). It is a full export with
exact versions, so it reproduces a known-good solve rather than re-resolving, and it
builds from `conda-forge` without needing the Anaconda Terms of Service.

```bash
conda env create -f environment.yml
conda activate shearnet-plots
```

ShearNet and superbit_lensing are **not** in the environment file — install them
separately at the commits pinned above, so their versions stay explicit decisions.

## Figures

### `architecture/`

Run `bash architecture/render.sh` with the Typst CLI installed to render the four
ShearNet diagrams as PDF and 300 ppi PNG in `figures/`. Typst fetches the pinned
Fletcher package on first use.

| To change | Edit under `architecture/` |
| --- | --- |
| Palette, type, strokes, crop, model dimensions, or encoder/head layers | `config.typ` |
| Which stages appear and their order | `flow` in `config.typ`. Arrows, step numbers, and detail titles follow that order. |
| A forward stage's width, label, or internal drawing | The named stage in `panels/forward.typ`. Its children use local offsets. |
| A detail panel | Its file under `panels/`. Geometry is at the top. Encoder stages, fusion layers, pooling operations, and MLP layers are laid out from lists. |
| Arrow span, shaft width, tip, or edge clearance | `connector` in `config.typ`. Serial links share one physical span across panels. |
| Shared boxes, labels, and arrows | `drawing.typ` |

To add a forward stage, define its drawing function, add its width and caption
to `pipeline`, and insert its key in `flow`. To add a standalone panel, add
`panels/<name>.typ` with a `draw()` function and a matching `views` entry.
The render script discovers panel files automatically. The view sets the
minimum paper crop. Longer labels inside fixed-width boxes may need a width adjustment.

For one figure, for example:

```bash
typst compile --input panel=detail3_network architecture/shearnet.typ network.pdf
```

Run `python architecture/psf_stamp.py` to regenerate both thumbnails from the
saved 53×53 input arrays. The PSF thumbnail shows the central
33×33 pixels (set in `architecture/stamps/psf_preview_side.txt`). Both use the paper's navy–gray–gold gradient and show
individual pixels. They also share the positive-pixel log stretch from the
[LITB III Figure C1 notebook](https://github.com/s-Sayan/LITB-III-plots/blob/4712964/Appendix/C/figC2_star_psfex_ngmix.ipynb)
(`stamp_norm`), with the 1st and 99.7th percentiles computed on the positive
pixels of each displayed stamp, so they read like that figure's star and PSFEx
panels. Values below the floor, including the galaxy's negative noise pixels,
appear navy. The PSF input is rendered from PSFEx, corresponding to C1's middle panel.

For Figure 2, render the Abell 3411 PSF from the same configuration as the
elongated-PSF test and fit its pixels with ngmix EM5:

```bash
python psf/psf_em5.py --config ../ShearNet/configs/paper/unit_tests/fourth_worstpsf.yaml
```

The output is `output/paper/psf_em5.pdf`. The first two panels use one log
scale. The third shows the signed residual on a symmetric linear scale;
a PSFEx file contains no observed star cutout. Only the displayed intensities
are clipped. The script uses the same navy-to-gold map as the architecture
stamps, with increasing brightness in grayscale.

The previous Matplotlib version is in `architecture/shearnet_d4_architecture_4plots.py`.

**`draw_single_stamp.ipynb`** renders **exactly one** galaxy through ShearNet's own
`generate_dataset`, using the same PSF model, detection catalog and random seed as
the fiducial run, and saves the dirty (PSF-convolved, noisy) galaxy stamp together
with its PSF stamp to `architecture/stamps/single_stamp.npz`. Run it in the
`shearnet-plots` environment, with ShearNet installed as above.

Every simulation setting is read from a ShearNet config file
(`research/unit_tests/fourth/config.yaml` by default) via `DatasetSpec.from_config`,
the same object the training CLI builds — so the notebook cannot drift from the real
run. Set `SHEARNET_REPO` and `CONFIG_PATH` in the parameters cell to point at your
checkout; `POPULATION` chooses the training catalog/seed or the held-out eval
catalog/seed.

Two things worth knowing:

- **`samples=1` is exact, not an approximation.** `generate_dataset` seeds every
  object independently, so a one-object call returns byte-for-byte the stamp that
  object `0` of the full 300k-object run would get. The notebook asserts this at the
  end by re-rendering a larger population and comparing.
- **A missing catalog fails loudly.** ShearNet silently falls back to a *synthetic
  random* catalog when the detection catalog is absent, which would quietly yield a
  galaxy that is not from the real population. The notebook checks both the PSF model
  and the catalog exist and raises before generating.

`architecture/stamps/single_stamp.npz` is committed deliberately, so the architecture
figure can be rebuilt by anyone without ShearNet, GalSim, or cluster data access.
Re-run the notebook only when the stamp itself should change.

### `results/`

Everything here reads ShearNet's merged catalogs
(`<run>/generation-*/merged.fits`, schema `shearnet-eval` v2; ShearNet's
`docs/catalog.md` lists every column). A catalog holds raw
measurements only, so every response, cut and bias is formed here.

```bash
# the whole paper, straight from ShearNet's run directories (nothing copied);
# each unit test's newest finished generation is used
./run_all.sh --go --runs ~/weak_lensing/ShearNet/runs/unit_tests
```

| deliverable | script | sample |
|---|---|---|
| Table 2, `tab:response-diag` | `response_diagnostics.py` | cut |
| Figure 3, `fig:response_snr` | `response_vs_snr.py` | **never cut** |
| Figure 4, `fig:unit-test-bias` | `unit_test_bias.py` | cut, `R = <R^gamma> + R^S` |
| Figure 5, `fig:psf-leakage` | `psf_leakage.py` | cut, ring-complete objects; ngmix R^PSF-corrected |
| Figure 6, `fig:flux-hlr-residuals` | `flux_hlr_residuals.py` | matched original stamps, fiducial zero-shear scene, noshear cuts |
| `tab:timing` | `timing_table.py` | every observation; one stamp's inference and the metacal stamps' cost apart, then totals on a Perlmutter CPU node / one A100 with and without the stamps |

**`catalog.py`** is the only module that knows the file layout; **`shear_stats.py`**
is the only one that forms a statistic. See "The cut, the shapes and the errors"
below.

**`psf_leakage.py`** — median centred calibrated shape against PSF ellipticity,
with a fitted leakage slope α per estimator. SuperBIT's `PSFLeakagePanelMaker`
computes the bin medians, jackknife fits, and PSF-response subtraction. The input
is each estimator's ring-averaged `g_noshear` divided by its own
`R = <R^gamma> + R^S`. The paper subtracts R^PSF for ngmix only.
`--rpsf on` / `--rpsf off` applies the subtraction to both estimators or neither.
With `--rpsf paper+off`, each component panel shows ShearNet and ngmix before
and after PSF-response subtraction on the same linear shear axis. The axes
include all bin measurements and their error bars. PSF histograms are clipped to that window. `--rpsf both` draws each estimator
with and without R^PSF (four curves). `--shape noshear` draws `g_noshear`
with no response division and no R^PSF; `--shape raw` draws the uncorrected
`g_original` of both instead. `--zero-intercept` fits alpha x through the origin
(upstream's `slope_from_catalog(zero_intercept=True)`, which `make_panel` never
passes, so a subclass sets it).

**`leakage_bin_responses.py`** shows R^gamma_ii and R^PSF_ii (medians, with
standard errors) in the leakage figure's own e^PSF bins and objects, and prints
mean R^PSF_ii / R_ii: the leakage slope R^PSF predicts for the uncorrected shape.

`unit_test_bias.json` carries R_22, R^S_22 and R^PSF_11, R^PSF_22 (each estimator's
mean metacal PSF response on the selected sample) next to m and c.

**`response_vs_snr.py`** bins in S/N quantiles: it prints each bin's edges,
centre and object count and writes them to `*.bins.txt` next to the figure;
`--annotate-counts` also writes the counts on the figure.

**`make_fixture.py`** writes a small catalog in the real schema with *known injected
answers* — responses, PSF leakage, and an S/N that depends on the measured shape so
that the cut has a large selection response. `test_shear_stats.py` checks that the
statistics recover them: m is the injected value only once `R^S` is included.

```bash
python make_fixture.py -o /tmp/fixture.fits --n 60000
python unit_test_bias.py --runs /tmp --out /tmp/bias.pdf   # with /tmp/fourth.fits etc.
```

### `psf/`

**`psf_properties.py`** reproduces **Figure C4** of the SuperBIT weak-lensing paper
for the PSF ShearNet is trained on: a 3×3 grid of $(e_1, e_2, T)$ columns against
observed-PSFEx / ngmix-EM5-model / residual rows, over CCD coordinates.

Per the house rule, it calls `superbit_lensing.em5.compute_em5_psfex_maps` and
`superbit_lensing.em5.plot_em5_psfex_maps`. The grid sampling, adaptive-moment and
EM5 fits, colour maps, colour limits and layout are all upstream's; this script only
resolves the PSF path, caches, and saves.

```bash
cd psf

# take the PSF from a ShearNet config (reads paths.psfex_model_file)
python psf_properties.py --config ~/ShearNet/research/unit_tests/fourth/config.yaml \
                        --cache maps/fiducial.npz

# or point straight at a model
python psf_properties.py --psf /path/to/model.psf --cache maps/fiducial.npz

# replot from the cache; no refitting
python psf_properties.py --cache maps/fiducial.npz
```

Reading the PSF path from the ShearNet config keeps the figure tied to the PSF the
network actually saw, rather than a path copied by hand.

Two things worth knowing:

- **The fit is the slow part.** It fits adaptive moments *and* an EM5 mixture at every
  grid point — minutes at the default `--step 200` on a 9600×6400 detector. Always
  pass `--cache`; replots are then instant. `psf/maps/` is git-ignored, since the maps
  are deterministic given a `.psf` file.
- **The colour limits are hard-coded upstream** at $|e| \le 0.06$, $|\delta e| \le
  0.015$, $|\delta T| \le 0.005$, tuned to the SuperBIT survey PSF. A PSF with
  stronger ellipticity will saturate them and show flat blocks of colour. This script
  deliberately does not override that — if the limits need to change, change them in
  `superbit_lensing` so this figure and the SuperBIT paper stay consistent.

## House rule: never reimplement a plotter, never wrap one

Precedence for anything that draws or fits:

1. **`s-Sayan/LITB-III-plots`** -- if it has a plotter for what we need, use that.
2. **`superbit_lensing.plotter`** -- otherwise, use theirs.
3. Only if neither has it, build it here.

Use the **exact** imported function. Not a copy, not a reimplementation, and not
a local wrapper under a different name -- call theirs at the call site, so what
reaches the page is what they maintain.

### Survey, LITB-III-plots @4712964

It is a notebook repo: every figure is drawn inline and its `def`s are local to
one notebook, so nothing is importable. Its three `.py` modules cover PSF
spatial maps (`sec3/sec3.2/psf_analysis_functions.py`), number density
(`sec4/sec4.4/number_density.py`) and a footprint
(`sec2/sec2.3/fig2_target_footprints.py`) -- none of which this paper plots. Its
shear-bias figure (`sec5/fig19_shear_bias.ipynb`) measures bias from a
tangential-shear radial profile, a different quantity from the pair-matched ring
`m` here.

Where it draws what we draw, it imports from `superbit_lensing`
(`plot_psf_leakage_comparison`, `PSFLeakagePanelMaker`, `pub_rc`). So the chain
resolves there, which is what this repo already calls.

| what | who draws it |
|---|---|
| `fig:psf_leakage` | `superbit_lensing.plotter.PSFLeakagePanelMaker`, `save_all_panels_to_fits`, `plot_psf_leakage_comparison` |
| `fig:response_snr` | no plotter in either repo; axes here, `pub_rc` for styling |
| `fig:unit-test-bias` | no plotter in either repo; bars here |
| the cut and `R^S` | `superbit_lensing.diagnostics.compute_R_S` is the recipe `shear_stats` follows |

`results/plotstyle.py` is NOT a styling wrapper: figures call `pub_rc` directly,
and that module answers only whether the local TeX can render.

## The cut, the shapes and the errors

All of it is in `results/shear_stats.py`, written down once.

**The cut** is on **ngmix's own Gaussian fit**, product by product:
`flags_t == 0`, `T_t / T_PSF,t > 0.5` and `s2n_t > 10`, where `t` is a metacal product
(`noshear`, `1p`, `1m`, `2p`, `2m`), and `T`, `s2n` are the `NGMIX` columns with that
suffix. `T_PSF,t` is an adaptive-moment trace of a PSF stamp, the `Tpsf`
superbit-lensing's `ngmix_fit.py` writes. Catalogs whose header has
`TPSFDEF = 'superbit'` carry it per product as superbit-lensing measures it
(`noshear` on the original PSF, each sheared product on its own reconvolution PSF), and
each product is cut on its own, as its `compute_R_S` does. Older catalogs are cut on
`STAMP.psf_T_admom`, the original PSF's, for every product; their `NGMIX.Tpsf_t` is not
read (in the oldest it is the em5 mixture's unweighted second moment, ~8x the PSF's
size, which kept only 4–7% of galaxies). Never the truth radius, the stamp S/N
or a catalog proxy. The same ngmix-defined sample is used for both estimators.

**Where it acts** — only where m, c and R are formed, per applied-shear population,
as SuperBIT's `compute_R_S` does:

* the sample is the `noshear` selection of the population;
* `<R^gamma>` is averaged over it;
* `R^S[:, j] = (<e>_{S(jp)} - <e>_{S(jm)}) / (2 step)`, with `S(1p)` the cut on the
  `1p` product's fit and `e` the estimator's unsheared shape;
* m and c (Equation 3) are calibrated by `R = <R^gamma> + R^S`.

Each population is selected on its own, as a survey would be, and `R^S` corrects
for the shear dependence of that selection. On the fixture, leaving `R^S` out biases
m by about -0.15; with it m is the injected value.

Figure 3 is never cut, because it is what motivates the cut. Its S/N axis is ngmix's
`s2n_noshear`, the quantity the cut is placed on.

**The shapes, and R^PSF.** Both estimators are calibrated the same way: the shape
is `g_noshear` (the estimator on metacal's noshear image), divided by its own
`R = <R^gamma> + R^S`. The paper also applies PSF-response subtraction to ngmix; applying it to
ShearNet increased its fiducial leakage, so the network is shown without it (`PSF_CORRECTED` in `shear_stats.py`).
The bias figure's JSON records each estimator with the other choice too
(`other_Rpsf`): the correction has to improve ngmix, and it shows what it would
do to ShearNet. It has to be the noshear shape, because
`R^gamma` and `R^PSF` describe the estimator on reconvolved images: ShearNet's
`g_original` responds ~2% more than that, and calibrating it by the metacal R
left m1 = +0.019 in UT1.

* For m and c the PSF correction is the population
  one, `<e> - <R^PSF><e^PSF>` (`e^PSF` = `STAMP.psf_g`); for Figure 5 it is
  `superbit_lensing`'s per-object one, `e - R^PSF e^PSF` with `R^PSF` the mean in
  each `e^PSF` percentile bin (LITB III Appendix D). Either way the shape is
  `(e - R^PSF e^PSF) / R`, LITB III Eq. 24's order.

LITB III's Eq. 24 also subtracts the additive term `<c_gamma>`; these scripts do
not (yet).

**The errors.** Delete-one-block jackknife over **objects** (20 contiguous blocks of
catalog rows): each sample drops the block from every scene and every ring station
and re-forms the whole statistic, `R^S` and the ratio included. So the
shape/response covariance, the ±γ pairing and the correlation of rotated copies of a
galaxy are carried, the same way for both estimators. Figure 5's slope errors are
`PSFLeakagePanelMaker`'s own 30-sample jackknife.

### Flux and half-light radius (Figure 6)

To generate just the residual figure from fiducial UT4:

```bash
python results/flux_hlr_residuals.py --runs ~/weak_lensing/ShearNet/runs/unit_tests \
  --out output/paper/flux_hlr_residuals.pdf
```

Each point entering the histograms is one zero-shear stamp that passes the
shared noshear cuts and has usable measurements for both estimators. Flux is
compared with the injected total counts; radius is compared with the injected
circularized half-light radius in arcsec. For ngmix this is the equal-area
half-light radius of the fitted Gaussian, not its major-axis radius or its RMS
width. A residual is predicted − true. A strip above each histogram marks, per estimator,
the median, the mean and the central 68% of the residuals (the 1σ region); the
script prints those numbers and the RMSE. `--flux-unit counts|nJy|mag` sets the
flux panel's unit (nJy = counts × 2.943; mag = −2.5 log10(counts) + 30.228). The median absolute fractional errors include the histogram tails. Copy both
`flux_hlr_residuals.pdf` and `flux_hlr_residuals.tex` into the paper's `figures/`
directory; the TeX fragment quotes the measured flux errors in the text.

### PSF ellipticities in the leakage sample

With both completed UT4 catalogs under `--runs` (named `fourth` and
`fourth_worstpsf`), `run_all.sh` writes the two three-curve leakage figures. To draw just these figures from explicit catalogs:

```sh
python results/psf_leakage.py --fits evaluations/fourth.fits \
  --abell3411 evaluations/fourth_worstpsf.fits --rpsf paper+off \
  --format pdf --out output/paper/psf_leakage_distribution
```

Copy `psf_leakage_distribution.pdf` and `worstpsf/psf_leakage_distribution.pdf` from the output directory to the corresponding
paths under the manuscript's `figures/`. Each zero-shear catalog row contributes
one PSF pair after every ring orientation has passed the common leakage selection.
The gray histogram in each leakage panel is scaled to its own peak; it has no
shear units. The paired corner plot uses common bins and divides each field's
counts by its own sample size. Its Pearson coefficients describe these selected
evaluation samples, not the training catalogs or independent draws from the sky.

For internal validation, generate the corner plot independently from the same catalogs:

```bash
python results/psf_corner.py --runs ../ShearNet/runs/unit_tests --out output/paper/psf_ellipticity_corner.pdf
```

This reads the zero-shear sample in batches with `fitsio` (included in the plotting environment) without rerunning any fits. Empty corner bins are white; higher densities darken from pale gold to navy. The full
driver also releases each field's fit process before starting the next.
