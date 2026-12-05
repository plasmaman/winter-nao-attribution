# Reconstructing winter NAO variability

Analysis code accompanying the manuscript *Reconstructing Winter NAO Variability from Oceanic, Stratospheric, and Cryospheric Drivers*. The analysis covers 47 winters, from 1979/80 to 2025/26. It is retrospective statistical attribution, not a validated forecasting model.

## Installation

Use a Python 3 environment (Python 3.12 is suitable; the numerical tests were run with Python 3.13). Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The original figures use Source Sans 3. Install it on your system if exact typography is desired; otherwise the code uses DejaVu Sans. Cartopy may download Natural Earth coastline/land data the first time the map is generated.

## Input data

The script expects ERA5 monthly means in NetCDF format, using the file layout of the original analysis. Obtain the data from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/). The ERA5 files themselves and the original download script are not included here.

| Variable | Months | File pattern (month substituted) |
|---|---|---|
| Mean sea level pressure (`msl`, Pa) | DJF | `era5_area*month=MM*_sfc2.nc` |
| Geopotential (`z`, m² s⁻²), 50 hPa | NDJF | `era5_area*month=MM*_plev4.nc` |
| Sea surface temperature (`sst`, K) | SON and NDJ | `era5_area*month=MM*_sfc2.nc` |
| Sea ice concentration (`siconc`, fraction) | SON | `era5_area*month=MM*_sic.nc` |

Files may contain multiple years and be split across multiple files, but must contain exactly one record per required calendar year/month. Required coordinates: `valid_time`, `latitude`, `longitude`, and `pressure_level` (or `level`) for geopotential. Longitude must use the −180 to 180 convention, and the grids must match across the months used for a seasonal mean. The code checks these conditions. Use the original spatial resolution and preprocessing when reproducing the manuscript. The seasonal means use fixed month-length weights (February = 28.25 days), as in the original script. The year label denotes the December year: January and February are selected from the following calendar year.

## Run

Run from this directory, with the path to your ERA5 files:

```bash
python attr3_clean.py --data-dir /path/to/era5 --output-dir results
```

**Before publication, confirm the BKS region.** The supplied `attr3.py` uses 65–85°N, 10–100°E. The manuscript version provided states 70–85°N, 20–90°E. The default (`--bks-region original`) retains the active code's region. To use the manuscript definition:

```bash
python attr3_clean.py --data-dir /path/to/era5 --bks-region manuscript --output-dir results_manuscript
```

Compare both runs against the exact results in the submitted manuscript before selecting the release configuration.

Once `indices.csv` has been generated, the regression, tables and five non-map figures can be reproduced without the gridded ERA5 data. The map (`patterns.png`) requires the original fields. Publish the full-precision `indices.csv` from the verified run alongside the code to make the analysis easy to reproduce.

```bash
python attr3_clean.py --indices results/indices.csv --output-dir results_from_indices
```

Reduced models (separate output directories avoid overwriting the full model):

```bash
python attr3_clean.py --indices results/indices.csv --exclude ENSO IOD --output-dir results_extratropical
python attr3_clean.py --indices results/indices.csv --exclude ENSO --output-dir results_without_enso
python attr3_clean.py --indices results/indices.csv --exclude SPV --output-dir results_without_spv
```

By default, each permutation test uses 100,000 permutations and random seed 42, preserving the order of the original two sets of tests. For a quick smoke test only, add `--n-perm 1000`; use the default for published results. Use `--no-figures` for numerical outputs only.

## Outputs

- `indices.csv`: full-precision standardized indices (N34 = ENSO; DMI = IOD).
- `model_summary.csv`, `regression.csv`, `correlations.csv`: overall fit, coefficients, residual variances and usefulness metrics, and pairwise correlations.
- `annual_attribution.csv` and `annual_attribution_sorted.csv`: individual contributions, reconstructed NAO, signed error (reconstructed minus observed), coherence and total magnitude. The sorted version corresponds to the appendix table ordering.
- `periods.csv`: the three subperiod fits, including the terms of the ΔR² decomposition.
- `quadrants.csv`, `permutation_tests.csv`: group means/counts, one-sided p-values and Holm decisions (two tests per family).
- `attr.png`, `error_bins.png`, `coherence_magnitude.png`, `b_delta_r2_periods.png`, `patterns.png`, `timeseries.png`: the six manuscript figures.
- `run_config.json`: selected BKS bounds (ERA5 mode), driver exclusions, permutation settings and error-bin convention.

## Code organization and changes from the research script

`attr3_clean.py` contains data loading, index construction, statistical analysis and the command-line entry point. `figures.py` contains the plotting functions. The `analyze_attribution_2` function remains the analysis entry point, but now accepts the indices as a DataFrame and returns results as a dictionary. The original unit-weight regression is expressed directly as ordinary least squares. The full-period reconstruction excludes the near-zero intercept, and the subperiod fits include an intercept. Each ΔR² is checked against the analytical decomposition. No private utilities, machine-specific paths, pickle caches, inactive experiments or forecast code are required. Tables are written as CSV rather than as hard-coded LaTeX strings.

The original error-bin plot uses `np.digitize` with the maximum observed absolute NAO as its final bin edge. This excludes the maximum from all six plotted bins. To preserve the original figure, that behavior is retained by default. Use `--include-max-error-bin` to include the maximum in the last bin; this affects Figure 2 only. Check which convention is appropriate for the final manuscript before releasing the code.

The fixed spatial mask for the BKS SIC average includes only points with positive time-mean SIC. The NASG averages use a per-winter NaN mask. These are intentional retentions of the original implementation. Data selection now uses actual timestamps rather than offsets from 1940. The code is scoped to the final five-driver model, its reduced variants and the three study periods; it does not reproduce every exploratory sensitivity experiment (e.g., Walsh data, snow cover, alternative SST EOFs or prediction experiments) from the original file.

## Verification before release

```bash
python -m unittest -v test_attribution
```

The five synthetic tests check winter alignment, the SIC mask, regression/usefulness, Holm correction and numerical outputs. The non-map plotting routines were smoke-tested on synthetic indices using a substitute colormap. Full ERA5 inputs and the EOF, Cartopy and cmcrameri packages were not available in the cleanup environment, so end-to-end reproduction of the manuscript numbers and map has not yet been verified.

Before uploading to GitHub, run with the original ERA5 files, verify the index time series, coefficients, R², permutation p-values, subperiod tables and all figures against the submitted version, then archive the exact dependency versions (`python -m pip freeze`) from the verified environment. Add the final manuscript citation and a license of your choice after checking your institution's requirements. No license has been selected on your behalf.
