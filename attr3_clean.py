"""Reconstruct winter NAO variability from five ERA5 driver indices.

Winter years refer to the year in which December occurs (1979 = 1979/80).
Run this file with --help for input paths and analysis options.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import detrend
from scipy.stats import linregress, pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

START_YEAR = 1979
END_YEAR = 2025
NAO_MONTHS = (12, 1, 2)
SPV_MONTHS = (11, 12, 1, 2)
AUTUMN_MONTHS = (9, 10, 11)
ENSO_MONTHS = (11, 12, 1)
DAYS_PER_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
PERIODS = ((1979, 1993), (1994, 2009), (2010, 2025))
REGIONS = {
    'NAO': ((20, 80), (-90, 40)),
    'SPV': ((60, 90), (-180, 180)),
    'north_box': ((50, 60), (-70, 10)),
    'south_box': ((35, 45), (-70, 10)),
    'IOD_W': ((-10, 10), (50, 70)),
    'IOD_E': ((-10, 0), (90, 110)),
}
# The active bounds in the supplied attr3.py differ from those in the manuscript.
BKS_REGIONS = {
    'screen': ((65, 85), (10, 100)),
    'manuscript': ((70, 85), (20, 90)),
}
DRIVERS = ('SPV', 'NASG', 'BKS SIC', 'N34', 'DMI')
LABELS = {'N34': 'ENSO', 'DMI': 'IOD'}


class ERA5:
    """Read monthly ERA5 NetCDF files in the original download layout.

    Each file must have valid_time, latitude and longitude coordinates;
    pressure-level files also have pressure_level or level (hPa).
    Select winters by actual timestamps, not by positional offsets.
    """

    def __init__(self, data_dir, start_year=START_YEAR, end_year=END_YEAR):
        self.data_dir = Path(data_dir)
        self.years = np.arange(start_year, end_year + 1)

    def files(self, var, month):
        suffix = {
            'msl': 'sfc3' if 3 <= month <= 7 else 'sfc2',
            'sst': 'sfc3' if 3 <= month <= 7 else 'sfc2',
            'siconc': 'sic',
            'z': 'plev4',
        }[var]
        pattern = f'era5_area*month={month:02d}*_{suffix}.nc'
        paths = sorted(self.data_dir.glob(pattern))
        if not paths:
            raise FileNotFoundError(f'No {var} files matching {self.data_dir / pattern}')
        return paths

    def monthly(self, var, month):
        """Return one field per winter, plus the one-dimensional grid."""
        target_years = self.years + int(month < 3)
        pieces = []
        for path in self.files(var, month):
            with xr.open_dataset(path) as ds:
                da = ds[var]
                if var == 'z':
                    lev = 'pressure_level' if 'pressure_level' in da.dims else 'level'
                    da = da.sel({lev: 50})
                keep = (da.valid_time.dt.month == month) & da.valid_time.dt.year.isin(target_years)
                da = da.isel(valid_time=np.flatnonzero(keep.values))
                if da.sizes['valid_time']:
                    pieces.append(da.transpose('valid_time', 'latitude', 'longitude').load())
        if not pieces:
            raise ValueError(f'No requested years for {var}, month {month}')
        da = xr.concat(pieces, dim='valid_time', join='exact').sortby('valid_time')
        if not np.array_equal(da.valid_time.dt.year.values, target_years):
            raise ValueError(f'Missing or duplicate years for {var}, month {month}: '
                             f'{da.valid_time.dt.year.values}')
        lon, lat = da.longitude.values, da.latitude.values
        if np.min(lon) >= 0 or np.max(lon) > 180:
            raise ValueError('Expected global longitude coordinates in -180 to 180 degrees.')
        return da.values, lon, lat

    def seasonal(self, var, months):
        """Day-weighted seasonal mean; February uses 28.25 days as originally."""
        fields = []
        for month in months:
            data, lon, lat = self.monthly(var, month)
            if fields and (not np.array_equal(lon, ref_lon) or not np.array_equal(lat, ref_lat)):
                raise ValueError(f'Grid mismatch between months for {var}')
            ref_lon, ref_lat = lon, lat
            fields.append(data)
        if len(fields) == 1:
            return fields[0], lon, lat
        weights = DAYS_PER_MONTH[np.asarray(months) - 1]
        data = np.sum(np.stack(fields) * weights[:, None, None, None], axis=0) / weights.sum()
        return data, lon, lat


def standardise(a):
    """Standardise using the population standard deviation (ddof=0)."""
    return (a - np.mean(a)) / np.std(a)


def area_mean(data, lon, lat, bounds, sea_ice=False):
    """Original fixed spatial mask and cosine-latitude weighting.

    For SIC, retain points with positive time-mean SIC. Otherwise retain
    points with a finite (non-NaN) time mean. Zero SIC years at retained
    points remain in the average.
    """
    (lat_min, lat_max), (lon_min, lon_max) = bounds
    xx, yy = np.meshgrid(lon, lat)
    mask = (yy >= lat_min) & (yy <= lat_max) & (xx >= lon_min) & (xx <= lon_max)
    weights = np.cos(np.deg2rad(yy)) * mask
    mean = np.mean(data, axis=0)
    valid = mean > 0 if sea_ice else ~np.isnan(mean)
    weight_sum = weights[valid].sum()
    if weight_sum <= 0:
        raise ValueError(f'No valid grid cells in {bounds}')
    return np.array([np.sum(field[valid] * weights[valid]) / weight_sum for field in data])


def detrend_sst(data, lon, lat):
    """Subtract the fitted linear trend of the 60S–60N area-mean SST."""
    global_mean = area_mean(data, lon, lat, ((-60, 60), (-180, 180)))
    trend = global_mean - detrend(global_mean)
    result = data - trend[:, None, None]
    result[:, np.isnan(data[0])] = np.nan
    return result


def spatial_subset(data, lon, lat, bounds):
    (lat_min, lat_max), (lon_min, lon_max) = bounds
    iy = (lat >= lat_min) & (lat <= lat_max)
    ix = (lon >= lon_min) & (lon <= lon_max)
    return data[:, iy, :][:, :, ix], lon[ix], lat[iy]


def eof_index(data, lon, lat, kind):
    """PC1 of seasonal SLP or 50-hPa geopotential, with original sign convention."""
    from eofs.standard import Eof

    subset, x, y = spatial_subset(data, lon, lat, REGIONS[kind])
    _, yy = np.meshgrid(x, y)
    solver = Eof(subset, weights=np.sqrt(np.cos(np.deg2rad(yy))))
    eof = solver.eofs(neofs=1)[0]
    if kind == 'NAO':
        azores = eof[np.argmin(abs(y - 35)), np.argmin(abs(x + 25))]
        iceland = eof[np.argmin(abs(y - 65)), np.argmin(abs(x + 20))]
        sign = 1.0 if azores - iceland > 0 else -1.0
    else:
        w = np.cos(np.deg2rad(yy))
        sign = -1.0 if np.sum(eof * w) / np.sum(w) > 0 else 1.0
    print(f'{kind} EOF1 variance explained: {solver.varianceFraction(neigs=1)[0]:.1%}')
    return standardise(solver.pcs(npcs=1, pcscaling=1)[:, 0] * sign)


def box_sst(data, lon, lat, bounds):
    """NASG box mean: retain the original per-winter NaN mask."""
    subset, _, y = spatial_subset(data, lon, lat, bounds)
    w = np.cos(np.deg2rad(y))[:, None]
    return np.array([np.nansum(field * w) / np.nansum(w * ~np.isnan(field))
                     for field in subset])


def compute_indices(reader, bks_region='manuscript', keep_patterns=False):
    """Compute all six standardized indices from ERA5 seasonal fields."""
    I = {}
    patterns = {}
    for var, months, kind in [('msl', NAO_MONTHS, 'NAO'), ('z', SPV_MONTHS, 'SPV')]:
        data, lon, lat = reader.seasonal(var, months)
        bounds = REGIONS[kind]
        regional_mean = area_mean(data, lon, lat, bounds)
        trend = linregress(reader.years, regional_mean)
        print(f'{kind} regional trend: {trend.slope:.5g}/yr, p={trend.pvalue:.4f}; not detrended')
        I[kind] = eof_index(data, lon, lat, kind)
        if keep_patterns:
            anomalies = data - np.nanmean(data, axis=0)
            if kind == 'SPV':
                anomalies = anomalies / 9.81
            patterns[kind] = (np.dot(I[kind], anomalies.reshape(len(reader.years), -1))
                              .reshape(data.shape[1:]) / len(reader.years), lon, lat)
        del data

    data, lon, lat = reader.seasonal('sst', AUTUMN_MONTHS)
    data = detrend_sst(data, lon, lat)
    I['NASG'] = standardise(box_sst(data, lon, lat, REGIONS['south_box'])
                           - box_sst(data, lon, lat, REGIONS['north_box']))
    I['DMI'] = standardise(area_mean(data, lon, lat, REGIONS['IOD_W'])
                           - area_mean(data, lon, lat, REGIONS['IOD_E']))
    if keep_patterns:
        patterns['NASG'] = (np.dot(I['NAO'], data.reshape(len(reader.years), -1))
                            .reshape(data.shape[1:]) / len(reader.years), lon, lat)
    del data

    data, lon, lat = reader.seasonal('siconc', AUTUMN_MONTHS)
    print(f'BKS bounds: {BKS_REGIONS[bks_region]} ({bks_region})')
    sic = standardise(detrend(area_mean(data, lon, lat, BKS_REGIONS[bks_region], sea_ice=True)))
    I['BKS SIC'] = (sic - np.nanmean(sic)) / np.nanstd(sic)
    del data

    data, lon, lat = reader.seasonal('sst', ENSO_MONTHS)
    data = detrend_sst(data, lon, lat)
    lon360 = np.where(lon < 0, lon + 360, lon)
    n34 = area_mean(data, lon360, lat, ((-5, 5), (190, 240)))
    I['N34'] = standardise(standardise(n34 - np.mean(n34)))
    return pd.DataFrame({'year': reader.years, 'NAO': I['NAO'],
                         **{key: I[key] for key in DRIVERS}}), patterns


def fit_model(X, y):
    """OLS with an intercept, as in the original unit-weight regression."""
    model = LinearRegression(fit_intercept=True).fit(X, y)
    return model.coef_, model.intercept_


def coherence_magnitude(c):
    M = np.abs(c).sum(axis=1)
    C = np.divide(np.abs(c.sum(axis=1)), M, out=np.zeros_like(M), where=M > 0)
    return C, M


def regression_summary(X, y, predictors):
    """Fit the full and reduced models and evaluate the ΔR² decomposition."""
    b, intercept = fit_model(X, y)
    c = X * b
    fitted = intercept + c.sum(axis=1)
    r2 = np.corrcoef(y, fitted)[0, 1] ** 2
    rows = []
    for j, pred in enumerate(predictors):
        other = np.delete(X, j, axis=1)
        b_red, a_red = fit_model(other, y)
        r2_red = np.corrcoef(y, a_red + other @ b_red)[0, 1] ** 2
        a, a0 = fit_model(other, X[:, j])
        epsilon = X[:, j] - (a0 + other @ a)
        delta = r2 - r2_red
        check = b[j] ** 2 * np.var(epsilon) / np.var(y)
        np.testing.assert_allclose(delta, check, atol=1e-12)
        rows.append({'driver': LABELS.get(pred, pred), 'coefficient': b[j],
                     'coefficient_squared': b[j] ** 2, 'residual_sd': np.std(epsilon),
                     'residual_variance': np.var(epsilon), 'delta_r2': delta,
                     'delta_r2_pp': 100 * delta})
    return b, intercept, c, r2, pd.DataFrame(rows)


def holm_rejections(p_values, alpha=0.05):
    """Holm–Bonferroni step-down procedure."""
    reject = np.zeros(len(p_values), dtype=bool)
    for rank, i in enumerate(np.argsort(p_values)):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        reject[i] = True
    return reject


def quadrant_analysis(X, y, c, n_perm=100_000, seed=42):
    """Refit on each permuted NAO; preserve original RNG order and tails."""
    rng = np.random.default_rng(seed)
    C, M = coherence_magnitude(c)
    hC, hM = C >= np.median(C), M >= np.median(M)
    groups = [[hC & ~hM, hC & hM], [~hC & ~hM, ~hC & hM]]
    means = np.array([[np.abs(y)[g].mean() for g in row] for row in groups])
    counts = np.array([[g.sum() for g in row] for row in groups])

    def refit_scores(target):
        # The indices are centered over the full period, as in the original.
        b = np.linalg.lstsq(X, target, rcond=None)[0]
        C_, M_ = coherence_magnitude(X * b)
        return C_ >= np.median(C_), M_ >= np.median(M_)

    def half_diffs(target):
        hc, hm = refit_scores(target)
        a = np.abs(target)
        return a[hc].mean() - a[~hc].mean(), a[hm].mean() - a[~hm].mean()

    def cell_means(target):
        hc, hm = refit_scores(target)
        a = np.abs(target)
        return a[hc & hm].mean(), a[~hc & ~hm].mean()

    obs_h = half_diffs(y)
    null_h = np.array([half_diffs(rng.permutation(y)) for _ in range(n_perm)])
    p_half = (1 + np.sum(null_h >= obs_h, axis=0)) / (1 + n_perm)
    obs = cell_means(y)
    null = np.array([cell_means(rng.permutation(y)) for _ in range(n_perm)])
    p_hh = (1 + np.sum(null[:, 0] >= obs[0])) / (1 + n_perm)
    p_ll = (1 + np.sum(null[:, 1] <= obs[1])) / (1 + n_perm)
    p_cells = np.array([p_hh, p_ll])
    print('C and M medians:', np.median(C), np.median(M))
    print('Quadrant means (high C first; low M first):\n', means)
    print('Quadrant counts:\n', counts)
    print('Half differences (C, M):', obs_h, 'p:', p_half,
          'Holm:', holm_rejections(p_half))
    print('HH, LL p:', p_cells, 'Holm:', holm_rejections(p_cells))
    return {'C': C, 'M': M, 'means': means, 'counts': counts,
            'p_half': p_half, 'half_differences': obs_h,
            'p_cells': p_cells, 'cell_reject': holm_rejections(p_cells)}


def analyze_attribution_2(indices, output_dir='results', include_spv=True,
                          include_enso=True, include_iod=True, n_perm=100_000,
                          plot_quadrants=True, plot_usefulness_periods=True,
                          plot_attr=True, plot_errors=True, make_fig1=True,
                          patterns=None, include_max_error_bin=True):
    """Run retrospective attribution and write numerical results and figures.

    Pass the DataFrame returned by compute_indices, or an equivalent CSV.
    Excluding drivers refits the model. The five-driver configuration is the
    default. The original full-period reconstruction omits the near-zero
    intercept; subperiod fits include their fitted intercepts.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictors = [p for p in DRIVERS if not ((p == 'SPV' and not include_spv)
                  or (p == 'N34' and not include_enso) or (p == 'DMI' and not include_iod))]
    years = indices['year'].to_numpy(dtype=int)
    if not np.array_equal(years, np.arange(START_YEAR, END_YEAR + 1)):
        raise ValueError('Expected one row per winter from 1979/80 to 2025/26, in order.')
    X = indices[predictors].to_numpy()
    y = indices['NAO'].to_numpy()
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Indices contain missing or non-finite values.')
    if not np.allclose(X.mean(axis=0), 0, atol=1e-6) or not np.isclose(y.mean(), 0, atol=1e-6):
        raise ValueError('Supply full-precision, centered indices (not rounded manuscript values).')
    if not np.allclose(X.std(axis=0), 1, atol=1e-6) or not np.isclose(y.std(), 1, atol=1e-6):
        raise ValueError('Supply indices standardized with population standard deviation (ddof=0).')
    b, intercept, c, r2, summary = regression_summary(X, y, predictors)
    total_pred = c.sum(axis=1)
    C, M = coherence_magnitude(c)
    print(f'R²={r2:.4f}; r={pearsonr(y, total_pred).statistic:.4f}; '
          f'r_s={spearmanr(y, total_pred).statistic:.4f}; MAE={np.mean(abs(y-total_pred)):.4f}')
    print(summary.to_string(index=False))
    pd.DataFrame([{'r2': r2, 'pearson_r': pearsonr(y, total_pred).statistic,
                   'spearman_r': spearmanr(y, total_pred).statistic,
                   'mae': np.mean(abs(y-total_pred)), 'intercept': intercept}]).to_csv(
                       output_dir / 'model_summary.csv', index=False)
    summary.to_csv(output_dir / 'regression.csv', index=False)
    I = {key: indices[key].to_numpy() for key in ['NAO'] + predictors}
    correlations = []
    for i, first in enumerate(['NAO'] + predictors):
        for second in (['NAO'] + predictors)[i + 1:]:
            r, p = pearsonr(I[first], I[second])
            correlations.append({'index_1': first, 'index_2': second, 'r': r, 'p': p})
    correlation_table = pd.DataFrame(correlations)
    print('Raw index correlations:')
    print(correlation_table.to_string(index=False))
    correlation_table.to_csv(output_dir / 'correlations.csv', index=False)
    indices.to_csv(output_dir / 'indices.csv', index=False)
    annual = pd.DataFrame({'year': years, 'winter': [f'{yr}/{(yr+1)%100:02d}' for yr in years],
                           'NAO': y, **{LABELS.get(p, p): c[:, j] for j, p in enumerate(predictors)},
                           'reconstructed_NAO': total_pred, 'signed_error': total_pred - y,
                           'C': C, 'M': M})
    annual.to_csv(output_dir / 'annual_attribution.csv', index=False)
    annual.sort_values('NAO').to_csv(output_dir / 'annual_attribution_sorted.csv', index=False)

    period_rows = []
    for first, last in PERIODS:
        idx = (years >= first) & (years <= last)
        _, _, _, period_r2, table = regression_summary(X[idx], y[idx], predictors)
        table.insert(0, 'period', f'{first}/{(first+1)%100:02d}–{last}/{(last+1)%100:02d}')
        table['model_r2'] = period_r2
        table['nao_variance'] = np.var(y[idx])
        period_rows.append(table)
    period_table = pd.concat(period_rows, ignore_index=True)
    period_table.to_csv(output_dir / 'periods.csv', index=False)

    print('Abs NAO vs. abs reconstruction:', pearsonr(abs(y), abs(total_pred)))
    print('Spearman:', spearmanr(abs(y), abs(total_pred)))
    print('C vs. M:', pearsonr(C, M))
    quadrants = quadrant_analysis(X, y, c, n_perm=n_perm)
    pd.DataFrame({'test': ['high_C', 'high_M', 'HH', 'LL'],
                  'statistic': [*quadrants['half_differences'], quadrants['means'][0, 1], quadrants['means'][1, 0]],
                  'p': [*quadrants['p_half'], *quadrants['p_cells']],
                  'holm_reject': [*holm_rejections(quadrants['p_half']), *quadrants['cell_reject']]}).to_csv(
                      output_dir / 'permutation_tests.csv', index=False)
    pd.DataFrame({'quadrant': ['high_C_low_M', 'high_C_high_M', 'low_C_low_M', 'low_C_high_M'],
                  'mean_abs_NAO': quadrants['means'].ravel(),
                  'count': quadrants['counts'].ravel()}).to_csv(output_dir / 'quadrants.csv', index=False)

    if any([plot_attr, plot_errors, plot_quadrants, plot_usefulness_periods, make_fig1]):
        from figures import (configure_style, plot_reconstruction, plot_error_bins,
                             plot_coherence, plot_periods, plot_index_series, plot_patterns)
        configure_style()
        if plot_attr:
            plot_reconstruction(years, y, total_pred, predictors, c, output_dir)
        if plot_errors:
            plot_error_bins(y, total_pred, predictors, c, output_dir, include_max_error_bin)
        if plot_quadrants:
            plot_coherence(y, quadrants, output_dir)
        if plot_usefulness_periods:
            plot_periods(period_table, predictors, output_dir)
        if make_fig1:
            plot_index_series(years, I, predictors, output_dir)
            if patterns:
                plot_patterns(patterns, output_dir)
    return {'indices': indices, 'coefficients': b, 'intercept': intercept,
            'r2': r2, 'regression': summary, 'annual': annual,
            'periods': period_table, 'quadrants': quadrants}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data-dir', type=Path, help='Directory containing the original ERA5 NetCDF files')
    source.add_argument('--indices', type=Path, help='Full-precision indices.csv from a previous run')
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--bks-region', choices=BKS_REGIONS, default='manuscript',
                        help='Original active bounds or bounds stated in the manuscript')
    parser.add_argument('--exclude', nargs='+', choices=['SPV', 'ENSO', 'IOD'], default=[])
    parser.add_argument('--n-perm', type=int, default=100_000)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    if args.n_perm < 1:
        parser.error('--n-perm must be positive')
    if args.indices:
        indices, patterns = pd.read_csv(args.indices), None
    else:
        indices, patterns = compute_indices(ERA5(args.data_dir), args.bks_region,
                                            keep_patterns=not args.no_figures)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {'start_year': START_YEAR, 'end_year': END_YEAR,
              'input': 'indices.csv' if args.indices else 'ERA5',
              'bks_bounds': None if args.indices else BKS_REGIONS[args.bks_region],
              'excluded_drivers': args.exclude, 'n_perm': args.n_perm, 'seed': 42}
    (args.output_dir / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    figures = not args.no_figures
    analyze_attribution_2(indices, output_dir=args.output_dir,
                          include_spv='SPV' not in args.exclude,
                          include_enso='ENSO' not in args.exclude,
                          include_iod='IOD' not in args.exclude, n_perm=args.n_perm,
                          plot_quadrants=figures, plot_usefulness_periods=figures,
                          plot_attr=figures, plot_errors=figures, make_fig1=figures,
                          patterns=patterns)


if __name__ == '__main__':
    main()
