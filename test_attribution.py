"""Small synthetic tests; no ERA5 data required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import LinearRegression

from attr3_clean import (
    DRIVERS, ERA5, analyze_attribution_2, area_mean, coherence_magnitude,
    holm_rejections, regression_summary, standardise,
)


class AttributionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        X = rng.normal(size=(47, 5))
        self.X = (X - X.mean(axis=0)) / X.std(axis=0)
        self.y = standardise(self.X @ np.array([.45, .34, .47, -.35, .41])
                             + rng.normal(scale=.6, size=47))

    def test_ols_and_usefulness(self):
        b, a, c, r2, table = regression_summary(self.X, self.y, DRIVERS)
        reference = LinearRegression().fit(self.X, self.y)
        np.testing.assert_allclose(b, reference.coef_)
        self.assertAlmostEqual(a, reference.intercept_)
        self.assertAlmostEqual(r2, reference.score(self.X, self.y))
        for j in range(5):
            reduced = np.delete(self.X, j, axis=1)
            reduced_r2 = LinearRegression().fit(reduced, self.y).score(reduced, self.y)
            self.assertAlmostEqual(table.delta_r2.iloc[j], r2 - reduced_r2)
        C, M = coherence_magnitude(c)
        np.testing.assert_allclose(C * M, abs(c.sum(axis=1)))
        self.assertTrue(np.all((C >= 0) & (C <= 1 + 1e-12)))

    def test_holm(self):
        np.testing.assert_array_equal(holm_rejections([.002, .059]), [True, False])
        np.testing.assert_array_equal(holm_rejections([.027, .011]), [True, True])
        np.testing.assert_array_equal(holm_rejections([.044, .027]), [False, False])

    def test_month_alignment(self):
        # Intentionally reverse file time order. January must use year + 1.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for month in (12, 1, 2):
                dates = pd.to_datetime([f'{yr}-{month:02d}-01' for yr in (1981, 1980, 1979)])
                values = np.broadcast_to(dates.year.to_numpy()[:, None, None], (3, 2, 2))
                ds = xr.Dataset({'msl': (('valid_time', 'latitude', 'longitude'), values)},
                                coords={'valid_time': dates, 'latitude': [60, 30], 'longitude': [-90, 0]})
                ds.to_netcdf(path / f'era5_area_test_month={month:02d}_sfc2.nc', engine='scipy')
            reader = ERA5(path, 1979, 1980)
            data, _, _ = reader.seasonal('msl', (12, 1, 2))
            expected = (np.arange(1979, 1981) * 31 + np.arange(1980, 1982) * 59.25) / 90.25
            np.testing.assert_allclose(data[:, 0, 0], expected)

    def test_sic_mask(self):
        # Exclude the permanently ice-free point, retain zero years at ice points.
        data = np.array([[[0., 0.]], [[0.6, 0.]]])
        mean = area_mean(data, np.array([20., 30.]), np.array([70.]),
                         ((65, 85), (10, 100)), sea_ice=True)
        np.testing.assert_allclose(mean, [0., .6])

    def test_analysis_outputs(self):
        indices = pd.DataFrame(self.X, columns=DRIVERS)
        indices.insert(0, 'NAO', self.y)
        indices.insert(0, 'year', np.arange(1979, 2026))
        with tempfile.TemporaryDirectory() as tmp:
            result = analyze_attribution_2(indices, tmp, n_perm=100,
                                           plot_quadrants=False, plot_usefulness_periods=False,
                                           plot_attr=False, plot_errors=False, make_fig1=False)
            self.assertEqual(len(result['annual']), 47)
            self.assertEqual(len(result['periods']), 15)
            self.assertEqual(result['quadrants']['counts'].sum(), 47)
            self.assertTrue((Path(tmp) / 'permutation_tests.csv').exists())
            reduced = analyze_attribution_2(indices, tmp, include_spv=False, n_perm=100,
                                            plot_quadrants=False, plot_usefulness_periods=False,
                                            plot_attr=False, plot_errors=False, make_fig1=False)
            self.assertLess(reduced['r2'], result['r2'])


if __name__ == '__main__':
    unittest.main()
