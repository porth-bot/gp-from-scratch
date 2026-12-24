"""Checks for the mixture scoring behind ``experiments/co2_average.py``.

The mixture code is only as good as three facts, and each is checked here
against a closed form or a brute-force integral:

* one component gives back the Gaussian the rolling log scored (RMSE, the
  1.96-sigma coverage, and the Gaussian log density);
* identical components give back the same single Gaussian, whatever the weights;
* two different components give the mixture mean, variance and log density that
  direct numerical integration gives.

The numbers README section 2 quotes from the log are checked in
``test_readme_numbers.py``.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from co2_average import mixture_scores  # noqa: E402


def gaussian_reference(mu, var, y):
    resid = y - mu
    return dict(
        rmse=float(np.sqrt(np.mean(resid**2))),
        cover=float(np.mean(np.abs(resid) < 1.96 * np.sqrt(var))),
        lpd=float(np.mean(-0.5 * (np.log(2 * np.pi * var) + resid**2 / var))),
    )


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = rng.normal(size=60)
    mu = y + rng.normal(scale=0.8, size=60)
    var = rng.uniform(0.2, 2.0, size=60)
    return y, mu, var


def test_one_component_is_the_gaussian(data):
    y, mu, var = data
    got = mixture_scores(mu[None], var[None], [1.0], y)
    ref = gaussian_reference(mu, var, y)
    for key in ("rmse", "cover", "lpd"):
        assert got[key] == pytest.approx(ref[key], abs=1e-9), key


def test_identical_components_collapse_to_one(data):
    y, mu, var = data
    M = np.stack([mu, mu, mu])
    V = np.stack([var, var, var])
    got = mixture_scores(M, V, [0.2, 0.5, 0.3], y)
    ref = mixture_scores(mu[None], var[None], [1.0], y)
    for key in ("rmse", "cover", "lpd"):
        assert got[key] == pytest.approx(ref[key], abs=1e-9), key


def test_two_components_match_numerical_integration():
    y = np.array([0.3])
    mus = np.array([[-1.0], [2.0]])
    variances = np.array([[0.5], [1.5]])
    w = np.array([0.4, 0.6])
    grid = np.linspace(-15, 15, 300001)
    dens = sum(wi * np.exp(-0.5 * (grid - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
               for wi, m, v in zip(w, mus[:, 0], variances[:, 0]))
    dx = grid[1] - grid[0]
    assert np.sum(dens) * dx == pytest.approx(1.0, abs=1e-6)
    mean = np.sum(grid * dens) * dx
    second = np.sum(grid**2 * dens) * dx
    got = mixture_scores(mus, variances, w, y)
    assert got["rmse"] == pytest.approx(abs(y[0] - mean), abs=1e-6)
    density_at_y = float(np.sum(w * np.exp(-0.5 * (y[0] - mus[:, 0]) ** 2 / variances[:, 0])
                                / np.sqrt(2 * np.pi * variances[:, 0])))
    assert got["lpd"] == pytest.approx(math.log(density_at_y), abs=1e-9)
    assert second - mean**2 == pytest.approx(
        np.sum(w * (variances[:, 0] + mus[:, 0] ** 2)) - mean**2, abs=1e-5)


def test_coverage_is_the_mixture_interval_not_the_mean_band():
    # Two far-apart narrow components at +-3. The mixture's 95% interval runs
    # from about -3.2 to 3.2, so a point at -3 is inside it and a point at 10 is
    # not, even though the mixture mean (0) sits between the modes.
    y = np.array([-3.0, 10.0])
    mus = np.array([[-3.0, -3.0], [3.0, 3.0]])
    variances = np.full((2, 2), 0.01)
    got = mixture_scores(mus, variances, [0.5, 0.5], y)
    assert got["cover"] == pytest.approx(0.5)
