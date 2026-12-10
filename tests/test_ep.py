"""Expectation propagation: the quadrature, the algebra, and exact cases.

EP's answer is approximate, so as with ``tests/test_laplace.py`` the strategy
is to pin it where the exact answer is known:

1. **The tilted moments** against the probit link's closed form (computed with
   ``math.erf``, test-only, since the library is NumPy-only), including a
   cavity variance of 64 where the factor is nearly a step.
2. **The Gaussian control.** EP is exact there, and ``gp/ep.py`` has no special
   case for it, so this runs the quadrature, the site updates, (10.7) and
   Alg. 3.6 against ``GPRegressor``.
3. **One site**, where EP is exact by construction, against direct quadrature.
4. **Three sites**, against a brute-force 3-D integral: EP within 2e-3 nats at
   ``s2 = 64``, where Laplace is off by about 0.3. That is the case the
   experiment's oracle cannot reach exactly, done exactly.
5. **The fixed point**: every marginal of q matches its own tilted moments.
6. **The evidence gradient** against central differences of refits, against
   ``GPRegressor``'s exact gradient under a Gaussian likelihood, and against
   itself stopped two sweeps in, where the fixed-point formula is no longer
   the gradient and the test shows by how much.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gp.ep import EPGP, maximize_evidence, tilted_moments  # noqa: E402
from gp.gp import GPRegressor  # noqa: E402
from gp.kernels import RBF, Matern, RationalQuadratic  # noqa: E402
from gp.laplace import (Bernoulli, GaussianLikelihood, LaplaceGP,  # noqa: E402
                        Likelihood, Poisson)


def _Phi(z):
    return 0.5 * np.array([math.erfc(-t / math.sqrt(2.0))
                           for t in np.ravel(z)]).reshape(np.shape(z))


class Probit(Likelihood):
    """``p(y|f) = Phi(y f)``. Test-only: the closed form is the reference."""

    def log_pdf(self, y, f):
        # Phi underflows to 0 about 38 sd into the wrong tail, where the
        # integrand is zero to double precision anyway: log 0 = -inf is right.
        with np.errstate(divide="ignore"):
            return np.log(_Phi(y * f))

    def d1(self, y, f):
        z = y * f
        return y * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) / _Phi(z)

    def d2(self, y, f):
        z = y * f
        r = y * self.d1(y, f)
        return -r * (z + r)


def _probit_exact(y, mu, var):
    s = math.sqrt(1.0 + var)
    z = y * mu / s
    Phi = 0.5 * math.erfc(-z / math.sqrt(2.0))
    N = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    mean = mu + y * var * N / (Phi * s)
    v = var - var ** 2 * N / ((1.0 + var) * Phi) * (z + N / Phi)
    return math.log(Phi), mean, v


@pytest.mark.parametrize("y, mu, var", [
    (1.0, 0.3, 64.0), (1.0, -2.0, 64.0), (-1.0, 1.0, 0.5), (-1.0, 5.0, 9.0),
    (1.0, 0.0, 1e-3),
])
def test_tilted_moments_match_the_probit_closed_form(y, mu, var):
    lz, m, v = tilted_moments(Probit(), y, mu, var)
    lz0, m0, v0 = _probit_exact(y, mu, var)
    assert abs(lz - lz0) < 1e-11
    assert abs(m - m0) < 1e-11 * max(1.0, math.sqrt(var))
    assert abs(v - v0) < 1e-11 * max(1.0, var)


def test_tilted_moments_reject_a_nonpositive_cavity():
    with pytest.raises(ValueError):
        tilted_moments(Bernoulli(), 1.0, 0.0, 0.0)


def test_gaussian_control_is_exact():
    rng = np.random.default_rng(0)
    X = np.linspace(-3, 3, 40).reshape(-1, 1)
    y = rng.normal(np.sin(X).ravel(), 0.3)
    Xs = np.linspace(-4, 4, 61).reshape(-1, 1)
    exact = GPRegressor(RBF(s2=1.3, l=0.8), noise_var=0.09).fit(X, y)
    ep = EPGP(RBF(s2=1.3, l=0.8), GaussianLikelihood(0.09)).fit(X, y)
    em, ev = exact.predict(Xs)
    m, v = ep.predict(Xs)
    assert np.max(np.abs(em - m)) < 1e-10
    assert np.max(np.abs(ev - v)) < 1e-10
    assert abs(exact.log_marginal_likelihood() - ep.log_marginal_likelihood()) < 1e-9
    # one sweep sets every site to the exact factor; the second confirms it
    assert ep.fit_.n_sweeps == 2


def test_no_data_has_zero_evidence_and_the_prior_as_posterior():
    """A likelihood that is 1 everywhere: every site stays at zero."""
    class Flat(Likelihood):
        def log_pdf(self, y, f):
            return np.zeros(np.shape(f))

        def d1(self, y, f):
            return np.zeros(np.shape(f))

        def d2(self, y, f):
            return np.zeros(np.shape(f))

    X = np.linspace(-1, 1, 5).reshape(-1, 1)
    ep = EPGP(RBF(s2=2.0, l=0.7), Flat()).fit(X, np.zeros(5))
    assert np.max(np.abs(ep.fit_.tau)) < 1e-12
    assert abs(ep.log_marginal_likelihood()) < 1e-12
    _, var = ep.predict(X)
    assert np.allclose(var, 2.0, rtol=1e-8)


@pytest.mark.parametrize("s2", [1.0, 16.0])
def test_one_site_is_exact(s2):
    X, y = np.array([[0.0]]), np.array([1.0])
    ep = EPGP(RBF(s2=s2, l=1.0), Bernoulli()).fit(X, y)
    f = np.linspace(-80.0, 80.0, 2_000_001)
    dens = (np.exp(Bernoulli().log_pdf(1.0, f) - 0.5 * f ** 2 / s2)
            / math.sqrt(2 * math.pi * s2))
    assert abs(ep.log_marginal_likelihood() - math.log(np.trapezoid(dens, f))) < 1e-10


def _exact_three(K, y, G=401):
    lik = Bernoulli()
    Lc = np.linalg.cholesky(K + 1e-10 * np.eye(3))
    z = np.linspace(-9, 9, G)
    w = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi) * (z[1] - z[0])
    F = np.einsum("ij,jabc->iabc", Lc, np.stack(np.meshgrid(z, z, z, indexing="ij")))
    ll = sum(lik.log_pdf(y[i], F[i]) for i in range(3))
    W = w[:, None, None] * w[None, :, None] * w[None, None, :]
    return math.log(float((np.exp(ll) * W).sum()))


def test_three_sites_against_a_brute_force_integral():
    X = np.array([[-1.0], [0.3], [1.5]])
    y = np.array([-1.0, 1.0, -1.0])
    for s2, ep_tol, lap_min in ((4.0, 1e-4, 0.05), (64.0, 2e-3, 0.2)):
        exact = _exact_three(RBF(s2=s2, l=1.0)(X, X), y)
        ep = EPGP(RBF(s2=s2, l=1.0), Bernoulli()).fit(X, y).log_marginal_likelihood()
        lap = LaplaceGP(RBF(s2=s2, l=1.0), Bernoulli()).fit(X, y).log_marginal_likelihood()
        assert abs(ep - exact) < ep_tol, (s2, ep - exact)
        # and the comparison has teeth: Laplace is far outside that tolerance
        assert exact - lap > lap_min, (s2, lap - exact)


@pytest.mark.parametrize("lik, y", [
    (Bernoulli(), np.array([-1, -1, 1, 1, -1, 1, 1, -1.0])),
    (Poisson(), np.array([0, 1, 3, 7, 2, 0, 1, 4.0])),
])
def test_the_fixed_point_matches_the_tilted_moments(lik, y):
    X = np.linspace(-2, 2, 8).reshape(-1, 1)
    ep = EPGP(RBF(s2=4.0, l=1.0), lik).fit(X, y)
    assert ep.site_residual() < 1e-5
    assert np.all(ep.fit_.tau >= 0)
    # log Z_EP settles monotonically enough to stop well before the cap
    assert ep.fit_.n_sweeps < 50


def test_ep_is_not_more_confident_than_laplace_where_it_matters():
    """At large amplitude Laplace's latent sd is too small; EP's is larger."""
    rng = np.random.default_rng(3)
    X = np.sort(rng.uniform(-3, 3, 12)).reshape(-1, 1)
    y = np.sign(np.sin(1.2 * X.ravel()))
    Xs = np.linspace(-3, 3, 13).reshape(-1, 1)
    lap = LaplaceGP(RBF(s2=64.0, l=1.0), Bernoulli()).fit(X, y)
    ep = EPGP(RBF(s2=64.0, l=1.0), Bernoulli()).fit(X, y)
    assert np.mean(ep.predict(Xs)[1]) > np.mean(lap.predict(Xs)[1])


def test_targets_are_validated():
    with pytest.raises(ValueError):
        EPGP(RBF(), Bernoulli()).fit(np.zeros((3, 1)), np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        EPGP(RBF(), Bernoulli()).fit(np.zeros((3, 1)), np.array([0, 1]))


# ---------------------------------------------------------------------------
# The evidence gradient
# ---------------------------------------------------------------------------
def _grad_data(n=14, seed=11):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, n)).reshape(-1, 1)
    f = np.sin(1.3 * X.ravel())
    return X, {
        "bernoulli": (Bernoulli(), np.sign(f + 0.4 * rng.normal(size=n))),
        "poisson": (Poisson(), rng.poisson(np.exp(0.8 * f + 0.5)).astype(float)),
        "gaussian": (GaussianLikelihood(0.04), f + 0.2 * rng.normal(size=n)),
    }


GRAD_KERNELS = [
    ("rbf", lambda: RBF(s2=1.2, l=0.9)),
    ("matern32", lambda: Matern(nu=1.5, s2=4.0, l=1.2)),
    ("rq", lambda: RationalQuadratic(s2=1.3, l=1.0, alpha=2.0)),
    ("sum", lambda: RBF(s2=0.8, l=0.5) + Matern(nu=1.5, s2=0.6, l=1.5)),
]


def _fd_grad(factory, lik, X, y, eps=1e-4):
    """Central differences of ``log Z_EP`` over full refits, EP run tight.

    ``log Z_EP`` is stationary in the sites at the fixed point, so a refit
    stopped ``delta`` short is off by ``delta^2``; at ``tol=1e-13`` that noise
    divided by ``2 eps`` is far below the bound used here.
    """
    theta0 = np.array(factory().theta, dtype=float)
    out = []
    for i in range(len(theta0)):
        vals = []
        for sign in (1.0, -1.0):
            k = factory()
            t = theta0.copy()
            t[i] += sign * eps
            k.theta = t
            vals.append(EPGP(k, lik).fit(X, y, tol=1e-13, max_sweeps=2000)
                        .log_marginal_likelihood())
        out.append((vals[0] - vals[1]) / (2 * eps))
    return np.array(out)


def _mismatch(analytic, numeric):
    """Largest disagreement relative to the gradient's size (floor 1), the
    measure ``tests/test_laplace.py`` uses and for the reason given there."""
    scale = max(float(np.max(np.abs(numeric))), 1.0)
    return float(np.max(np.abs(np.asarray(analytic) - numeric))) / scale


# Worst of the eight cells below at fit()'s default tolerance: 7.9e-8.
EP_FD_TOL = 2e-6


@pytest.mark.parametrize("lik_name", ["bernoulli", "poisson"])
@pytest.mark.parametrize("kernel_name,factory", GRAD_KERNELS)
def test_evidence_gradient_matches_finite_differences(lik_name, kernel_name,
                                                      factory):
    X, targets = _grad_data()
    lik, y = targets[lik_name]
    value, analytic = EPGP(factory(), lik).fit(X, y).log_evidence_grad()
    assert analytic.shape == factory().theta.shape
    assert _mismatch(analytic, _fd_grad(factory, lik, X, y)) < EP_FD_TOL
    assert value == EPGP(factory(), lik).fit(X, y).log_marginal_likelihood()


def test_evidence_gradient_equals_the_exact_gp_gradient_under_a_gaussian():
    """EP is exact here, so both terms are checked against code that shares
    nothing with them: ``GPRegressor`` factorizes ``K + noise`` directly."""
    X, targets = _grad_data()
    lik, y = targets["gaussian"]
    for name, factory in GRAD_KERNELS:
        value, grad = EPGP(factory(), lik).fit(X, y).log_evidence_grad()
        v_exact, g_exact = GPRegressor(
            factory(), noise_var=lik.noise_var).lml_and_grad(X, y)
        assert value == pytest.approx(v_exact, abs=1e-8), name
        np.testing.assert_allclose(grad, g_exact[:len(grad)], atol=1e-7)


def test_the_gradient_formula_is_only_the_gradient_at_the_fixed_point():
    """The two-term formula drops the derivative through the sites, which is
    zero only once EP has converged. Stopped after two sweeps it is a
    plausible vector that is off in the second digit; converged, it is right.
    This is the test that would notice a ``fit`` that stops too early."""
    X, targets = _grad_data()
    lik, y = targets["poisson"]
    factory = GRAD_KERNELS[1][1]
    numeric = _fd_grad(factory, lik, X, y)
    early = EPGP(factory(), lik).fit(X, y, max_sweeps=2)
    done = EPGP(factory(), lik).fit(X, y)
    assert early.fit_.n_sweeps == 2 < done.fit_.n_sweeps
    assert _mismatch(early.log_evidence_grad()[1], numeric) > 1000 * EP_FD_TOL
    assert _mismatch(done.log_evidence_grad()[1], numeric) < EP_FD_TOL


def test_fixed_parameters_are_absent_from_the_ep_gradient():
    X, targets = _grad_data()
    lik, y = targets["bernoulli"]
    factory = lambda: RBF(s2=2.0, l=1.0, fixed=["s2"])  # noqa: E731
    _, grad = EPGP(factory(), lik).fit(X, y).log_evidence_grad()
    assert grad.shape == (1,)
    assert _mismatch(grad, _fd_grad(factory, lik, X, y)) < EP_FD_TOL


def test_gradient_ascent_on_the_ep_evidence_beats_a_grid():
    """The grid's argmax is a lower bound on what ascent can reach."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 1))
    f = 1.8 * np.sin(2.2 * X[:, 0])
    y = (rng.uniform(size=30) < 1 / (1 + np.exp(-f))).astype(float)
    grid_best = max(
        EPGP(RBF(s2=s2, l=l), Bernoulli()).fit(X, y).log_marginal_likelihood()
        for s2 in np.exp(np.linspace(np.log(0.2), np.log(50.0), 9))
        for l in np.exp(np.linspace(np.log(0.1), np.log(5.0), 9)))
    kernel = RBF(s2=1.0, l=1.0)
    model, history = maximize_evidence(kernel, Bernoulli(), X, y,
                                       lr=0.08, steps=120)
    assert model.log_marginal_likelihood() >= grid_best
    assert history[-1] > history[0]
    assert model.log_marginal_likelihood() == pytest.approx(max(history), abs=1e-9)
    # and the gradient it climbed has shrunk by well over an order of
    # magnitude from the start (0.015 against 0.64; Adam at a fixed step
    # count does not take it to zero)
    start = EPGP(RBF(s2=1.0, l=1.0), Bernoulli()).fit(X, y).log_evidence_grad()[1]
    end = model.log_evidence_grad()[1]
    assert np.max(np.abs(end)) < 0.05 * np.max(np.abs(start))


def test_maximize_evidence_survives_a_fit_that_fails():
    """A step where EP raises is wasted, not fatal, and is never the best."""
    class Brittle(Bernoulli):
        fits = 0

        def check_targets(self, y):          # called once per fit
            Brittle.fits += 1
            # one failure mid-run, and the last two steps: with those failing
            # the last iterate is not the best, so returning it would show
            if Brittle.fits in (5, 19, 20):
                raise FloatingPointError("injected")
            return super().check_targets(y)

    X = np.linspace(-2, 2, 8).reshape(-1, 1)
    y = np.array([-1, -1, -1, 1, -1, 1, 1, 1.0])
    model, history = maximize_evidence(RBF(s2=1.0, l=1.0), Brittle(), X, y,
                                       lr=0.1, steps=20)
    assert history.count(-1e300) == 3
    assert model.log_marginal_likelihood() == pytest.approx(
        max(history), abs=1e-9)
