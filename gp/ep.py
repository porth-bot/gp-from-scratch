"""Expectation propagation: the other standard answer to a non-Gaussian likelihood.

:mod:`gp.laplace` fits a Gaussian to the posterior at its *mode*. EP fits one
by matching *moments*, one likelihood factor at a time. The posterior

    p(f | y) ∝ N(f | 0, K) prod_i p(y_i | f_i)

is approximated by replacing every factor ``p(y_i | f_i)`` with an
unnormalized Gaussian "site" ``Z~_i N(f_i | nu~_i / tau~_i, 1 / tau~_i)``, so
that ``q(f) = N(f | mu, Sigma)`` with ``Sigma = (K^-1 + diag(tau~))^-1`` and
``mu = Sigma nu~``. Each site is refit in turn (R&W Alg. 3.5):

1. remove it from ``q``'s marginal at ``f_i``, leaving the *cavity*
   ``N(f_i | mu_-i, s2_-i)``;
2. multiply the cavity by the true factor ``p(y_i | f_i)``, which gives the
   *tilted* distribution, and compute its normalizer, mean and variance;
3. choose the new site so the cavity times the site has exactly those moments.

Step 2 is the only place the likelihood enters, and it is a one-dimensional
integral. Rasmussen & Williams do it in closed form for the probit link. This
repo is NumPy-only and its classifier is the logit (no closed form exists), so
:func:`tilted_moments` integrates numerically, for any :class:`Likelihood`
with a ``log_pdf``. The tests check it against the probit's closed form,
computed with ``math.erf``, at a cavity variance of 64, where the factor is
close to a step and a naive grid would get it wrong.

**How that integral is made reliable.** The tilted log density
``g(f) = log p(y|f) - (f - mu_-)^2 / (2 s2_-)`` is concave for every
likelihood here, with ``g'' <= -1/s2_-``. So after a few Newton steps find its
maximum ``m``, everything farther than ``12 s_-`` from ``m`` is below
``exp(-72)`` relative to the peak, and the grid only has to cover that window.
Its spacing is set by the *narrower* of the cavity scale and the curvature
scale at the peak, ``1/sqrt(-g''(m))``, so a sharp likelihood is resolved
even when the cavity is wide. The trapezoid rule on a smooth integrand that has
decayed to nothing at both ends converges faster than any power of the spacing,
which is why it is used rather than Gauss-Hermite: Gauss-Hermite is exact for
polynomials times a Gaussian, and a logistic seen through a cavity eight units
wide is not one.

**The evidence.** With the sites fixed, ``q``'s normalizer is a Gaussian
integral, and each site's ``Z~_i`` is set so the cavity times the site
integrates to the tilted normalizer ``Z^_i``. That gives (theory §10.7, which
also shows where the ``1/tau~`` terms cancel)

    log Z_EP = sum log Z^_i + (1/2) sum log(1 + tau~_i s2_-i) - sum log L_ii
               + (1/2) nu~^T Sigma nu~
               + sum (tau~_i mu_-i^2 - 2 mu_-i nu~_i - nu~_i^2 s2_-i)
                     / (2 (1 + tau~_i s2_-i)),

with ``L`` the Cholesky factor of ``B = I + S~^(1/2) K S~^(1/2)``. Written this
way nothing divides by ``tau~``, so a site that carries almost no information
(``tau~ -> 0``) does not cost precision. Like Laplace's, this is not a bound in
either direction.

**The control.** With a Gaussian likelihood the tilted distribution is
Gaussian, one sweep sets every site to the exact factor, and ``q`` is the exact
posterior. So :class:`EPGP` with :class:`gp.laplace.GaussianLikelihood` must
reproduce :class:`gp.gp.GPRegressor`, and it does so *through the quadrature*,
since there is no special case for that likelihood. The tests hold it to that.

**The gradient.** :meth:`EPGP.log_evidence_grad` returns ``d log Z_EP / d
theta`` for the kernel hyperparameters, and :func:`maximize_evidence` runs
ML-II on it. At a fixed point the gradient is two terms with the sites held
still (R&W (5.27), theory §10.8), which is shorter than Laplace's, whose mode
moves with theta and drags a third derivative of the likelihood in. The catch
is the words "at a fixed point": the formula is the gradient of ``log Z_EP``
only as far as EP has converged, and the tests measure that.

What this module does not do: nothing sparse, and no gradient with respect to
a likelihood parameter (none of the likelihoods here has a free one). It was
written to answer one question that ``experiments/laplace.py`` left open: how
much of Laplace's error is the cost of approximate inference, and how much is
the cost of *Laplace*.

References: Minka (2001), *Expectation Propagation for approximate Bayesian
inference*; Rasmussen & Williams, *Gaussian Processes for Machine Learning*,
§3.6 and Algorithms 3.5 and 3.6; Kuss & Rasmussen (2005), *Assessing
approximate inference for binary Gaussian process classification*.
"""

from __future__ import annotations

import numpy as np

from .laplace import Likelihood
from .linalg import cho_solve, solve_lower
from .optimize import adam_maximize

__all__ = ["EPGP", "EPFit", "tilted_moments", "maximize_evidence"]


# ---------------------------------------------------------------------------
# The one-dimensional integral
# ---------------------------------------------------------------------------
def tilted_moments(lik: Likelihood, y: float, mu: float, var: float,
                   per_scale: int = 40, width: float = 12.0,
                   max_points: int = 400_001) -> "tuple[float, float, float]":
    """``log Z``, mean and variance of ``p(y | f) N(f | mu, var)``.

    ``Z = int p(y|f) N(f|mu, var) df`` is the tilted normalizer; the mean and
    variance are those of the normalized tilted density. ``per_scale`` is the
    number of grid points per unit of the narrowest scale in the problem (see
    the module docstring), ``width`` the half-width of the window in cavity
    standard deviations.
    """
    if not var > 0:
        raise ValueError(f"cavity variance must be > 0, got {var}")
    sd = float(np.sqrt(var))
    y_arr = np.array([y], dtype=float)

    def g(f):
        return lik.log_pdf(y_arr, f) - 0.5 * (f - mu) ** 2 / var

    # Newton on the concave g for its peak, halving the step if it overshoots.
    m = np.array([float(mu)])
    gm = float(g(m)[0])
    for _ in range(100):
        grad = float(lik.d1(y_arr, m)[0]) - (float(m[0]) - mu) / var
        curv = float(lik.d2(y_arr, m)[0]) - 1.0 / var
        if curv >= 0:
            raise ValueError("the tilted density is not log-concave at its "
                             "Newton iterate; the window rule assumes it is")
        step = -grad / curv
        t = 1.0
        m_try, g_try = m, gm
        for _ in range(60):
            m_try = m + t * step
            g_try = float(g(m_try)[0])
            if g_try >= gm - 1e-14 * max(1.0, abs(gm)):
                break
            t *= 0.5
        moved = abs(float(m_try[0]) - float(m[0]))
        m, gm = m_try, g_try
        if moved <= 1e-13 * max(1.0, abs(float(m[0])), sd):
            break
    curv = float(lik.d2(y_arr, m)[0]) - 1.0 / var
    s_peak = 1.0 / np.sqrt(-curv)

    h = min(s_peak, sd) / per_scale
    half = width * sd
    k = int(min(np.ceil(half / h), (max_points - 1) // 2))
    f = float(m[0]) + np.linspace(-half, half, 2 * k + 1)
    step = f[1] - f[0]
    logw = g(f) - gm
    w = np.exp(logw)
    w[0] *= 0.5
    w[-1] *= 0.5
    mass = float(w.sum())
    # Z = exp(gm) * mass * step / sqrt(2 pi var): g dropped N's normalizer.
    log_Z = gm + np.log(mass * step) - 0.5 * np.log(2.0 * np.pi * var)
    d = f - float(m[0])
    mean_off = float(w @ d) / mass
    v = float(w @ (d - mean_off) ** 2) / mass
    return float(log_Z), float(m[0]) + mean_off, v


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
class EPFit:
    """What a converged EP run leaves behind.

    Attributes
    ----------
    tau, nu : ndarray, (n,)
        Site precisions and precision-times-means.
    mu, Sigma : ndarray
        ``q(f)``'s mean and covariance at the training inputs.
    L : ndarray, (n, n)
        Cholesky factor of ``B = I + S~^(1/2) K S~^(1/2)``.
    log_ml : float
        ``log Z_EP``.
    n_sweeps : int
    history : list of float
        ``log Z_EP`` after each sweep.
    """

    def __init__(self, tau, nu, mu, Sigma, L, log_ml, n_sweeps, history):
        self.tau = tau
        self.nu = nu
        self.mu = mu
        self.Sigma = Sigma
        self.L = L
        self.log_ml = float(log_ml)
        self.n_sweeps = int(n_sweeps)
        self.history = list(history)


class EPGP:
    """Zero-mean GP with a non-Gaussian likelihood, by expectation propagation.

    Same interface as :class:`gp.laplace.LaplaceGP`: ``fit``, ``predict``,
    ``predict_prob`` and ``log_marginal_likelihood``.

    Examples
    --------
    The four points from :class:`gp.laplace.LaplaceGP`'s example:

    >>> import numpy as np
    >>> from gp.kernels import RBF
    >>> from gp.laplace import Bernoulli
    >>> X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    >>> y = np.array([-1, -1, 1, 1])
    >>> m = EPGP(RBF(s2=4.0, l=1.0), Bernoulli()).fit(X, y)
    >>> p, _ = m.predict_prob(np.array([[-1.5], [0.0], [1.5]]))
    >>> bool(p[0] < 0.5 < p[2]), bool(abs(p[1] - 0.5) < 1e-9)
    (True, True)
    """

    JITTER = 1e-10

    def __init__(self, kernel, likelihood: Likelihood, jitter: float = JITTER):
        self.kernel = kernel
        self.likelihood = likelihood
        self.jitter = float(jitter)
        self._fitted = False

    def fit(self, X, y, tol: float = 1e-10, max_sweeps: int = 200) -> "EPGP":
        """Sequential EP (R&W Alg. 3.5), in index order, until it stops moving.

        Within a sweep each site update changes ``Sigma`` by a rank-one term;
        after each sweep ``Sigma`` and ``mu`` are recomputed from scratch
        through ``B``, so rank-one rounding cannot accumulate across sweeps.
        Stops when a sweep changes ``log Z_EP`` by less than ``tol`` and no site
        parameter by more than ``sqrt(tol)``.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = self.likelihood.check_targets(y)
        if y.shape[0] != X.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
        n = X.shape[0]
        K = self.kernel(X, X)
        K = K + np.eye(n) * (self.jitter * float(np.mean(np.diag(K))))

        tau = np.zeros(n)
        nu = np.zeros(n)
        Sigma = K.copy()
        mu = np.zeros(n)
        history = []
        log_ml = -np.inf
        sweep = 0
        L = np.eye(n)
        for sweep in range(1, max_sweeps + 1):
            tau_old, nu_old = tau.copy(), nu.copy()
            for i in range(n):
                tau_c = 1.0 / Sigma[i, i] - tau[i]
                nu_c = mu[i] / Sigma[i, i] - nu[i]
                if not tau_c > 0:
                    raise FloatingPointError(
                        f"cavity precision {tau_c} at site {i} is not positive")
                _, m_hat, v_hat = tilted_moments(
                    self.likelihood, y[i], nu_c / tau_c, 1.0 / tau_c)
                # log-concave likelihoods give v_hat <= cavity variance, so the
                # new site precision is >= 0; clamp the rounding below zero.
                tau_new = max(1.0 / v_hat - tau_c, 0.0)
                d_tau = tau_new - tau[i]
                tau[i] = tau_new
                nu[i] = m_hat / v_hat - nu_c
                s = Sigma[:, i].copy()
                Sigma -= (d_tau / (1.0 + d_tau * s[i])) * np.outer(s, s)
                mu = Sigma @ nu
            Sigma, mu, L = self._posterior(K, tau, nu)
            new = self._log_Z(y, tau, nu, Sigma, mu, L)
            history.append(new)
            change = max(float(np.max(np.abs(tau - tau_old))),
                         float(np.max(np.abs(nu - nu_old))))
            done = abs(new - log_ml) < tol and change < np.sqrt(tol)
            log_ml = new
            if done:
                break

        self.X, self.y, self.K = X, y, K
        self.fit_ = EPFit(tau, nu, mu, Sigma, L, log_ml, sweep, history)
        self._fitted = True
        return self

    @staticmethod
    def _posterior(K, tau, nu):
        """``Sigma = K - K S^(1/2) B^-1 S^(1/2) K`` and ``mu = Sigma nu``, via B."""
        n = K.shape[0]
        sq = np.sqrt(tau)
        L = np.linalg.cholesky(np.eye(n) + sq[:, None] * K * sq[None, :])
        V = solve_lower(L, sq[:, None] * K)
        Sigma = K - V.T @ V
        return Sigma, Sigma @ nu, L

    def _log_Z(self, y, tau, nu, Sigma, mu, L):
        d = np.diag(Sigma)
        tau_c = 1.0 / d - tau
        if np.any(tau_c <= 0):
            raise FloatingPointError("a cavity precision is not positive")
        var_c = 1.0 / tau_c
        mu_c = (mu / d - nu) * var_c
        log_Zhat = sum(tilted_moments(self.likelihood, y[i], mu_c[i], var_c[i])[0]
                       for i in range(len(y)))
        r = 1.0 + tau * var_c
        return float(
            log_Zhat
            + 0.5 * np.sum(np.log(r))
            - np.sum(np.log(np.diag(L)))
            + 0.5 * float(nu @ Sigma @ nu)
            + np.sum((tau * mu_c ** 2 - 2.0 * mu_c * nu - nu ** 2 * var_c) / (2.0 * r)))

    def site_residual(self) -> float:
        """Max mismatch between ``q``'s marginals and the tilted moments.

        At a fixed point of EP every marginal of ``q`` has the mean and variance
        of its own tilted distribution; that is the definition of the fixed
        point. Computed by a separate route from the update (fresh cavities,
        fresh quadrature), so it is a check on the fit and not an identity.
        """
        assert self._fitted, "call fit() first"
        fit = self.fit_
        d = np.diag(fit.Sigma)
        tau_c = 1.0 / d - fit.tau
        var_c = 1.0 / tau_c
        mu_c = (fit.mu / d - fit.nu) * var_c
        worst = 0.0
        for i in range(len(self.y)):
            _, m, v = tilted_moments(self.likelihood, self.y[i], mu_c[i], var_c[i])
            worst = max(worst, abs(m - fit.mu[i]), abs(v - d[i]))
        return worst

    # -- prediction ----------------------------------------------------------
    def predict(self, Xs) -> "tuple[np.ndarray, np.ndarray]":
        """Latent predictive mean and variance at Xs (R&W Alg. 3.6)."""
        assert self._fitted, "call fit() first"
        Xs = np.atleast_2d(np.asarray(Xs, dtype=float))
        fit = self.fit_
        sq = np.sqrt(fit.tau)
        Ks = self.kernel(self.X, Xs)
        z = sq * cho_solve(fit.L, sq * (self.K @ fit.nu))
        mean = Ks.T @ (fit.nu - z)
        v = solve_lower(fit.L, sq[:, None] * Ks)
        var = np.diag(self.kernel(Xs, Xs)).copy() - np.sum(v ** 2, axis=0)
        return mean, np.maximum(var, 0.0)

    def predict_prob(self, Xs, nodes: int = 64) -> "tuple[np.ndarray, np.ndarray]":
        """``E[y* | y]`` averaged over the latent, by Gauss-Hermite, as in Laplace."""
        mean, var = self.predict(Xs)
        x, w = np.polynomial.hermite_e.hermegauss(int(nodes))
        w = w / np.sqrt(2.0 * np.pi)
        grid = mean[:, None] + np.sqrt(var)[:, None] * x[None, :]
        return (self.likelihood.mean(grid) @ w), var

    def log_marginal_likelihood(self) -> float:
        """``log Z_EP``. Not a bound in either direction."""
        assert self._fitted, "call fit() first"
        return self.fit_.log_ml

    def log_evidence_grad(self) -> "tuple[float, np.ndarray]":
        """``log Z_EP`` and its gradient w.r.t. the kernel's ``theta``.

        Returns ``(log_ml, grad)`` with ``grad`` in the kernel's ``theta``
        order (log-space, free parameters only), the same contract as
        :meth:`gp.laplace.LaplaceGP.log_evidence_grad`.

        The derivation (theory §10.8; R&W §5.5.2). ``log Z_EP`` depends on
        theta directly through ``K`` and indirectly through every site
        parameter, since the sites are refit when ``K`` changes. At a fixed
        point of EP the indirect part is zero: ``log Z_EP`` is stationary in
        the site parameters there. What is left is the
        derivative of a Gaussian log marginal likelihood with the sites
        standing in for the data,

            d log Z_EP / d theta_j = 1/2 b^T C_j b - 1/2 tr(R C_j),

        with ``C_j = dK/dtheta_j``, ``R = (K + S~^-1)^-1 = S~^(1/2) B^-1
        S~^(1/2)`` and ``b = (K + S~^-1)^-1 mu~ = nu~ - R K nu~``. Both are
        written so nothing divides by a site precision, for the same reason
        the evidence is.

        Compared with Laplace's gradient there is no implicit term and no
        third derivative of the likelihood. The price is that the formula is
        exact only at the fixed point: stopped ``delta`` short in the site
        parameters, it is off by ``O(delta)``. ``fit``'s default tolerance
        leaves that below 1e-6 in the cases ``tests/test_ep.py`` runs, and the
        same tests show the error appearing when EP is stopped after two
        sweeps.

        Examples
        --------
        With a Gaussian likelihood EP is exact, so this must reproduce
        ``GPRegressor.lml_and_grad``:

        >>> import numpy as np
        >>> from gp.gp import GPRegressor
        >>> from gp.kernels import RBF
        >>> from gp.laplace import GaussianLikelihood
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(12, 1))
        >>> y = np.sin(3 * X[:, 0]) + 0.1 * rng.normal(size=12)
        >>> m = EPGP(RBF(s2=1.3, l=0.7), GaussianLikelihood(0.05)).fit(X, y)
        >>> v, g = m.log_evidence_grad()
        >>> exact = GPRegressor(RBF(s2=1.3, l=0.7), noise_var=0.05)
        >>> ve, ge = exact.lml_and_grad(X, y)
        >>> bool(abs(v - ve) < 1e-8), bool(np.allclose(g, ge[:2], atol=1e-7))
        (True, True)
        """
        assert self._fitted, "call fit() first"
        fit = self.fit_
        n = self.X.shape[0]
        sq = np.sqrt(fit.tau)
        # R = sqrt(S) B^-1 sqrt(S), symmetrized: the two triangular solves are
        # not exact transposes in floating point.
        R = sq[:, None] * cho_solve(fit.L, np.diag(sq))
        R = 0.5 * (R + R.T)
        b = fit.nu - R @ (self.K @ fit.nu)
        grads = []
        for dK in self.kernel.grads(self.X):
            # the jitter scales with K, so it moves with theta too; this is
            # the derivative of the matrix the fit used.
            C = dK + np.eye(n) * (self.jitter * float(np.mean(np.diag(dK))))
            grads.append(0.5 * float(b @ C @ b) - 0.5 * float(np.sum(R * C)))
        return fit.log_ml, np.array(grads)


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
def maximize_evidence(kernel, likelihood, X, y, lr: float = 0.05,
                      steps: int = 200, jitter: float = EPGP.JITTER,
                      callback=None):
    """ML-II on ``log Z_EP``, by gradient ascent.

    Returns ``(fitted_model, history)``; ``kernel`` is left at the best
    hyperparameters found. The EP counterpart of
    :func:`gp.laplace.maximize_evidence`, with the same two inherited caveats:
    the surface can be multimodal, so one ascent finds one basin, and the
    objective is an approximate evidence, so its optimum is the optimum of the
    approximation.

    Every step refits EP from zero sites. A step where EP fails (a cavity
    precision that is not positive, a Cholesky that breaks) returns a hugely
    negative value and a zero gradient, so it is wasted and never selected.
    """
    theta0 = np.asarray(kernel.theta, dtype=float).copy()

    def value_and_grad(theta):
        kernel.theta = theta
        try:
            return EPGP(kernel, likelihood, jitter).fit(X, y).log_evidence_grad()
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return -1e300, np.zeros_like(theta)

    best, history = adam_maximize(
        value_and_grad, theta0, lr=lr, steps=steps, callback=callback
    )
    kernel.theta = best
    return EPGP(kernel, likelihood, jitter).fit(X, y), history
