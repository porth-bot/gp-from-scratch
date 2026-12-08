"""SVGP: the uncollapsed sparse bound, so q(u) can be fitted on minibatches.

The Titsias bound in gp/sparse.py optimizes q(u) analytically, which is what
makes it tight and cheap and also what ties it to the whole of y: every
evaluation touches all n points. Hensman, Fusi & Lawrence (2013) keep
q(u) = N(m, S) explicit instead. The bound is then a sum over data points plus
one KL term, so an unbiased estimate needs only a minibatch.

This module implements that half of SVGP: q(u) only. The kernel
hyperparameters, sigma^2 and Z are held fixed (typically at an SGPR fit), and
the gradients of the uncollapsed bound in them are not implemented. What is
here is the part with a closed-form answer to check against: at fixed
(theta, sigma^2, Z) the best q(u) is the one SGPR already computes, and the
uncollapsed bound there equals SGPR's collapsed F exactly (theory Sec. 9.9).

Whitened coordinates. With Luu = chol(Kuu + jitter I), write u = Luu v, so the
prior is v ~ N(0, I) and q(v) = N(m, S). With A = Luu^-1 Kuf (the same A as
SGPR), the latent mean at x_i is a_i^T m, where a_i is A's i-th column, and

    L(q) = sum_i [ log N(y_i | a_i^T m, sigma^2)
                   - (lambda_i + a_i^T S a_i) / (2 sigma^2) ]
           - KL( N(m, S) || N(0, I) ),

    lambda_i = k(x_i, x_i) - ||a_i||^2   (SGPR's shortfall, lambda_diag()).

The data term is a sum over i, so (n / b) times the sum over a minibatch of
size b is an unbiased estimate of it.

Natural gradients. In natural parameters (eta = S^-1 m, Lambda = S^-1) the
natural-gradient step of size rho on this bound is an interpolation toward a
target that is linear in the data:

    Lambda <- (1 - rho) Lambda + rho [ I + (n / b) sigma^-2 A_B A_B^T ],
    eta    <- (1 - rho) eta    + rho [     (n / b) sigma^-2 A_B y_B   ].

With the full batch and rho = 1 one step lands on the optimum from anywhere.
With rho_t = 1/t the iterate is the plain average of the batch targets seen so
far, so one pass over an equal-size partition of the data reproduces the
full-batch target, and therefore the collapsed optimum, to float precision.
That is ``tests/test_svgp.py``'s sharpest check, and it is a property of the
Gaussian likelihood (the target is linear in y), not of SVGP in general.

Memory. ``setup(X, y, store=False)`` keeps only X, y and Luu and forms each
batch's columns of A (and its lambda_i) when the batch is used, so a fit
holds O(b M) of A at a time instead of O(n M). The same reading cuts the other
way, and it is worth stating because it is easy to get wrong: the collapsed
bound at fixed (theta, sigma^2, Z) needs y only through A A^T, A y, y^T y and
sum(lambda), which are sums over points, so it streams in the same chunks. The
1/t pass above *is* that streamed computation. At fixed hyperparameters,
minibatching buys no n the collapsed bound cannot reach; what it buys in
Hensman et al. is a hyperparameter step that does not wait for a full pass,
and that is the half not implemented here.

Lambda stays positive definite along the way: every target is at least I, and
a convex combination of positive definite matrices is positive definite.

References
----------
Hensman, Fusi & Lawrence (2013), Gaussian processes for big data.
Titsias (2009), Variational learning of inducing variables in sparse GPs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from gp.linalg import cho_solve, solve_lower
from gp.sparse import kernel_diag

if TYPE_CHECKING:
    from gp.kernels import Kernel


class SVGP:
    """q(u) = N(m, S) in whitened coordinates, fitted by natural gradients.

    Parameters
    ----------
    kernel : gp.kernels.Kernel
        Held fixed; nothing here moves its hyperparameters.
    Z : array of shape (M, d)
        Inducing inputs, held fixed. Copied on construction.
    noise_var : float
        Observation-noise variance sigma^2, held fixed.
    jitter : float
        Loading on Kuu relative to its mean diagonal, the same convention and
        default as ``SGPR`` so the two share A exactly.

    Starts at the prior, q(v) = N(0, I).

    Examples
    --------
    One full-batch natural-gradient step with rho = 1 lands on the collapsed
    optimum, so the uncollapsed bound equals SGPR's F:

    >>> import numpy as np
    >>> from gp.kernels import RBF
    >>> from gp.sparse import SGPR
    >>> rng = np.random.default_rng(0)
    >>> X = np.sort(rng.uniform(-3, 3, 60)).reshape(-1, 1)
    >>> y = np.sin(X).ravel() + 0.1 * rng.standard_normal(60)
    >>> Z = np.linspace(-3, 3, 8).reshape(-1, 1)
    >>> sgpr = SGPR(RBF(s2=1.0, l=1.0), Z=Z, noise_var=0.05).fit(X, y)
    >>> svgp = SVGP(RBF(s2=1.0, l=1.0), Z=Z, noise_var=0.05).setup(X, y)
    >>> _ = svgp.natgrad_step(np.arange(60), rho=1.0)
    >>> bool(abs(svgp.elbo() - sgpr.elbo()) < 1e-9)
    True
    """

    JITTER = 1e-10
    CHUNK = 4096        # points per chunk for full-data sums when A is not stored

    def __init__(self, kernel: "Kernel", Z: np.ndarray, noise_var: float = 0.1,
                 jitter: float = JITTER):
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        if Z.shape[0] < 1:
            raise ValueError("need at least one inducing point")
        if noise_var <= 0:
            raise ValueError("noise_var must be positive")
        if jitter < 0:
            raise ValueError("jitter must be non-negative")
        self.kernel = kernel
        self.Z = Z.copy()
        self.noise_var = float(noise_var)
        self.jitter = float(jitter)
        M = self.Z.shape[0]
        # Natural parameters of q(v): Lambda = S^-1, eta = S^-1 m. The prior.
        self.Lam = np.eye(M)
        self.eta = np.zeros(M)
        self._ready = False

    @property
    def n_inducing(self) -> int:
        return int(self.Z.shape[0])

    # -- the data-dependent pieces, computed once -------------------------------

    def setup(self, X: np.ndarray, y: np.ndarray, store: bool = True) -> "SVGP":
        """Factor Kuu and, with ``store``, form A = Luu^-1 Kuf and lambda_i.

        ``store=True`` keeps A and lambda for all n points, O(n M), so the
        minibatch and full-batch code paths read the same stored numbers, which
        is what the exactness tests need. ``store=False`` keeps neither
        and forms each batch's columns on demand (``columns``), so memory is
        O(b M) for a batch of size b; full-data quantities (``elbo``) are then
        accumulated in chunks of ``CHUNK`` points. q(u) is left where it was.
        """
        self.X = np.atleast_2d(np.asarray(X, dtype=float))
        self.y = np.asarray(y, dtype=float)
        if self.X.shape[1] != self.Z.shape[1]:
            raise ValueError(
                f"inducing inputs have {self.Z.shape[1]} dims, data has "
                f"{self.X.shape[1]}"
            )
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError("X and y disagree on n")
        M = self.n_inducing
        Kuu = self.kernel(self.Z, self.Z)
        Kuu = Kuu + self.jitter * float(np.mean(np.diag(Kuu))) * np.eye(M)
        self.L_uu = np.linalg.cholesky(Kuu)
        self.A: "np.ndarray | None" = None
        self.lam: "np.ndarray | None" = None
        if store:
            self.A, self.lam = self._form(self.X)                       # (M, n)
        self._ready = True
        return self

    def _form(self, X: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
        """A's columns and lambda_i for the rows of X."""
        A = solve_lower(self.L_uu, self.kernel(self.Z, X))
        lam = np.maximum(kernel_diag(self.kernel, X) - np.sum(A**2, axis=0), 0.0)
        return A, lam

    @property
    def stored(self) -> bool:
        """True when A and lambda are held for all n points."""
        return self.A is not None

    def columns(self, idx: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """(A_B, lambda_B, y_B) for the points idx, read or formed on demand."""
        assert self._ready
        idx = np.asarray(idx)
        if self.A is not None and self.lam is not None:
            return self.A[:, idx], self.lam[idx], self.y[idx]
        A_B, lam_B = self._form(self.X[idx])
        return A_B, lam_B, self.y[idx]

    def _chunks(self) -> Iterator[np.ndarray]:
        """All n indices in consecutive chunks, for full-data sums."""
        if self.stored:
            yield np.arange(self.n)
            return
        for start in range(0, self.n, self.CHUNK):
            yield np.arange(start, min(start + self.CHUNK, self.n))

    @property
    def n(self) -> int:
        assert self._ready
        return int(self.y.shape[0])

    # -- q(v) in the moment parameterization ------------------------------------

    def moments(self) -> "tuple[np.ndarray, np.ndarray]":
        """(m, S) from the stored natural parameters."""
        L = np.linalg.cholesky(self.Lam)
        m = cho_solve(L, self.eta)
        S = cho_solve(L, np.eye(self.n_inducing))
        return m, 0.5 * (S + S.T)

    def set_moments(self, m: np.ndarray, S: np.ndarray) -> None:
        """Install q(v) = N(m, S) directly. S must be symmetric positive definite."""
        m = np.asarray(m, dtype=float)
        S = np.asarray(S, dtype=float)
        L = np.linalg.cholesky(S)                  # raises if S is not PD
        Lam = cho_solve(L, np.eye(self.n_inducing))
        self.Lam = 0.5 * (Lam + Lam.T)
        self.eta = self.Lam @ m

    # -- the bound ---------------------------------------------------------------

    def kl(self) -> float:
        """KL( N(m, S) || N(0, I) ) = (tr S + m^T m - M - log|S|) / 2."""
        m, S = self.moments()
        L_S = np.linalg.cholesky(S)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L_S))))
        return 0.5 * float(np.trace(S) + m @ m - self.n_inducing - logdet)

    def data_term(self, idx: "np.ndarray | None" = None) -> float:
        """sum over idx of E_q[log p(y_i | f_i)], each with its shortfall.

        With idx=None, all n points (in chunks when A is not stored). The full
        bound is data_term() - kl().
        """
        assert self._ready
        if idx is None:
            return sum(self.data_term(c) for c in self._chunks())
        m, S = self.moments()
        A, lam, y = self.columns(idx)
        s2 = self.noise_var
        resid = y - A.T @ m
        quad_S = np.sum(A * (S @ A), axis=0)                # a_i^T S a_i
        return float(
            -0.5 * len(y) * np.log(2.0 * np.pi * s2)
            - 0.5 * np.sum(resid**2) / s2
            - 0.5 * np.sum(lam + quad_S) / s2
        )

    def elbo(self) -> float:
        """The uncollapsed bound L(q) on the exact log evidence, all n points."""
        return self.data_term() - self.kl()

    def elbo_estimate(self, idx: np.ndarray) -> float:
        """Unbiased minibatch estimate of elbo(): (n / b) data_term(idx) - kl()."""
        idx = np.asarray(idx)
        return self.n / len(idx) * self.data_term(idx) - self.kl()

    # -- natural gradients -------------------------------------------------------

    def natgrad_target(self, idx: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
        """(Lambda, eta) of the full step from a minibatch: where rho = 1 lands."""
        A_B, _, y_B = self.columns(idx)
        w = self.n / len(A_B.T) / self.noise_var
        Lam_t = np.eye(self.n_inducing) + w * (A_B @ A_B.T)
        eta_t = w * (A_B @ y_B)
        return 0.5 * (Lam_t + Lam_t.T), eta_t

    def natgrad_step(self, idx: np.ndarray, rho: float) -> "SVGP":
        """One natural-gradient step of size rho in (0, 1] on minibatch idx."""
        if not 0.0 < rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        Lam_t, eta_t = self.natgrad_target(idx)
        self.Lam = (1.0 - rho) * self.Lam + rho * Lam_t
        self.eta = (1.0 - rho) * self.eta + rho * eta_t
        return self

    def fit(self, X: np.ndarray, y: np.ndarray, batch_size: int, epochs: int = 1,
            rho: "Callable[[int], float] | float" = lambda t: 1.0 / t,
            rng: "np.random.Generator | None" = None,
            callback: "Callable[[int, SVGP], None] | None" = None,
            store: bool = True) -> "SVGP":
        """Natural-gradient passes over shuffled minibatches.

        ``rho`` is a constant or a schedule t -> rho_t with t counted from 1
        across epochs. The default 1/t averages the batch targets, which makes
        the first epoch exact when batch_size divides n; a constant rho < 1
        instead keeps a stationary spread around the optimum whose size grows
        with rho and shrinks with batch_size. A last short batch is dropped, so
        every step uses the same b and the (n / b) scaling stays unbiased.
        ``store`` is passed to ``setup``; False keeps memory at O(b M).
        """
        self.setup(X, y, store=store)
        if not 1 <= batch_size <= self.n:
            raise ValueError("batch_size must be in [1, n]")
        rng = np.random.default_rng() if rng is None else rng
        schedule = rho if callable(rho) else (lambda t, r=float(rho): r)
        t = 0
        for _ in range(epochs):
            for idx in _batches(rng.permutation(self.n), batch_size):
                t += 1
                self.natgrad_step(idx, schedule(t))
                if callback is not None:
                    callback(t, self)
        return self

    # -- prediction ---------------------------------------------------------------

    def predict(self, Xs: np.ndarray,
                include_noise: bool = False) -> "tuple[np.ndarray, np.ndarray]":
        """Latent mean and variance at Xs under the current q(u).

        mean = As^T m and var = k** - ||As||^2 + As^T S As with As = Luu^-1 Ku*.
        At the optimal q this is SGPR's predict, term for term.
        """
        assert self._ready
        Xs = np.atleast_2d(np.asarray(Xs, dtype=float))
        As = solve_lower(self.L_uu, self.kernel(self.Z, Xs))
        m, S = self.moments()
        mean = As.T @ m
        var = (kernel_diag(self.kernel, Xs) - np.sum(As**2, axis=0)
               + np.sum(As * (S @ As), axis=0))
        var = np.maximum(var, 0.0)
        if include_noise:
            var = var + self.noise_var
        return mean, var


def _batches(order: np.ndarray, b: int) -> Iterator[np.ndarray]:
    """Consecutive full batches of size b from a permutation; the remainder is dropped."""
    for start in range(0, len(order) - b + 1, b):
        yield order[start:start + b]
