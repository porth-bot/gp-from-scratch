"""SVGP's q(u) half, checked against the collapsed bound it must reduce to.

At fixed (theta, sigma^2, Z) the best q(u) has a closed form, and SGPR in
gp/sparse.py already computes both it and the bound there. So every test
below compares the uncollapsed, minibatched object to an implementation that
is already pinned to the exact GP at Z = X (tests/test_sparse.py), rather than
to numbers typed in by hand.
"""

import numpy as np
import pytest

from gp.kernels import RBF, Matern
from gp.sparse import SGPR
from gp.svgp import SVGP


def _data(seed=0, n=96):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-4, 4, n)).reshape(-1, 1)
    y = np.sin(1.3 * X).ravel() + 0.2 * X.ravel() + 0.15 * rng.standard_normal(n)
    return X, y


def _pair(kernel_factory=lambda: RBF(s2=1.2, l=0.8), M=10, noise_var=0.04, seed=0):
    X, y = _data(seed)
    Z = np.linspace(-4, 4, M).reshape(-1, 1)
    sgpr = SGPR(kernel_factory(), Z=Z, noise_var=noise_var).fit(X, y)
    svgp = SVGP(kernel_factory(), Z=Z, noise_var=noise_var).setup(X, y)
    return X, y, sgpr, svgp


def _optimum(svgp):
    Lam, eta = svgp.natgrad_target(np.arange(svgp.n))
    return Lam, eta


@pytest.mark.parametrize("factory", [lambda: RBF(s2=1.2, l=0.8),
                                     lambda: Matern(s2=0.9, l=1.1, nu=1.5)])
def test_full_batch_unit_step_reaches_the_collapsed_bound(factory):
    X, y, sgpr, svgp = _pair(factory)
    before = svgp.elbo()
    svgp.natgrad_step(np.arange(svgp.n), rho=1.0)
    assert svgp.elbo() == pytest.approx(sgpr.elbo(), abs=1e-9)
    assert before < svgp.elbo()


def test_the_optimum_is_a_maximum_over_q():
    """F is the max over q(u), so any other Gaussian q must score below it."""
    X, y, sgpr, svgp = _pair()
    svgp.natgrad_step(np.arange(svgp.n), rho=1.0)
    m_star, S_star = svgp.moments()
    rng = np.random.default_rng(1)
    M = svgp.n_inducing
    for _ in range(20):
        R = 0.3 * rng.standard_normal((M, M))
        S = S_star + R @ R.T
        m = m_star + 0.2 * rng.standard_normal(M)
        svgp.set_moments(m, S)
        assert svgp.elbo() < sgpr.elbo()


def test_predictions_at_the_optimum_are_sgprs():
    X, y, sgpr, svgp = _pair()
    svgp.natgrad_step(np.arange(svgp.n), rho=1.0)
    Xs = np.linspace(-6, 6, 50).reshape(-1, 1)
    mu_a, var_a = sgpr.predict(Xs)
    mu_b, var_b = svgp.predict(Xs)
    np.testing.assert_allclose(mu_b, mu_a, atol=1e-9)
    np.testing.assert_allclose(var_b, var_a, atol=1e-9)
    # far from every inducing point the band relaxes to the prior, as in SGPR
    _, v_far = svgp.predict(np.array([[40.0]]))
    assert v_far[0] == pytest.approx(1.2, rel=1e-9)


def test_one_epoch_of_running_averages_is_exact():
    """rho_t = 1/t over an equal-size partition averages the batch targets,
    and the average of the targets is the full-batch target."""
    X, y, sgpr, svgp = _pair()
    Lam_star, eta_star = _optimum(svgp)
    svgp.fit(X, y, batch_size=12, epochs=1, rng=np.random.default_rng(3))
    np.testing.assert_allclose(svgp.Lam, Lam_star, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(svgp.eta, eta_star, rtol=1e-12, atol=1e-10)
    assert svgp.elbo() == pytest.approx(sgpr.elbo(), abs=1e-8)


def test_a_partial_epoch_is_not_exact():
    """The exactness above is the partition, not luck: stop one batch short
    and the iterate is an average over a subset, which is off the optimum."""
    X, y, sgpr, svgp = _pair()
    seen = []
    svgp.fit(X, y, batch_size=12, epochs=1, rng=np.random.default_rng(3),
             callback=lambda t, s: seen.append(s.elbo()))
    assert len(seen) == 8
    assert seen[-2] < sgpr.elbo() - 1e-3
    assert seen[-1] == pytest.approx(sgpr.elbo(), abs=1e-8)


def test_a_short_last_batch_is_dropped():
    """96 points in batches of 10: nine full batches per epoch, never a tenth
    of 6, whose (n / b) weight would be on a different batch size."""
    X, y, sgpr, svgp = _pair()
    sizes = []
    orig = svgp.natgrad_step
    svgp.natgrad_step = lambda idx, rho: (sizes.append(len(idx)), orig(idx, rho))[1]
    svgp.fit(X, y, batch_size=10, epochs=2, rng=np.random.default_rng(9))
    assert sizes == [10] * 18


def test_a_constant_step_contracts_by_exactly_one_minus_rho():
    X, y, sgpr, svgp = _pair()
    Lam_star, eta_star = _optimum(svgp)
    rho = 0.3
    err0 = np.linalg.norm(svgp.Lam - Lam_star)
    for t in range(1, 6):
        svgp.natgrad_step(np.arange(svgp.n), rho=rho)
        err = np.linalg.norm(svgp.Lam - Lam_star)
        assert err == pytest.approx((1 - rho) ** t * err0, rel=1e-10)


def test_a_constant_step_on_minibatches_does_not_converge():
    """Constant rho < 1 keeps averaging fresh noise, so the bound hovers below
    F rather than reaching it; the 1/t schedule on the same batches does reach it."""
    X, y, sgpr, svgp = _pair()
    svgp.fit(X, y, batch_size=8, epochs=30, rho=0.2, rng=np.random.default_rng(4))
    gap_const = sgpr.elbo() - svgp.elbo()
    assert gap_const > 1e-3
    svgp2 = SVGP(RBF(s2=1.2, l=0.8), Z=svgp.Z, noise_var=0.04)
    svgp2.fit(X, y, batch_size=8, epochs=30, rng=np.random.default_rng(4))
    assert sgpr.elbo() - svgp2.elbo() < 1e-8


def test_minibatch_estimates_average_to_the_full_bound_over_a_partition():
    X, y, sgpr, svgp = _pair()
    rng = np.random.default_rng(5)
    m = rng.standard_normal(svgp.n_inducing)
    R = rng.standard_normal((svgp.n_inducing,) * 2)
    svgp.set_moments(m, 0.1 * R @ R.T + 0.5 * np.eye(svgp.n_inducing))
    parts = np.split(rng.permutation(svgp.n), 6)
    est = np.mean([svgp.elbo_estimate(p) for p in parts])
    assert est == pytest.approx(svgp.elbo(), rel=1e-12)


def test_data_term_matches_monte_carlo_over_f():
    """E_q[log p(y_i|f_i)] by sampling u from q and f from p(f|u), against the
    closed form: catches a missing shortfall or a wrong quadratic term."""
    X, y, sgpr, svgp = _pair()
    rng = np.random.default_rng(6)
    M = svgp.n_inducing
    R = rng.standard_normal((M, M))
    svgp.set_moments(rng.standard_normal(M), 0.05 * R @ R.T + 0.1 * np.eye(M))
    m, S = svgp.moments()
    idx = np.arange(0, svgp.n, 7)
    A = svgp.A[:, idx]
    mu_v = rng.standard_normal((200_000, M)) @ np.linalg.cholesky(S).T + m
    f = mu_v @ A + np.sqrt(svgp.lam[idx]) * rng.standard_normal((200_000, len(idx)))
    s2 = svgp.noise_var
    ll = -0.5 * np.log(2 * np.pi * s2) - 0.5 * (y[idx] - f) ** 2 / s2
    mc = float(np.sum(ll.mean(axis=0)))
    se = float(np.sqrt(np.sum(ll.var(axis=0)) / 200_000))
    assert abs(svgp.data_term(idx) - mc) < 5 * se


def test_kl_matches_the_closed_form_in_a_direct_computation():
    X, y, sgpr, svgp = _pair()
    rng = np.random.default_rng(7)
    M = svgp.n_inducing
    R = rng.standard_normal((M, M))
    m, S = rng.standard_normal(M), 0.2 * R @ R.T + 0.3 * np.eye(M)
    svgp.set_moments(m, S)
    _, logdet = np.linalg.slogdet(S)
    assert svgp.kl() == pytest.approx(0.5 * (np.trace(S) + m @ m - M - logdet), rel=1e-10)
    svgp.set_moments(np.zeros(M), np.eye(M))
    assert svgp.kl() == pytest.approx(0.0, abs=1e-12)


def test_the_bound_never_exceeds_the_exact_evidence():
    from gp.gp import GPRegressor
    X, y, sgpr, svgp = _pair()
    exact = GPRegressor(RBF(s2=1.2, l=0.8), noise_var=0.04).fit(X, y)
    svgp.fit(X, y, batch_size=16, epochs=3, rng=np.random.default_rng(8))
    assert svgp.elbo() <= exact.log_marginal_likelihood()


def test_bad_arguments_raise():
    X, y = _data()
    Z = np.linspace(-4, 4, 5).reshape(-1, 1)
    with pytest.raises(ValueError):
        SVGP(RBF(), Z=Z, noise_var=0.0)
    with pytest.raises(ValueError):
        SVGP(RBF(), Z=np.zeros((0, 1)))
    s = SVGP(RBF(), Z=Z).setup(X, y)
    with pytest.raises(ValueError):
        s.natgrad_step(np.arange(4), rho=0.0)
    with pytest.raises(ValueError):
        s.natgrad_step(np.arange(4), rho=1.5)
    with pytest.raises(ValueError):
        s.fit(X, y, batch_size=0)
    with pytest.raises(ValueError):
        SVGP(RBF(), Z=np.zeros((3, 2))).setup(X, y)


# -- store=False: A formed per batch, never for all n at once -------------------

def test_streamed_columns_match_the_stored_ones():
    """On-demand columns are the stored columns, so the two modes are one model."""
    X, y, _, stored = _pair()
    streamed = SVGP(RBF(s2=1.2, l=0.8), Z=stored.Z, noise_var=0.04).setup(X, y, store=False)
    assert stored.stored and not streamed.stored
    idx = np.random.default_rng(5).permutation(len(y))[:17]
    for got, want in zip(streamed.columns(idx), stored.columns(idx)):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_a_streamed_pass_reaches_the_collapsed_bound():
    """One 1/t pass with A formed per batch lands on SGPR's optimum, and the
    full bound accumulated in chunks (smaller than n, not dividing it) is F."""
    X, y, sgpr, stored = _pair()
    Lam_star, eta_star = _optimum(stored)
    streamed = SVGP(RBF(s2=1.2, l=0.8), Z=stored.Z, noise_var=0.04)
    streamed.CHUNK = 25
    streamed.fit(X, y, batch_size=12, epochs=1, rng=np.random.default_rng(3), store=False)
    assert streamed.A is None
    np.testing.assert_allclose(streamed.Lam, Lam_star, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(streamed.eta, eta_star, rtol=1e-12, atol=1e-10)
    assert streamed.elbo() == pytest.approx(sgpr.elbo(), abs=1e-8)
    for got, want in zip(streamed.predict(X[::7]), sgpr.predict(X[::7])):
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-10)


def test_a_streamed_fit_holds_a_batch_of_a_not_all_of_it():
    """The point of store=False, measured with tracemalloc. Doubling n adds
    about 8 bytes per point to a streamed pass's peak (the shuffled index
    array) and at least 8 M bytes per point to a stored one (A itself)."""
    import tracemalloc

    M, b = 32, 400
    Z = np.linspace(-4, 4, M).reshape(-1, 1)

    def peak(n, store):
        rng = np.random.default_rng(0)
        X = rng.uniform(-4, 4, (n, 1))
        y = np.sin(X).ravel() + 0.1 * rng.standard_normal(n)
        model = SVGP(RBF(s2=1.0, l=0.7), Z=Z, noise_var=0.01)
        tracemalloc.start()
        model.fit(X, y, batch_size=b, epochs=1, rng=np.random.default_rng(1), store=store)
        _, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top

    n = 20_000
    per_point_stored = (peak(2 * n, True) - peak(n, True)) / n
    per_point_streamed = (peak(2 * n, False) - peak(n, False)) / n
    assert per_point_stored >= 8 * M
    assert per_point_streamed <= 16


# -- gradients in the hyperparameters and Z, at fixed q(v) ---------------------


def _rebuilt(svgp, params=None, Z=None):
    """The bound after moving (theta, log sigma^2) or Z, with q(v) left alone."""
    kernel, s2, Z0 = svgp.kernel, svgp.noise_var, svgp.Z
    theta0 = kernel.theta.copy()
    try:
        if params is not None:
            kernel.theta = params[:-1]
            svgp.noise_var = float(np.exp(params[-1]))
        if Z is not None:
            svgp.Z = Z
        return svgp.setup(svgp.X, svgp.y, store=svgp.stored).elbo()
    finally:
        kernel.theta = theta0
        svgp.noise_var, svgp.Z = s2, Z0
        svgp.setup(svgp.X, svgp.y, store=svgp.stored)


def _fd_params(svgp, h=1e-5):
    p0 = np.concatenate([svgp.kernel.theta, [np.log(svgp.noise_var)]])
    out = np.empty_like(p0)
    for i in range(len(p0)):
        e = np.zeros_like(p0)
        e[i] = h
        out[i] = (_rebuilt(svgp, params=p0 + e) - _rebuilt(svgp, params=p0 - e)) / (2 * h)
    return out


def _fd_Z(svgp, h=1e-5):
    Z0 = svgp.Z.copy()
    out = np.empty_like(Z0)
    for i in np.ndindex(*Z0.shape):
        e = np.zeros_like(Z0)
        e[i] = h
        out[i] = (_rebuilt(svgp, Z=Z0 + e) - _rebuilt(svgp, Z=Z0 - e)) / (2 * h)
    return out


def _arbitrary_q(svgp, seed=3):
    """A q(v) that is neither the prior nor the optimum."""
    rng = np.random.default_rng(seed)
    M = svgp.n_inducing
    R = 0.4 * rng.standard_normal((M, M))
    svgp.set_moments(0.7 * rng.standard_normal(M), 0.3 * np.eye(M) + R @ R.T)


@pytest.mark.parametrize("factory", [lambda: RBF(s2=1.2, l=0.8),
                                     lambda: Matern(s2=0.9, l=1.1, nu=2.5)])
def test_gradients_match_finite_differences_at_an_arbitrary_q(factory):
    """Away from the optimum, where the collapsed bound's gradient is no guide."""
    X, y, sgpr, svgp = _pair(factory)
    _arbitrary_q(svgp)
    _, g_params, g_Z = svgp.elbo_grads()
    fd_p, fd_Z = _fd_params(svgp), _fd_Z(svgp)
    assert np.max(np.abs(g_params - fd_p)) < 1e-6 * np.max(np.abs(fd_p))
    assert np.max(np.abs(g_Z - fd_Z)) < 1e-6 * np.max(np.abs(fd_Z))


def test_gradients_at_the_optimal_q_are_the_collapsed_bounds():
    """The bound is stationary in q at its optimum, so the partial derivative
    at fixed q equals the total derivative of the collapsed F."""
    X, y, sgpr, svgp = _pair()
    svgp.natgrad_step(np.arange(svgp.n), rho=1.0)
    value, g_params, g_Z = svgp.elbo_grads()
    F, c_params, c_Z = sgpr.elbo_and_grads()
    assert value == pytest.approx(F, abs=1e-9)
    assert np.max(np.abs(g_params - c_params)) < 1e-8 * np.max(np.abs(c_params))
    assert np.max(np.abs(g_Z - c_Z)) < 1e-8 * np.max(np.abs(c_Z))


def test_away_from_the_optimum_they_are_not_the_collapsed_bounds():
    """Guards the test above against passing because q is ignored."""
    X, y, sgpr, svgp = _pair()
    _arbitrary_q(svgp)
    _, g_params, g_Z = svgp.elbo_grads()
    _, c_params, c_Z = sgpr.elbo_and_grads()
    assert np.max(np.abs(g_params - c_params)) > 1e-2 * np.max(np.abs(c_params))
    assert np.max(np.abs(g_Z - c_Z)) > 1e-2 * np.max(np.abs(c_Z))


def test_minibatch_gradients_average_to_the_full_ones_over_a_partition():
    X, y, sgpr, svgp = _pair()
    _arbitrary_q(svgp)
    _, g_params, g_Z = svgp.elbo_grads()
    order = np.random.default_rng(5).permutation(svgp.n)
    parts = [svgp.elbo_grads(idx) for idx in order.reshape(8, 12)]
    assert np.allclose(np.mean([p[1] for p in parts], axis=0), g_params,
                       rtol=1e-11, atol=1e-11)
    assert np.allclose(np.mean([p[2] for p in parts], axis=0), g_Z,
                       rtol=1e-11, atol=1e-11)
    assert parts[0][0] == pytest.approx(svgp.elbo_estimate(order[:12]))
    # one batch alone is an estimate, not the answer
    assert np.max(np.abs(parts[0][1] - g_params)) > 1e-3 * np.max(np.abs(g_params))


def test_streamed_gradients_match_the_stored_ones(monkeypatch):
    X, y, sgpr, svgp = _pair()
    _arbitrary_q(svgp)
    stored = svgp.elbo_grads()
    monkeypatch.setattr(SVGP, "CHUNK", 25)          # 96 points: a ragged last chunk
    svgp.setup(X, y, store=False)
    streamed = svgp.elbo_grads()
    assert streamed[0] == pytest.approx(stored[0], rel=1e-12)
    assert np.allclose(streamed[1], stored[1], rtol=1e-11, atol=1e-11)
    assert np.allclose(streamed[2], stored[2], rtol=1e-11, atol=1e-11)


def test_the_jitter_is_differentiated():
    """At a loading large enough to see, dropping its theta-dependence shows."""
    X, y = _data()
    Z = np.linspace(-4, 4, 10).reshape(-1, 1)
    svgp = SVGP(RBF(s2=1.2, l=0.8), Z=Z, noise_var=0.04, jitter=1e-3).setup(X, y)
    _arbitrary_q(svgp)
    _, g_params, _ = svgp.elbo_grads(with_Z=False)
    fd_p = _fd_params(svgp)
    assert np.max(np.abs(g_params - fd_p)) < 1e-6 * np.max(np.abs(fd_p))


def test_without_z_no_input_derivative_is_needed():
    """Matern nu=0.5 has no dK_dX1; the hyperparameter block must still work."""
    X, y, sgpr, svgp = _pair(lambda: Matern(s2=0.9, l=1.1, nu=0.5))
    _arbitrary_q(svgp)
    _, g_params, g_Z = svgp.elbo_grads(with_Z=False)
    assert g_Z is None
    fd_p = _fd_params(svgp)
    assert np.max(np.abs(g_params - fd_p)) < 1e-6 * np.max(np.abs(fd_p))
    with pytest.raises(NotImplementedError):
        svgp.elbo_grads()


# -- the full loop: natural-gradient steps on q, Adam on the rest -------------------

def _ref_trajectory(X, y, steps, optimize_Z=True, lr=0.05):
    from gp.optimize import maximize_elbo
    traj = []
    model = SGPR(RBF(s2=1.2, l=0.8), Z=np.linspace(-4, 4, 10).reshape(-1, 1),
                 noise_var=0.04)
    maximize_elbo(model, X, y, optimize_Z=optimize_Z, lr=lr, steps=steps,
                  callback=lambda t, th, v: traj.append(th.copy()))
    return np.array(traj)


@pytest.mark.parametrize("optimize_Z", [True, False])
@pytest.mark.parametrize("store", [True, False])
def test_full_batch_unit_steps_retrace_maximize_elbo(optimize_Z, store):
    """q lands on its optimum each step, where the gradients are the collapsed
    bound's, so the stochastic loop must be the full-batch ascent step for step."""
    X, y = _data()
    ref = _ref_trajectory(X, y, 40, optimize_Z)
    traj = []
    svgp = SVGP(RBF(s2=1.2, l=0.8), Z=np.linspace(-4, 4, 10).reshape(-1, 1),
                noise_var=0.04)
    svgp.train(X, y, batch_size=len(y), steps=40, lr=0.05, rho=1.0,
               optimize_Z=optimize_Z, store=store,
               callback=lambda t, th, v: traj.append(th.copy()))
    assert np.max(np.abs(np.array(traj) - ref)) < 1e-9
    assert np.max(np.abs(ref[-1] - ref[0])) > 0.1          # it actually moved
    # and the model is left at the last iterate, refactored there
    assert np.allclose(svgp.kernel.theta, traj[-1][:2])
    assert svgp.noise_var == pytest.approx(np.exp(traj[-1][2]))
    if optimize_Z:
        assert np.allclose(svgp.Z.ravel(), traj[-1][3:])
    _, S = svgp.moments()
    assert np.all(np.linalg.eigvalsh(S) > 0)


def test_with_q_held_away_from_its_optimum_the_trajectory_differs():
    """Guards the test above: a q step short of the optimum changes the path."""
    X, y = _data()
    ref = _ref_trajectory(X, y, 40)
    traj = []
    svgp = SVGP(RBF(s2=1.2, l=0.8), Z=np.linspace(-4, 4, 10).reshape(-1, 1),
                noise_var=0.04)
    svgp.train(X, y, batch_size=len(y), steps=40, lr=0.05, rho=0.5, store=True,
               callback=lambda t, th, v: traj.append(th.copy()))
    assert np.max(np.abs(np.array(traj) - ref)) > 1e-3


def test_minibatch_training_climbs_the_collapsed_bound():
    """At b = 12 of 96 the loop is noisy, but where it ends must beat where it
    started on the quantity it is approximating."""
    X, y = _data()
    Z0 = np.linspace(-4, 4, 10).reshape(-1, 1)

    def F(theta, log_s2, Z):
        m = SGPR(RBF(), Z=Z, noise_var=1.0)
        m.params = np.concatenate([theta, [log_s2]])
        return m.fit(X, y).elbo()

    k0 = RBF(s2=0.3, l=3.0)
    start = F(k0.theta, np.log(0.5), Z0)
    svgp = SVGP(RBF(s2=0.3, l=3.0), Z=Z0, noise_var=0.5)
    hist = svgp.train(X, y, batch_size=12, steps=1500, lr=0.02,
                      rng=np.random.default_rng(0))
    end = F(svgp.kernel.theta, np.log(svgp.noise_var), svgp.Z)
    assert len(hist) == 1500
    assert end > start + 100
    # and q(u) tracked: the uncollapsed bound there is close to F, not at the prior
    assert svgp.elbo() > end - 0.05 * abs(end) and svgp.elbo() <= end + 1e-9


def test_the_loop_draws_full_batches_across_epochs():
    X, y = _data()
    seen = []
    svgp = SVGP(RBF(s2=1.2, l=0.8), Z=np.linspace(-4, 4, 10).reshape(-1, 1),
                noise_var=0.04)
    orig = svgp.natgrad_step

    def spy(idx, rho):
        seen.append(np.asarray(idx).copy())
        return orig(idx, rho)

    svgp.natgrad_step = spy                                   # type: ignore[method-assign]
    svgp.train(X, y, batch_size=40, steps=5, rng=np.random.default_rng(0))
    assert [len(s) for s in seen] == [40] * 5                 # 96 = 2*40 + 16 dropped
    assert len(np.unique(np.concatenate(seen[:2]))) == 80     # no repeats in an epoch


def test_train_takes_a_schedule_for_lr():
    """A constant schedule is the constant, and lr_t multiplies step t alone."""
    X, y = _data()
    Z0 = np.linspace(-4, 4, 8).reshape(-1, 1)

    def run(lr, steps=6):
        path = []
        svgp = SVGP(RBF(s2=0.8, l=1.2), Z=Z0, noise_var=0.1)
        svgp.train(X, y, batch_size=24, steps=steps, lr=lr,
                   rng=np.random.default_rng(3),
                   callback=lambda t, vec, value: path.append(vec))
        return np.array(path)

    const = run(0.02)
    np.testing.assert_array_equal(const, run(lambda t: 0.02))
    # Freeze from step 4: the first three iterates are the constant run's and
    # nothing but q(u) moves afterwards.
    frozen = run(lambda t: 0.02 if t <= 3 else 0.0)
    np.testing.assert_array_equal(frozen[:3], const[:3])
    np.testing.assert_array_equal(frozen[3:], np.repeat(const[2:3], 3, axis=0))
    assert np.max(np.abs(const[3:] - const[2])) > 1e-3


def test_train_bad_arguments_raise():
    X, y = _data()
    svgp = SVGP(RBF(), Z=np.linspace(-4, 4, 5).reshape(-1, 1))
    with pytest.raises(ValueError):
        svgp.train(X, y, batch_size=0, steps=10)
    with pytest.raises(ValueError):
        svgp.train(X, y, batch_size=10, steps=0)
    with pytest.raises(ValueError):
        svgp.train(X, y, batch_size=10, steps=5, rho=1.5)
