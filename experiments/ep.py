"""Expectation propagation against the same oracle that judged Laplace.

Sec. 16 measured the Laplace approximation's error on a Bernoulli-logit GP and
had to end on a caveat: EP is the other standard approximation, usually the
more accurate one on this model, so those numbers were the cost of *Laplace*
and not of approximate inference. ``gp/ep.py`` implements EP, and this file
runs it through Sec. 16's two sweeps on the same data, kernels, oracle seeds
and sample counts, so every Laplace number here reproduces the one in
logs/laplace.json and the EP column sits beside it.

Five measurements.

**1. The Gaussian control.** With a Gaussian likelihood EP is exact, so
``EPGP`` must reproduce ``GPRegressor``. ``gp/ep.py`` has no special case for
that likelihood, so this also checks the tilted-moment quadrature.

**2. The amplitude sweep** (n = 12, s2 from 0.25 to 64) and **3. the size
sweep** (s2 = 4, n from 4 to 32), each cell scored against Sec. 16's
prior-importance oracle.

**4. A second oracle.** At s2 = 64 EP's evidence error turned out larger than
expected from its probabilities, so the evidence is estimated a second way
that shares nothing with the first: importance sampling from a multivariate
t (4 degrees of freedom) centred on EP's own posterior, with its covariance
inflated 1.2x. Prior sampling and posterior-shaped sampling fail in different
ways, so where they agree the number is not an artefact of either. Prior
sampling's effective sample size falls to a few percent in these sweeps; this
one stays at tens of percent.

**5. ML-II through each approximation.** With 15% of the labels flipped each
method climbs its own evidence and the t oracle scores both landing points.
With separable labels Sec. 16 found an interior optimum of Laplace's evidence
near s2 = 245; here the evidence is traced against amplitude for Laplace, EP
and the t oracle, with the s2 -> infinity limit (the prior mass of the sign
pattern) counted directly as a check on the oracle. The true evidence and EP's
rise all the way to s2 = 4096; only Laplace's turns over.

Outputs: figures/ep.png, figures/ep_ml2.png and logs/ep.json.
"""

import argparse
import math

import numpy as np

from common import save_results, savefig
from gp.gp import GPRegressor
from gp.ep import EPGP, tilted_moments
from gp.ep import maximize_evidence as ep_maximize
from gp.kernels import RBF
from gp.laplace import Bernoulli, GaussianLikelihood, LaplaceGP
from gp.laplace import maximize_evidence as laplace_maximize
from laplace import make_data, oracle_reliability


# ---------------------------------------------------------------------------
# 1. The Gaussian control
# ---------------------------------------------------------------------------
def gaussian_control(n=40, s2=1.3, l=0.8, noise=0.09, seed=0, verbose=True):
    """Sec. 16's control data, through EP instead of Newton."""
    rng = np.random.default_rng(seed)
    X = np.linspace(-3, 3, n).reshape(-1, 1)
    y = rng.normal(np.sin(X).ravel(), np.sqrt(noise))
    Xs = np.linspace(-4, 4, 61).reshape(-1, 1)
    exact = GPRegressor(RBF(s2=s2, l=l), noise_var=noise).fit(X, y)
    ep = EPGP(RBF(s2=s2, l=l), GaussianLikelihood(noise)).fit(X, y)
    em, ev = exact.predict(Xs)
    m, v = ep.predict(Xs)
    out = {
        "mean": float(np.max(np.abs(em - m))),
        "var": float(np.max(np.abs(ev - v))),
        "log_ml": float(abs(exact.log_marginal_likelihood()
                            - ep.log_marginal_likelihood())),
        "n_sweeps": ep.fit_.n_sweeps,
    }
    if verbose:
        print("1. Gaussian likelihood: EP must BE the exact GP")
        print(f"   predictive mean max |diff| {out['mean']:.3e}, var {out['var']:.3e}, "
              f"log ML {out['log_ml']:.3e}  ({out['n_sweeps']} sweeps)")
    return out


# ---------------------------------------------------------------------------
# 4. The second oracle
# ---------------------------------------------------------------------------
def posterior_t_oracle(model, seeds=(0, 1, 2, 3), n_samples=400_000, dof=4.0,
                       inflate=1.2):
    """``log p(y)`` by importance sampling from a t centred on EP's posterior.

    Proposal: multivariate t with ``dof`` degrees of freedom, location EP's
    ``mu``, scale ``inflate * Sigma``. Heavier tails than the target in every
    direction, so the weights have finite variance. Returns the mean log
    evidence over seeds, its spread, and the mean ESS fraction.
    """
    lik = model.likelihood
    y, K = model.y, model.K
    n = len(y)
    mu = model.fit_.mu
    Lq = np.linalg.cholesky(inflate * model.fit_.Sigma)
    Lk = np.linalg.cholesky(K)
    logdet_q = float(np.sum(np.log(np.diag(Lq))))
    logdet_k = float(np.sum(np.log(np.diag(Lk))))
    c_t = (math.lgamma((dof + n) / 2) - math.lgamma(dof / 2)
           - 0.5 * n * math.log(dof * math.pi) - logdet_q)
    c_k = -logdet_k - 0.5 * n * math.log(2 * math.pi)
    logs, fracs = [], []
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        z = rng.standard_normal((n, n_samples))
        g = rng.chisquare(dof, n_samples) / dof
        F = mu[:, None] + (Lq @ z) / np.sqrt(g)
        maha = np.sum(np.linalg.solve(Lq, F - mu[:, None]) ** 2, axis=0)
        log_q = c_t - 0.5 * (dof + n) * np.log1p(maha / dof)
        log_prior = c_k - 0.5 * np.sum(np.linalg.solve(Lk, F) ** 2, axis=0)
        lw = lik.log_pdf(y[:, None], F).sum(axis=0) + log_prior - log_q
        top = float(lw.max())
        w = np.exp(lw - top)
        logs.append(top + math.log(float(w.mean())))
        fracs.append(float(w.sum() ** 2 / (w ** 2).sum()) / n_samples)
    return {"log_Z": float(np.mean(logs)), "log_Z_sd": float(np.std(logs, ddof=1)),
            "ess_frac": float(np.mean(fracs))}


# ---------------------------------------------------------------------------
# 2 and 3. The sweeps
# ---------------------------------------------------------------------------
def _cell(kernel_factory, X, y, Xs, seeds, n_samples, t_samples):
    lik = Bernoulli()
    lap = LaplaceGP(kernel_factory(), lik).fit(X, y)
    ep = EPGP(kernel_factory(), lik).fit(X, y)
    ref = oracle_reliability(kernel_factory(), lik, X, y, Xs, seeds=seeds,
                             n_samples=n_samples)
    osd = float(np.mean(np.array([r["sd"] for r in ref["runs"]]).mean(axis=0)))
    t_ref = posterior_t_oracle(ep, n_samples=t_samples)
    row = {"log_Z": ref["log_Z"], "log_Z_sd": ref["log_Z_sd"],
           "prob_sd": ref["prob_sd"], "ess_frac": ref["ess_frac"],
           "t_log_Z": t_ref["log_Z"], "t_log_Z_sd": t_ref["log_Z_sd"],
           "t_ess_frac": t_ref["ess_frac"], "ep_sweeps": ep.fit_.n_sweeps,
           "ep_site_residual": ep.site_residual()}
    for name, model in (("laplace", lap), ("ep", ep)):
        p, var = model.predict_prob(Xs)
        row[f"{name}_log_ml"] = model.log_marginal_likelihood()
        row[f"{name}_log_Z_err"] = model.log_marginal_likelihood() - ref["log_Z"]
        row[f"{name}_prob_err"] = float(np.max(np.abs(p - ref["prob"])))
        row[f"{name}_sd_ratio"] = float(np.mean(np.sqrt(var))) / osd
    return row


def _show(label, r):
    print(f"   {label}  log Z err: Laplace {r['laplace_log_Z_err']:+.4f}  "
          f"EP {r['ep_log_Z_err']:+.4f}  (oracle +-{r['log_Z_sd']:.4f}; "
          f"t-oracle {r['t_log_Z'] - r['log_Z']:+.4f})   max|dp|: "
          f"{r['laplace_prob_err']:.4f} vs {r['ep_prob_err']:.4f} "
          f"(+-{r['prob_sd']:.4f})   sd ratio {r['laplace_sd_ratio']:.3f} vs "
          f"{r['ep_sd_ratio']:.3f}   sweeps {r['ep_sweeps']}")


def amplitude_sweep(amplitudes=(0.25, 1.0, 4.0, 16.0, 64.0), n=12, l=1.0,
                    seeds=(0, 1, 2, 3, 4), n_samples=1_000_000, t_samples=400_000):
    X, y = make_data(n, seed=3)
    Xs = np.linspace(-3, 3, 13).reshape(-1, 1)
    rows = []
    for s2 in amplitudes:
        row = _cell(lambda s2=s2: RBF(s2=s2, l=l), X, y, Xs, seeds, n_samples,
                    t_samples)
        row["s2"] = s2
        rows.append(row)
        _show(f"s2={s2:6.2f}", row)
    return rows


def size_sweep(sizes=(4, 8, 16, 24, 32), s2=4.0, l=1.0, seeds=(0, 1, 2, 3, 4),
               n_samples=1_000_000, t_samples=400_000):
    Xs = np.linspace(-3, 3, 13).reshape(-1, 1)
    rows = []
    for n in sizes:
        X, y = make_data(n, seed=3)
        row = _cell(lambda: RBF(s2=s2, l=l), X, y, Xs, seeds, n_samples, t_samples)
        row["n"] = n
        rows.append(row)
        _show(f"n={n:3d}", row)
    return rows


# ---------------------------------------------------------------------------
# 5. ML-II through each approximation
# ---------------------------------------------------------------------------
def relative_site_residual(model):
    """``EPGP.site_residual`` in units of each marginal's own sd and variance.

    The method reports an absolute mismatch, which reads as large once the
    latent's variance is in the thousands. This is the same check, scale-free.
    """
    fit = model.fit_
    d = np.diag(fit.Sigma)
    tau_c = 1.0 / d - fit.tau
    var_c = 1.0 / tau_c
    mu_c = (fit.mu / d - fit.nu) * var_c
    worst = 0.0
    for i in range(len(model.y)):
        _, m, v = tilted_moments(model.likelihood, model.y[i], mu_c[i], var_c[i])
        worst = max(worst, abs(m - fit.mu[i]) / math.sqrt(d[i]), abs(v - d[i]) / d[i])
    return worst


def sign_pattern_limit(X, y, l, seeds=(0, 1, 2), n_samples=4_000_000,
                       chunk=500_000):
    """``log P(sign f(X) = y)`` under the prior: the evidence as ``s2 -> inf``.

    With ``f = s g`` the logistic likelihood tends to the indicator that every
    ``g_i`` has the sign of ``y_i``, so the evidence tends to the prior mass of
    that sign pattern, which does not depend on the amplitude. Estimated by
    counting prior draws, which shares nothing with either approximation or
    with the t oracle. Returns the mean over seeds and the spread.
    """
    K = RBF(s2=1.0, l=l)(X, X)
    L = np.linalg.cholesky(K + np.eye(len(y)) * EPGP.JITTER)
    logs, hits_all = [], []
    for seed in seeds:
        rng = np.random.default_rng(2000 + seed)
        hits = 0
        for _ in range(n_samples // chunk):
            F = L @ rng.standard_normal((len(y), chunk))
            hits += int(np.all(F * y[:, None] > 0, axis=0).sum())
        logs.append(math.log(hits / n_samples))
        hits_all.append(hits)
    return {"log_p": float(np.mean(logs)), "log_p_sd": float(np.std(logs, ddof=1)),
            "hits": hits_all, "l": l}


def ml2_flipped(n=24, flip=0.15, steps=250, lr=0.08, start=(1.0, 1.0),
                t_samples=400_000, verbose=True):
    """One ascent on each approximate evidence, scored by the t oracle.

    Sec. 16's flipped-label data, where the evidence has an interior optimum.
    Each method climbs its own evidence from the same start; at each landing
    point the t oracle estimates the true evidence, so the two optima are
    compared on the quantity both were standing in for. ``theta_2x`` is the
    landing point of a run twice as long, which is the convergence check.
    """
    X, y = make_data(n, seed=3, flip=flip)
    Xs = np.linspace(-3, 3, 61).reshape(-1, 1)
    lik = Bernoulli()
    out = {"n": n, "flip": flip, "steps": steps, "lr": lr, "start": list(start)}
    probs = {}
    for name, ascend, cls in (("laplace", laplace_maximize, LaplaceGP),
                              ("ep", ep_maximize, EPGP)):
        kernel = RBF(s2=start[0], l=start[1])
        model, _ = ascend(kernel, lik, X, y, lr=lr, steps=steps)
        theta = np.exp(kernel._theta).copy()
        _, grad = model.log_evidence_grad()
        k2 = RBF(s2=start[0], l=start[1])
        ascend(k2, lik, X, y, lr=lr, steps=2 * steps)
        ep_here = EPGP(RBF(s2=theta[0], l=theta[1]), lik).fit(X, y)
        lap_here = LaplaceGP(RBF(s2=theta[0], l=theta[1]), lik).fit(X, y)
        ref = posterior_t_oracle(ep_here, n_samples=t_samples)
        probs[name] = model.predict_prob(Xs)[0]
        out[name] = {
            "s2": theta[0], "l": theta[1],
            "theta_2x": np.exp(k2._theta).copy(),
            "grad_norm": float(np.linalg.norm(grad)),
            "laplace_log_ml": lap_here.log_marginal_likelihood(),
            "ep_log_ml": ep_here.log_marginal_likelihood(),
            "t_log_Z": ref["log_Z"], "t_log_Z_sd": ref["log_Z_sd"],
            "t_ess_frac": ref["ess_frac"],
        }
        if verbose:
            r = out[name]
            print(f"   {name:7s} lands at s2={r['s2']:.4f} l={r['l']:.4f} "
                  f"(|grad| {r['grad_norm']:.1e}; 2x steps: "
                  f"{r['theta_2x'][0]:.4f}, {r['theta_2x'][1]:.4f})   there: "
                  f"Laplace {r['laplace_log_ml']:.4f}  EP {r['ep_log_ml']:.4f}  "
                  f"oracle {r['t_log_Z']:.4f} +-{r['t_log_Z_sd']:.4f}")
    out["oracle_gain_ep_over_laplace"] = out["ep"]["t_log_Z"] - out["laplace"]["t_log_Z"]
    out["max_prob_diff"] = float(np.max(np.abs(probs["ep"] - probs["laplace"])))
    if verbose:
        print(f"   true evidence at EP's optimum minus at Laplace's: "
              f"{out['oracle_gain_ep_over_laplace']:+.4f} nats; the two fitted "
              f"models' probabilities differ by at most {out['max_prob_diff']:.4f}")
    return out


def ml2_separable(n=24, s2_grid=None, l_grid=None, l0=0.8, t_samples=400_000,
                  limit_samples=4_000_000, verbose=True):
    """The evidence against amplitude on separable labels, three ways.

    Sec. 16 found an interior optimum of Laplace's evidence near s2 = 245 on
    this data. This asks whether the evidence has one. Along the slice
    ``l = l0`` it records Laplace's evidence, EP's, and the t oracle's estimate
    of the true one, and the last point of the curve is checked against the
    ``s2 -> inf`` limit (:func:`sign_pattern_limit`). The two approximations
    are also profiled over ``l`` at each amplitude, so the slice is not doing
    the work.

    The grid stops at 4096 on purpose: beyond it some EP fits need thousands
    of sweeps, and a curve with unconverged points on it would not be EP's.
    """
    s2_grid = np.geomspace(1.0, 4096.0, 13) if s2_grid is None else s2_grid
    l_grid = np.geomspace(0.4, 2.0, 33) if l_grid is None else l_grid
    X, y = make_data(n, seed=3)
    lik = Bernoulli()
    rows = []
    for s2 in s2_grid:
        lap_l = [LaplaceGP(RBF(s2=s2, l=l), lik).fit(X, y).log_marginal_likelihood()
                 for l in l_grid]
        ep_fits = [EPGP(RBF(s2=s2, l=l), lik).fit(X, y) for l in l_grid]
        ep_l = [m.log_marginal_likelihood() for m in ep_fits]
        ep0 = EPGP(RBF(s2=s2, l=l0), lik).fit(X, y)
        ref = posterior_t_oracle(ep0, n_samples=t_samples)
        row = {
            "s2": s2,
            "laplace": LaplaceGP(RBF(s2=s2, l=l0), lik).fit(X, y).log_marginal_likelihood(),
            "ep": ep0.log_marginal_likelihood(),
            "t_log_Z": ref["log_Z"], "t_log_Z_sd": ref["log_Z_sd"],
            "t_ess_frac": ref["ess_frac"],
            "ep_sweeps": ep0.fit_.n_sweeps,
            "ep_rel_residual": relative_site_residual(ep0),
            "laplace_profile": float(np.max(lap_l)),
            "laplace_profile_l": float(l_grid[int(np.argmax(lap_l))]),
            "ep_profile": float(np.max(ep_l)),
            "ep_profile_l": float(l_grid[int(np.argmax(ep_l))]),
            "ep_profile_max_sweeps": max(m.fit_.n_sweeps for m in ep_fits),
        }
        rows.append(row)
        if verbose:
            print(f"   s2={s2:7.1f}  l={l0}: Laplace {row['laplace']:.4f}  EP "
                  f"{row['ep']:.4f}  oracle {row['t_log_Z']:.4f} "
                  f"+-{row['t_log_Z_sd']:.4f} (ESS {row['t_ess_frac']:.3f}, "
                  f"sweeps {row['ep_sweeps']}, residual {row['ep_rel_residual']:.1e})"
                  f"   over l: Laplace {row['laplace_profile']:.4f} at "
                  f"{row['laplace_profile_l']:.3f}, EP {row['ep_profile']:.4f} at "
                  f"{row['ep_profile_l']:.3f} (max sweeps "
                  f"{row['ep_profile_max_sweeps']})")
    limit = sign_pattern_limit(X, y, l0, n_samples=limit_samples)
    if verbose:
        print(f"   s2 -> inf at l={l0}: log P(sign pattern) = {limit['log_p']:.4f} "
              f"+-{limit['log_p_sd']:.4f}")
    return {"n": n, "l0": l0, "l_grid": [float(l_grid[0]), float(l_grid[-1]),
                                         len(l_grid)],
            "rows": rows, "limit": limit}


def figure_ml2(sep, name="ep_ml2.png"):
    import matplotlib.pyplot as plt

    rows = sep["rows"]
    s2 = [r["s2"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))

    ax = axes[0]
    ax.plot(s2, [r["laplace"] for r in rows], "o-", color="C0", label="Laplace")
    ax.plot(s2, [r["ep"] for r in rows], "s-", color="C1", label="EP")
    ax.plot(s2, [r["t_log_Z"] for r in rows], "^-", color="0.2",
            label="oracle (true evidence)")
    ax.axhline(sep["limit"]["log_p"], color="C3", ls="--", lw=1,
               label=r"$s^2 \to \infty$ limit")
    ax.set_xscale("log")
    ax.set_ylim(-9.0, -7.0)
    ax.set_xlabel("prior amplitude $s^2$")
    ax.set_ylabel("log evidence (nats)")
    ax.set_title(rf"(a) separable labels, $\ell = {sep['l0']}$", loc="left")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    ax.plot(s2, [r["t_log_Z"] - r["laplace"] for r in rows], "o-", color="C0",
            label="Laplace")
    ax.plot(s2, [r["t_log_Z"] - r["ep"] for r in rows], "s-", color="C1", label="EP")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("prior amplitude $s^2$")
    ax.set_ylabel("nats below the oracle")
    ax.set_title("(b) what each approximation is missing", loc="left")
    ax.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    savefig(fig, name)


def figure(amp, size, name="ep.png"):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))
    s2 = [r["s2"] for r in amp]
    ns = [r["n"] for r in size]

    ax = axes[0]
    ax.plot(s2, np.abs([r["laplace_log_Z_err"] for r in amp]), "o-", color="C0",
            label="Laplace")
    ax.plot(s2, np.abs([r["ep_log_Z_err"] for r in amp]), "s-", color="C1",
            label="EP")
    ax.fill_between(s2, 1e-5, [r["log_Z_sd"] for r in amp], color="C3", alpha=0.25,
                    lw=0, label="oracle's own sd")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("prior amplitude $s^2$")
    ax.set_ylabel(r"$|\log \hat Z - \log Z|$ (nats)")
    ax.set_title("(a) evidence error, $n=12$", loc="left")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    ax.plot(s2, [r["laplace_prob_err"] for r in amp], "o-", color="C0",
            label="Laplace")
    ax.plot(s2, [r["ep_prob_err"] for r in amp], "s-", color="C1", label="EP")
    ax.fill_between(s2, 1e-5, [r["prob_sd"] for r in amp], color="C3", alpha=0.25,
                    lw=0, label="oracle's own sd")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("prior amplitude $s^2$")
    ax.set_ylabel(r"$\max |\Delta p|$")
    ax.set_title("(b) predictive probability error", loc="left")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[2]
    # scored against the second oracle, as in the README's size table: the
    # prior sampler's own sd reaches 0.027 nats by n = 32
    ax.plot(ns, np.abs([r["laplace_log_ml"] - r["t_log_Z"] for r in size]), "o-",
            color="C0", label="Laplace")
    ax.plot(ns, np.abs([r["ep_log_ml"] - r["t_log_Z"] for r in size]), "s-",
            color="C1", label="EP")
    ax.plot(ns, [r["t_log_Z_sd"] for r in size], "--", color="C3",
            label="second oracle's sd")
    ax.plot(ns, [r["log_Z_sd"] for r in size], ":", color="0.4",
            label="prior oracle's sd")
    ax.set_yscale("log")
    ax.set_xlabel("$n$")
    ax.set_ylabel("nats")
    ax.set_title("(c) evidence error against $n$, $s^2=4$", loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.88))

    fig.tight_layout()
    savefig(fig, name)


def main(quick=False):
    n_samples = 100_000 if quick else 1_000_000
    seeds = (0, 1) if quick else (0, 1, 2, 3, 4)
    t_samples = 50_000 if quick else 400_000

    control = gaussian_control()
    print("\n2. Bernoulli logit, Laplace and EP vs the oracle; amplitude sweep (n=12)")
    amp = amplitude_sweep(seeds=seeds, n_samples=n_samples, t_samples=t_samples)
    print("\n3. size sweep (s2=4)")
    size = size_sweep(seeds=seeds, n_samples=n_samples, t_samples=t_samples)

    print("\n5. ML-II through each approximation; 15% of labels flipped (n=24)")
    flipped = ml2_flipped(steps=40 if quick else 250, t_samples=t_samples)
    print("\n   separable labels: the evidence against amplitude")
    sep = ml2_separable(
        s2_grid=np.geomspace(1.0, 4096.0, 4) if quick else None,
        l_grid=np.geomspace(0.4, 2.0, 5) if quick else None,
        t_samples=t_samples, limit_samples=500_000 if quick else 4_000_000)

    figure(amp, size)
    figure_ml2(sep)
    save_results("ep", {"control": control, "amplitude": amp, "size": size,
                        "ml2": {"flipped": flipped, "separable": sep}})
    return control, amp, size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(quick=args.quick)
