"""Expectation propagation against the same oracle that judged Laplace.

Sec. 16 measured the Laplace approximation's error on a Bernoulli-logit GP and
had to end on a caveat: EP is the other standard approximation, usually the
more accurate one on this model, so those numbers were the cost of *Laplace*
and not of approximate inference. ``gp/ep.py`` implements EP, and this file
runs it through Sec. 16's two sweeps on the same data, kernels, oracle seeds
and sample counts, so every Laplace number here reproduces the one in
logs/laplace.json and the EP column sits beside it.

Four measurements.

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

Outputs: figures/ep.png and logs/ep.json.
"""

import argparse
import math

import numpy as np

from common import save_results, savefig
from gp.gp import GPRegressor
from gp.ep import EPGP
from gp.kernels import RBF
from gp.laplace import Bernoulli, GaussianLikelihood, LaplaceGP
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

    figure(amp, size)
    save_results("ep", {"control": control, "amplitude": amp, "size": size})
    return control, amp, size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(quick=args.quick)
