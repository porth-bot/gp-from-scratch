"""Experiment 2e: averaging the CO2 kernels' forecasts instead of picking one.

``co2_rolling.py`` and ``co2_select.py`` both give every origin one kernel. The
rolling log shows the cost: the curvature composite has the lowest mean RMSE, but
it is the worst fit at the one origin where growth slowed, and the hand-set
kernel wins on mean log density. Picking by past score did no better. The
remaining option is to keep all five and average their forecasts.

At each origin the forecast becomes a mixture of the kernels' predictive
distributions, sum_i w_i N(mu_i, var_i), and the mixture is scored exactly:

* log predictive density of the mixture (not of its moments);
* RMSE of the mixture mean;
* coverage of the mixture's central 95% interval, taken from its CDF.

Three weightings, all fixed before any held-out year is looked at:

* ``equal``: 1/5 each over the hand-set kernel and the four ML-II arms;
* ``equal_mlii``: 1/4 each over the four ML-II arms only;
* ``evidence``: proportional to exp(log evidence) over the four ML-II arms, the
  Bayesian model average with the evidence as marginal likelihood. The hand-set
  kernel has no evidence in the log, so it is left out of this one.

Two baselines use the same code with one-hot weights: the hand-set kernel, and
the single kernel the evidence picks at each origin (the ``evidence`` rule of
``co2_select.py``). A one-component mixture is the Gaussian the rolling log
scored, so both baselines reproduce its numbers.

Nothing is refitted. ``co2_select.rebuild`` restores each fit from its logged
hyperparameters, and the rebuilt single-kernel scores are checked against the
rolling log before anything is averaged.

Run:  python experiments/co2_average.py    (a few seconds; reads co2_rolling's log)
"""

import json
import math
import os

import numpy as np

from co2 import load_co2
from co2_rolling import ARMS, score, windows
from co2_select import NAMES, rebuild
from common import LOGDIR, save_results

ML2 = list(ARMS)
N_BISECT = 100
_erf = np.vectorize(math.erf)


def norm_cdf(z):
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))


def mixture_cdf(x, mus, sds, w):
    """CDF of sum_i w_i N(mu_i, sd_i^2) at x, one x per column."""
    return np.sum(w[:, None] * norm_cdf((x[None, :] - mus) / sds), axis=0)


def mixture_quantile(q, mus, sds, w):
    """Quantile q of the mixture, by bisection on its CDF (vectorised over points)."""
    lo = np.min(mus - 10 * sds, axis=0)
    hi = np.max(mus + 10 * sds, axis=0)
    for _ in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        below = mixture_cdf(mid, mus, sds, w) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def mixture_scores(mus, variances, w, y):
    """RMSE of the mixture mean, coverage of its central 95% interval, mean log density.

    mus, variances: (K, n) predictive mean and variance per kernel. w: (K,) weights
    summing to one. y: (n,) held-out values.
    """
    mus, variances, w = np.asarray(mus, float), np.asarray(variances, float), np.asarray(w, float)
    sds = np.sqrt(variances)
    wc = w[:, None]
    mean = np.sum(wc * mus, axis=0)
    rmse = float(np.sqrt(np.mean((y - mean) ** 2)))
    lo = mixture_quantile(0.025, mus, sds, w)
    hi = mixture_quantile(0.975, mus, sds, w)
    cover = float(np.mean((y >= lo) & (y <= hi)))
    # log of each weighted component, then a stable log-sum-exp over components
    comp = (np.log(np.maximum(wc, 1e-300))
            - 0.5 * (np.log(2 * np.pi * variances) + (y - mus) ** 2 / variances))
    top = comp.max(axis=0)
    lpd = float(np.mean(top + np.log(np.sum(np.exp(comp - top), axis=0))))
    return dict(rmse=rmse, cover=cover, lpd=lpd)


def weights(rule, lml):
    """Weights over NAMES (handset first) for a rule; lml is {arm: log evidence}."""
    if rule == "equal":
        return np.full(len(NAMES), 1.0 / len(NAMES))
    if rule == "equal_mlii":
        return np.array([0.0] + [1.0 / len(ML2)] * len(ML2))
    if rule == "evidence":
        e = np.array([lml[a] for a in ML2])
        p = np.exp(e - e.max())
        return np.concatenate([[0.0], p / p.sum()])
    raise ValueError(rule)


def main():
    with open(os.path.join(LOGDIR, "co2_rolling.json")) as f:
        origins = json.load(f)["origins"]
    t, y = load_co2()
    rules = ["handset", "pick_evidence", "equal", "equal_mlii", "evidence"]
    rows, worst = [], 0.0
    for o, (_, _, train, test) in zip(origins, windows(t)):
        Xte, yte = t[test][:, None], y[test]
        mus, variances = {}, {}
        for a in NAMES:
            logged = o["handset"] if a == "handset" else o["arms"][a]
            model, y_mean = rebuild(a, logged, t[train], y[train])
            single = score(model, y_mean, Xte, yte)
            worst = max(worst, abs(single["rmse"] - logged["rmse"]),
                        abs(single["lpd"] - logged["lpd"]))
            mu, var = model.predict(Xte, include_noise=True)
            mus[a], variances[a] = mu + y_mean, var
        M = np.stack([mus[a] for a in NAMES])
        V = np.stack([variances[a] for a in NAMES])
        lml = {a: o["arms"][a]["lml"] for a in ML2}
        pick = max(ML2, key=lambda a: lml[a])
        onehot = {"handset": np.eye(len(NAMES))[0],
                  "pick_evidence": np.eye(len(NAMES))[NAMES.index(pick)]}
        row = dict(start=o["start"], pick=pick)
        for rule in rules:
            w = onehot[rule] if rule in onehot else weights(rule, lml)
            row[rule] = mixture_scores(M, V, w, yte)
        rows.append(row)
    assert worst < 1e-5, f"rebuilt fits do not match the rolling log ({worst:.1e})"
    print(f"rebuilt single-kernel scores match the rolling log to {worst:.1e}\n")

    summary = {}
    print(f"{'rule':14}{'all seven':^26}{'disjoint four':^26}")
    print(f"{'':14}{'RMSE':>7}{'cov':>7}{'lpd':>9}   {'RMSE':>7}{'cov':>7}{'lpd':>9}")
    for rule in rules:
        summary[rule] = {}
        for key, sub in (("all", rows), ("disjoint", rows[::2])):
            rs = [r[rule] for r in sub]
            summary[rule][key] = dict(
                mean_rmse=float(np.mean([r["rmse"] for r in rs])),
                mean_cover=float(np.mean([r["cover"] for r in rs])),
                mean_lpd=float(np.mean([r["lpd"] for r in rs])))
        s, d = summary[rule]["all"], summary[rule]["disjoint"]
        print(f"{rule:14}{s['mean_rmse']:7.2f}{s['mean_cover']:7.2f}{s['mean_lpd']:9.2f}   "
              f"{d['mean_rmse']:7.2f}{d['mean_cover']:7.2f}{d['mean_lpd']:9.2f}")
    print("\nper origin (RMSE, coverage, lpd):")
    for r in rows:
        cells = "  ".join(f"{rule} {r[rule]['rmse']:.2f}/{r[rule]['cover']:.2f}/{r[rule]['lpd']:.2f}"
                          for rule in rules)
        print(f"  {r['start']:.1f} (pick {r['pick']:<8}) {cells}")

    save_results("co2_average", dict(
        starts=[o["start"] for o in origins], rules=rules, origins=rows,
        summary=summary))


if __name__ == "__main__":
    main()
