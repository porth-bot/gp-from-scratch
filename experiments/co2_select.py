"""Experiment 2d: choosing the CO2 kernel by predictive score, not evidence.

``co2_rolling.py`` scores five kernels (the hand-set one and four ML-II fits)
at seven forecast origins. Somebody standing at one of those origins has to pick
a kernel before seeing the held-out years. The evidence is one way. This tries
the usual alternative: score every kernel on forecasts that have already
resolved, and take the best.

The log evidence is itself a predictive score, the sum of one-month-ahead log
densities over the training record (at hyperparameters fitted to that record).
What a validation window changes is the horizon and that the fit has not seen
the window.

A forecast from an earlier origin counts as resolved once its scored window
ends at or before the current origin, so nothing here looks ahead:

* full horizon: the 11.4 years after an origin two steps back or more;
* half horizon: the first 5.7 years after an origin one step back or more.

Each is scored by log predictive density or by RMSE, on the latest resolved
window or on the mean over all of them. That is eight rules, all reported. The
picked kernel is the one refitted on everything before the current origin, so
its scores are the ones already in logs/co2_rolling.json.

The two earliest origins have no resolved full-horizon window, so the rules are
compared on the other five. The half-horizon rules can also choose at 1986.6,
where the evidence's pick does badly, so those are given on six as well.

Nothing is refitted. The half-horizon scores need predictions the rolling log
does not hold, so each fit is rebuilt from its logged hyperparameters, and the
rebuilt full-horizon scores have to match the logged ones.

Run:  python experiments/co2_select.py    (a few seconds; reads co2_rolling's log)
"""

import json
import os

import numpy as np

from co2 import load_co2, make_kernel
from co2_rolling import ARMS, FIRST, N_ORIGINS, score, windows
from common import LOGDIR, save_results
from gp.gp import GPRegressor

NAMES = ["handset", *ARMS]
# horizon: steps back to the latest origin whose window has closed
LAG = {"full": 2, "half": 1}
# metric: the sign that makes larger better
SIGN = {"lpd": 1.0, "rmse": -1.0}
COMMON = range(N_ORIGINS - LAG["full"])      # origins where every rule can choose
WITH_HALF = range(N_ORIGINS - LAG["half"])


def rebuild(arm, logged, t, y):
    """The fitted model at one origin, from its logged hyperparameters."""
    y_mean = y.mean()
    if arm == "handset":
        model = GPRegressor(make_kernel(), noise_var=0.05)
    else:
        medium, quad, _ = ARMS[arm]
        model = GPRegressor(make_kernel(medium, float(t[:, None].mean()) if quad else None,
                                        quad), noise_var=logged["noise_var"])
        model.kernel.theta = np.log(logged["theta"])
    model.fit(t[:, None], y - y_mean)
    return model, y_mean


def choose(table, k, horizon, metric, pool):
    """Kernel with the best past score at origin k. table[j][arm][metric]."""
    past = range(k + LAG[horizon], N_ORIGINS)
    past = past[:1] if pool == "latest" else past
    return max(NAMES, key=lambda a: SIGN[metric] * np.mean(
        [table[j][a][metric] for j in past]))


def outcome(picks, full):
    """Mean held-out scores of one pick per origin, starting at origin 0."""
    rows = [full[k][a] for k, a in enumerate(picks)]
    return {f"mean_{key}": float(np.mean([r[key] for r in rows]))
            for key in ("rmse", "lpd", "cover")}


def main():
    with open(os.path.join(LOGDIR, "co2_rolling.json")) as f:
        origins = json.load(f)["origins"]
    t, y = load_co2()
    half_len = float(t.max() - FIRST) / 2
    full, half, worst = [], [], 0.0
    for o, (start, _, train, test) in zip(origins, windows(t)):
        first_half = test & (t < start + half_len)
        full.append({"handset": o["handset"], **o["arms"]})
        half.append({})
        for a in NAMES:
            model, y_mean = rebuild(a, full[-1][a], t[train], y[train])
            again = score(model, y_mean, t[test][:, None], y[test])
            worst = max(worst, *(abs(again[m] - full[-1][a][m]) for m in ("rmse", "lpd")))
            half[-1][a] = score(model, y_mean, t[first_half][:, None], y[first_half])
        half[-1]["n"] = int(first_half.sum())
    assert worst < 1e-5, f"rebuilt fits do not match the rolling log ({worst:.1e})"
    print(f"rebuilt fits match the rolling log to {worst:.1e}\n")

    evidence = [max(ARMS, key=lambda a: full[k][a]["lml"]) for k in WITH_HALF]
    rules = {"evidence": evidence}
    for horizon, table in (("full", full), ("half", half)):
        for metric in SIGN:
            for pool in ("latest", "mean"):
                rules[f"{horizon}_{metric}_{pool}"] = [
                    choose(table, k, horizon, metric, pool)
                    for k in (COMMON if horizon == "full" else WITH_HALF)]
    # Not rules: the best pick with hindsight, and one kernel throughout.
    rules["hindsight_lpd"] = [max(NAMES, key=lambda a: full[k][a]["lpd"]) for k in WITH_HALF]
    rules["hindsight_rmse"] = [min(NAMES, key=lambda a: full[k][a]["rmse"]) for k in WITH_HALF]
    for a in NAMES:
        rules[f"always_{a}"] = [a] * len(WITH_HALF)

    out = {}
    print(f"{'':18}{'five origins':^22}{'six origins':^22}")
    print(f"{'rule':18}{'RMSE':>6}{'lpd':>8}{'cov':>6}  {'RMSE':>6}{'lpd':>8}{'cov':>6}   picks")
    for name, picks in rules.items():
        out[name] = dict(picks=picks, five=outcome(picks[:len(COMMON)], full))
        cols = [out[name]["five"]]
        if len(picks) == len(WITH_HALF):
            out[name]["six"] = outcome(picks, full)
            cols.append(out[name]["six"])
        text = "  ".join(f"{c['mean_rmse']:6.2f}{c['mean_lpd']:8.2f}{c['mean_cover']:6.2f}"
                         for c in cols)
        print(f"{name:18}{text:42}   {', '.join(picks)}")

    save_results("co2_select", dict(
        starts=[o["start"] for o in origins], half_horizon=half_len,
        half_scores=half, rules=out))


if __name__ == "__main__":
    main()
