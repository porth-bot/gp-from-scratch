"""Experiment 2c: the CO2 hold-out as a rolling-origin evaluation.

``co2.py`` and ``co2_second_window.py`` score the kernels on one forecast
origin each, and they disagree: ML-II on the three-term kernel loses to the
hand-set kernel on the first and not on the second, and the quadratic fits
cover too little on the first and too much on the second. Two origins cannot
say which is typical. This runs seven.

Origins step back from 2015.0 by half the first window's length (5.7 yr), each
trained on everything before it and scored on the same 11.4-year horizon. Every
second origin gives held-out windows that do not overlap: four of them, which
is the number to keep in mind when reading an average over the seven. The
earliest origin still has 22 years of record; the next step back would have 17.

Origins 0 and 2 are the two splits already in the README, refitted here rather
than copied, so their numbers have to match logs/co2.json and
logs/co2_second_window.json (tests/test_readme_numbers.py checks that).

Kernels, inits and centering are imported from ``co2.py`` unchanged. Four of
its seven arms are run: the RBF control and the two linear arms answered
questions about mechanism, not about which forecast to trust.

One step count differs. The RationalQuadratic arm gets 2000 steps here, like
the quadratic ones, not co2.py's 800. At the two splits already in the README
that moves its RMSE by 0.05 ppm or less. On the shorter records 800 steps is
too few, and stopping there flatters the arm: at the 1992 origin the last 0.46
nats take its held-out RMSE from 1.33 to 2.50 ppm. Run to 8000 steps at the
three earliest origins, its RMSE is within 0.005 ppm of step 2000.

Each fit also gets the mean log predictive density of its held-out months, the
score that charges for a band too narrow and for one too wide. RMSE ignores the
band and coverage ignores the error.

What it is not: the training records are nested, and the inits (the hand-set
kernel, and the curvature term's prior sd of 0.02 ppm/yr^2) were chosen knowing
years that the early origins hold out.

Run:  python experiments/co2_rolling.py    (28 ML-II fits in a process pool, ~8 min)
"""

import os
from multiprocessing import Pool

import numpy as np

from co2 import fit, load_co2, make_kernel
from common import save_results
from gp.gp import GPRegressor

FIRST = 2015.0
N_ORIGINS = 7

# arm: (medium-term term, line + parabola, Adam steps)
ARMS = {
    "base": (None, False, 800),
    "rq": ("rq", False, 2000),
    "base_quad": (None, True, 2000),
    "rq_quad": ("rq", True, 2000),
}


def windows(t):
    """(origin, end, train mask, test mask) per origin, latest first."""
    horizon = float(t.max() - FIRST)
    out = []
    for k in range(N_ORIGINS):
        start = FIRST - k * horizon / 2
        # Written this way so origin 2 ends at exactly 2015.0, as the second
        # window does. Origin 0 keeps the last month, as co2.py does.
        end = FIRST - (k - 2) * horizon / 2
        train = t < start
        out.append((start, end, train, ~train & ((t < end) | (k == 0))))
    return out


def growth(t, y):
    """Least-squares slope (ppm/yr) with two annual harmonics fitted beside it."""
    cols = [np.ones(t.size), t - t.mean()]
    cols += [f(2 * np.pi * h * t) for h in (1, 2) for f in (np.sin, np.cos)]
    return float(np.linalg.lstsq(np.stack(cols, axis=1), y, rcond=None)[0][1])


def score(model, y_mean, X, y):
    mu, var = model.predict(X, include_noise=True)
    resid = y - (mu + y_mean)
    return dict(
        rmse=float(np.sqrt(np.mean(resid**2))),
        cover=float(np.mean(np.abs(resid) < 1.96 * np.sqrt(var))),
        bias=float(np.mean(resid)),
        mean_sd=float(np.mean(np.sqrt(var))),
        lpd=float(np.mean(-0.5 * (np.log(2 * np.pi * var) + resid**2 / var))),
    )


def run(job):
    k, arm, scale = job
    t, y = load_co2()
    _, _, train, test = windows(t)[k]
    Xte, yte = t[test][:, None], y[test]
    if arm == "handset":
        y_mean = y[train].mean()
        ref = GPRegressor(make_kernel(), noise_var=0.05)
        ref.fit(t[train][:, None], y[train] - y_mean)
        return job, score(ref, y_mean, Xte, yte)
    medium, quad, steps = ARMS[arm]
    steps = int(steps * scale)
    center = float(t[train][:, None].mean()) if quad else None
    model, y_mean, hist = fit(t[train], y[train], steps=steps, medium=medium,
                              center=center, quadratic=quad)
    assert max(hist) > hist[0], f"{arm}: ML-II must improve the evidence"
    return job, dict(
        score(model, y_mean, Xte, yte), lml0=hist[0], lml=max(hist),
        trend_l=float(np.exp(model.kernel.theta[1])), steps=steps,
        last_quarter=max(hist) - max(hist[:-len(hist) // 4]),
        theta=np.exp(model.kernel.theta), noise_var=model.noise_var)


def main(scale=1.0, workers=None):
    t, y = load_co2()
    wins = windows(t)
    horizon = t.max() - FIRST
    # Longest first, so the pool does not end waiting on one big fit.
    jobs = [(k, arm, scale) for arm in ("rq_quad", "base_quad", "rq", "base", "handset")
            for k in range(N_ORIGINS)]
    with Pool(workers or min(8, os.cpu_count() or 1)) as pool:
        done = {(k, arm): r for (k, arm, _), r in
                pool.imap_unordered(run, jobs, chunksize=1)}

    names = ["handset", *ARMS]
    origins = []
    for k, (start, end, train, test) in enumerate(wins):
        rows = {a: done[k, a] for a in names}
        # Did the rise speed up or slow down across this origin?
        before = train & (t >= start - horizon)
        rate = (growth(t[before], y[before]), growth(t[test], y[test]))
        origins.append(dict(start=float(start), end=float(end),
                            n_train=int(train.sum()), n_test=int(test.sum()),
                            growth_before=rate[0], growth_heldout=rate[1],
                            handset=rows["handset"],
                            arms={a: rows[a] for a in ARMS}))
        print(f"\norigin {start:.1f} -> {end:.1f}, "
              f"n_train = {train.sum()}, n_test = {test.sum()}, "
              f"growth {rate[0]:.2f} -> {rate[1]:.2f} ppm/yr")
        for a in names:
            r = rows[a]
            fitted = ("" if a == "handset" else
                      f"  LML {r['lml']:8.1f} (last 1/4 {r['last_quarter']:+.3f})"
                      f"  trend l {r['trend_l']:5.1f}")
            print(f"  {a:<10} RMSE {r['rmse']:6.2f}  cov {r['cover']:4.2f}  "
                  f"bias {r['bias']:+6.2f}  sd {r['mean_sd']:5.2f}  "
                  f"lpd {r['lpd']:8.2f}{fitted}")

    print("\nover the origins (all seven | the four with disjoint hold-outs):")
    summary = {}
    for a in names:
        rs = [done[k, a] for k in range(N_ORIGINS)]
        summary[a] = {}
        for key, sub in (("all", rs), ("disjoint", rs[::2])):
            summary[a][key] = dict(
                mean_rmse=float(np.mean([r["rmse"] for r in sub])),
                worst_rmse=max(r["rmse"] for r in sub),
                mean_cover=float(np.mean([r["cover"] for r in sub])),
                mean_lpd=float(np.mean([r["lpd"] for r in sub])))
        s, d = summary[a]["all"], summary[a]["disjoint"]
        print(f"  {a:<10} mean RMSE {s['mean_rmse']:5.2f} | {d['mean_rmse']:5.2f}"
              f"   worst {s['worst_rmse']:5.2f}"
              f"   coverage {s['mean_cover']:4.2f} | {d['mean_cover']:4.2f}"
              f"   lpd {s['mean_lpd']:7.2f} | {d['mean_lpd']:7.2f}")

    if scale == 1.0:
        save_results("co2_rolling", dict(origins=origins, summary=summary))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="CO2 GP, rolling-origin evaluation")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply every arm's Adam steps (1 ships; other "
                         "values are convergence checks and write no log)")
    ap.add_argument("--workers", type=int, default=None)
    main(**vars(ap.parse_args()))
