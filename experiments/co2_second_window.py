"""Experiment 2b: the CO2 hold-out, rolled back one window.

``co2.py`` scores every kernel on one hold-out (train before 2015.0, forecast
the 11.4 years after), and its two quadratic arms were added after the other
fits had been seen to run low on that same hold-out. The README says so, and
names a second hold-out window as untried. This is that window.

Same seven composites, same inits, same step counts, same centering rule and
the same hand-set reference, all imported from ``co2.py``. The only change is
the split: train before 2015.0 minus the first window's length, forecast from
there to 2015.0. So the horizon is the same 11.4 years, and no kernel, init or
step count was chosen with this window's held-out months in view.

Two things it is not. It is not independent of the first window: its training
record is a prefix of the first one's, and its held-out months are months the
first window trained on. And it is not a harder test: the forecast origin is
11 years earlier, so the training record is shorter and the rise it has to
extrapolate is slower.

Run:  python experiments/co2_second_window.py    (~5 min: seven ML-II fits on n~545)
"""

import numpy as np

from co2 import fit, load_co2, make_kernel
from common import save_results
from gp.gp import GPRegressor

ARMS = (
    ("base", None, False, False, "ML-II, base"),
    ("rq", "rq", False, False, "ML-II, + RationalQuad"),
    ("rbf", "rbf", False, False, "ML-II, + RBF (control)"),
    ("base_lin", None, True, False, "ML-II, + Linear"),
    ("rq_lin", "rq", True, False, "ML-II, + RQ + Linear"),
    ("base_quad", None, True, True, "ML-II, + Lin + Quad"),
    ("rq_quad", "rq", True, True, "ML-II, + RQ + Lin + Quad"),
)


def main(steps=800):
    t, y = load_co2()
    # The first window's length, read off the data the way co2.py does.
    first_end = 2015.0
    horizon = float(t.max() - first_end)
    start = first_end - horizon
    train = t < start
    test = (t >= start) & (t < first_end)
    Xtr, ytr = t[train][:, None], y[train]
    Xte, yte = t[test][:, None], y[test]
    if steps != 800:
        print(f"(--steps {steps}: the convergence check, not the shipped run)")

    def heldout(model, y_mean):
        mu, var = model.predict(Xte, include_noise=True)
        resid = yte - (mu + y_mean)
        return (float(np.sqrt(np.mean(resid**2))),
                float(np.mean(np.abs(resid) < 1.96 * np.sqrt(var))),
                float(np.mean(resid)), float(np.mean(np.sqrt(var))))

    y_mean = ytr.mean()
    ref = GPRegressor(make_kernel(), noise_var=0.05).fit(Xtr, ytr - y_mean)
    ref_rmse, ref_cover, ref_bias, ref_sd = heldout(ref, y_mean)

    print(f"held-out {start:.3f}-{first_end:.1f} ({horizon:.1f} yr), "
          f"n_train = {train.sum()}, n_test = {test.sum()}:")
    print(f"  {'model':<26} {'LML':>18}  {'RMSE':>8}  {'95% cov':>7}  {'trend l':>7}"
          f"  {'last 1/4':>9}  bias / sd")
    print(f"  {'hand-set init (no opt)':<26} {'--':>18}  {ref_rmse:8.2f}  "
          f"{ref_cover:7.2f}  {40:6.0f} yr  {'':>9}"
          f"  {ref_bias:+6.2f} / {ref_sd:.2f}")

    c = float(Xtr.mean())
    rows = {}
    for arm, medium, lin, quad, label in ARMS:
        arm_steps = steps * 5 // 2 if quad else steps
        model, ym, hist = fit(Xtr[:, 0], ytr, steps=arm_steps, medium=medium,
                              center=c if lin else None, quadratic=quad)
        lml0, lml_best = hist[0], max(hist)
        assert lml_best > lml0, f"{label}: ML-II must improve the marginal likelihood"
        rmse, cover, bias, sd = heldout(model, ym)
        trend_l = float(np.exp(model.kernel.theta[1]))
        tail = lml_best - max(hist[:-len(hist) // 4])
        rows[arm] = dict(lml0=lml0, lml=lml_best, rmse=rmse, cover=cover,
                         bias=bias, mean_sd=sd, trend_l=trend_l,
                         last_quarter=tail, steps=arm_steps,
                         theta=np.exp(model.kernel.theta),
                         noise_var=model.noise_var)
        print(f"  {label:<26} {lml0:7.1f} ->{lml_best:8.1f}  {rmse:8.2f}  "
              f"{cover:7.2f}  {trend_l:6.0f} yr  {tail:+9.2f}"
              f"  {bias:+6.2f} / {sd:.2f}")

    # --steps other than 800 is a check, not the shipped run.
    if steps == 800:
        save_results("co2_second_window", dict(
            start=float(start), end=first_end, horizon=horizon,
            n_train=int(train.sum()), n_test=int(test.sum()), center=c,
            handset=dict(rmse=ref_rmse, cover=ref_cover, bias=ref_bias,
                         mean_sd=ref_sd),
            arms=rows,
        ))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="CO2 GP, second hold-out window")
    ap.add_argument("--steps", type=int, default=800,
                    help="Adam steps per ML-II fit (800 ships, the quadratic "
                         "arms get 2.5x; 2000 is the convergence check)")
    main(**vars(ap.parse_args()))
