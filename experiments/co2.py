"""Experiment 2: Mauna Loa CO2 -- structured kernels on real data.

The classic GP demonstration (Rasmussen & Williams 2006, Sec. 5.4.3): monthly
CO2 concentrations are a smooth rising trend + an annual cycle whose shape
drifts slowly + short-term weather noise. Kernels compose by addition
(independent additive processes), so the model is read off the physics:

    k = RBF_trend + Periodic * RBF_decay + RQ_medium + Matern32_short  (+ noise)

The Periodic * RBF product is the key move: exactly-periodic correlation
modulated by a long-lengthscale RBF, i.e. "seasonal, but this year's cycle
resembles next year's more than one 30 years out".

The seasonal PERIOD is frozen at exactly 1.0 year (``fixed=["p"]``). It is
known from the physics, and freezing it is also a numerical necessity: near a
phase mismatch the periodic log-period gradient is enormous (order 1e3 at this
init), which destabilizes Adam and made an earlier free-period run diverge and
fall back to its initialization. With the period pinned, the remaining
hyperparameters optimize smoothly at lr=0.01 over 800 steps.

Honest evaluation FIRST: fit on data up to 2015.0 only, forecast the held-out
2015-2026 months (true out-of-sample -- the model never sees them), report
RMSE and 95% coverage. Then refit on everything for the 2040 extrapolation
figure.

That evaluation produced the repo's sharpest negative result -- ML-II raises
the in-sample evidence and forecasts WORSE than the unoptimized hand-set
kernel -- with a diagnosis attached: the evidence buys in-sample wiggle by
SHORTENING the trend lengthscale, and an RBF trend mean-reverts beyond its
lengthscale, so it undershoots an 11-year continued rise. R&W's own CO2 kernel
carries a fourth, medium-term term that this one lacked, which is what would
let the trend stay long. So the diagnosis is testable, and five composites are
fitted here rather than one. (The negative result is this split's:
``co2_second_window.py`` rolls the split back 11 years with everything else
unchanged, and there ML-II does not forecast worse than the hand-set kernel.)

    base   trend + seasonal + short                    (what the repo shipped)
    rq     trend + seasonal + RationalQuadratic + short (R&W's remedy)
    rbf    trend + seasonal + RBF + short               (the control)
    base_lin, rq_lin    base and rq with a Linear term  (a trend that cannot
                                                         mean-revert)
    base_quad, rq_quad  the same with a quadratic term  (a trend that can
                                                         also accelerate)

The control is the point. If the fix is RationalQuadratic's heavy tail -- a
scale mixture carrying several lengthscales at once -- then an ordinary RBF in
the same slot, with the same init, should not reproduce it. Measured below.

The linear arms test the diagnosis from the other side: if mean reversion is
what undershoots, a term with no mean to revert to should fix it. They did
not remove the low bias, and a constant slope cannot follow a rise that is
speeding up, so the quadratic arms add the one term that can: a Gaussian
prior on a curvature, built as the product of two Linear kernels. Those two
arms run 2.5x the steps of the others (2000 for the shipped 800): at 800 the
three-term one is still climbing, and stopped there it reports a coverage
that does not survive convergence.

Run:  python experiments/co2.py    (~10 min: seven ML-II fits on n~700, two on n~820)
"""

import os

import numpy as np

from common import plt, save_results, savefig
from gp.gp import GPRegressor
from gp.kernels import RBF, Linear, Matern, Periodic, RationalQuadratic
from gp.optimize import adam_maximize

# Resolved against this file, not the working directory: the README documents
# running the experiments from experiments/, where a CWD-relative "data/..."
# does not exist.
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "data", "co2_mm_mlo.txt")


def load_co2():
    raw = np.loadtxt(DATA, comments="#")
    t, ppm = raw[:, 2], raw[:, 3]
    keep = ppm > 0  # missing months are flagged negative
    return t[keep], ppm[keep]


def make_kernel(medium=None, center=None, quadratic=False):
    """The CO2 composite, optionally with a medium-term term in the third slot.

    ``medium`` is None (the original three-term kernel, 8 free params),
    "rq" (RationalQuadratic, 11) or "rbf" (the control, 10). The trend,
    seasonal and short-term components are identical in all three, and the two
    medium terms share an init (s2=0.66, l=1.2, R&W Sec. 5.4.3's values), so
    the rq-vs-rbf comparison isolates the scale mixture and nothing else.

    ``center`` adds a Linear term pinned to zero there (one more free
    parameter). Its init is a prior slope sd of 1 ppm/yr, the order of the
    observed rise. It goes last so the other terms keep their slots in theta.

    ``quadratic`` adds a curvature term after the line, and needs ``center``.
    Linear * Linear is s2 (x - c)^2 (x' - c)^2, the kernel of f = a (x - c)^2
    with a ~ N(0, s2). The second factor's s2 is frozen at 1 so the product
    has one free scale, not two that only enter as their product. The init is
    a prior sd of 0.02 ppm/yr^2 on a, the order of the observed acceleration
    (the rise went from under 1 to over 2 ppm/yr across the training years).
    """
    trend = RBF(s2=50.0**2, l=40.0)
    # Period frozen at 1.0 yr (known physics + gradient stability); see module docstring.
    seasonal = Periodic(s2=4.0, l=1.3, p=1.0, fixed=["p"]) * RBF(s2=1.0, l=90.0)
    short = Matern(nu=1.5, s2=0.5, l=1.0)
    if medium is None:
        k = trend + seasonal + short
    elif medium == "rq":
        k = trend + seasonal + RationalQuadratic(s2=0.66, l=1.2, alpha=0.78) + short
    elif medium == "rbf":
        k = trend + seasonal + RBF(s2=0.66, l=1.2) + short
    else:
        raise ValueError(f"medium must be None, 'rq' or 'rbf'; got {medium!r}")
    if center is None:
        if quadratic:
            raise ValueError("quadratic needs a center")
        return k
    k = k + Linear(s2=1.0, c=center)
    if quadratic:
        k = k + Linear(s2=0.02**2, c=center) * Linear(s2=1.0, c=center, fixed=["s2"])
    return k


def fit(t, y, steps=800, lr=0.01, medium=None, center=None, quadratic=False):
    X = t[:, None]
    y_mean = y.mean()
    model = GPRegressor(make_kernel(medium, center, quadratic), noise_var=0.05)
    best, hist = adam_maximize(
        lambda p: model.lml_and_grad(X, y - y_mean, p),
        model.params, lr=lr, steps=steps,
    )
    model.params = best
    model.fit(X, y - y_mean)
    return model, y_mean, hist


def main(steps=800):
    t, y = load_co2()
    print(f"{len(t)} monthly observations, {t.min():.1f} - {t.max():.1f}")
    if steps != 800:
        print(f"(--steps {steps}: the convergence check, not the shipped run)")

    # ---- honest out-of-sample test: train < 2015, predict >= 2015 ----
    train = t < 2015.0
    Xtr, ytr = t[train][:, None], y[train]
    horizon = t[~train].max() - 2015.0

    def heldout(model, y_mean):
        mu, var = model.predict(t[~train][:, None], include_noise=True)
        resid = y[~train] - (mu + y_mean)
        rmse = float(np.sqrt(np.mean(resid**2)))
        cover = float(np.mean(np.abs(resid) < 1.96 * np.sqrt(var)))
        # Is a miss a displaced mean or a narrow band? Signed error (data minus
        # forecast) and the predictive sd it is being compared with.
        return rmse, cover, float(np.mean(resid)), float(np.mean(np.sqrt(var)))

    # Reference: the hand-set kernel WITHOUT optimization (physically motivated
    # inits). This is the "prior knowledge" baseline the ML-II optima are judged
    # against on the 11-year extrapolation.
    y_mean = ytr.mean()
    ref = GPRegressor(make_kernel(), noise_var=0.05).fit(Xtr, ytr - y_mean)
    ref_rmse, ref_cover, ref_bias, ref_sd = heldout(ref, y_mean)
    ref_trend_l = float(np.exp(ref.kernel.theta[1]))

    print(f"held-out 2015-{t.max():.1f} ({horizon:.1f} yr), n_train = {train.sum()}:")
    print(f"  {'model':<26} {'LML':>18}  {'RMSE':>8}  {'95% cov':>7}  {'trend l':>7}"
          f"  {'last 1/4':>9}  bias / sd")
    print(f"  {'hand-set init (no opt)':<26} {'--':>18}  {ref_rmse:8.2f}  "
          f"{ref_cover:7.2f}  {ref_trend_l:6.0f} yr  {'':>9}"
          f"  {ref_bias:+6.2f} / {ref_sd:.2f}")

    # Centered on the training inputs, so the slope and the level are separate.
    c = float(Xtr.mean())
    rows = {}
    for arm, medium, center, quad, label in (
            ("base", None, None, False, "ML-II, base"),
            ("rq", "rq", None, False, "ML-II, + RationalQuad"),
            ("rbf", "rbf", None, False, "ML-II, + RBF (control)"),
            ("base_lin", None, c, False, "ML-II, + Linear"),
            ("rq_lin", "rq", c, False, "ML-II, + RQ + Linear"),
            ("base_quad", None, c, True, "ML-II, + Lin + Quad"),
            ("rq_quad", "rq", c, True, "ML-II, + RQ + Lin + Quad")):
        # The quadratic arms get 2.5x the steps. At 800 the three-term one is
        # 2.7 nats short of its optimum and reads 1.72 ppm with 0.96 coverage;
        # converged it is 1.94 and 0.78, and identical from step 2000 to 6000.
        # RQ + quadratic over the same stretch (--steps 2400): +0.02 nats,
        # RMSE 1.88 either way, coverage 0.84 -> 0.85.
        arm_steps = steps * 5 // 2 if quad else steps
        model, ym, hist = fit(Xtr[:, 0], ytr, steps=arm_steps, medium=medium,
                              center=center, quadratic=quad)
        lml0, lml_best = hist[0], max(hist)
        # ML-II must improve the evidence it is optimizing, in every arm.
        assert lml_best > lml0, f"{label}: ML-II must improve the marginal likelihood"
        rmse, cover, bias, sd = heldout(model, ym)
        trend_l = float(np.exp(model.kernel.theta[1]))
        # How much of the climb arrived in the last quarter of the run: the
        # cheap, always-printed version of "is 800 steps enough?". The
        # expensive version is --steps 2000: base, control and base + Linear do
        # not move; RQ gains 0.06 nats and its RMSE moves 0.0015 ppm, and
        # RQ + Linear gains 0.08 nats and moves 0.02 ppm.
        tail = lml_best - max(hist[:-len(hist) // 4])
        rows[arm] = dict(lml0=lml0, lml=lml_best, rmse=rmse, cover=cover,
                         bias=bias, mean_sd=sd,
                         trend_l=trend_l, last_quarter=tail, steps=arm_steps,
                         theta=np.exp(model.kernel.theta),
                         noise_var=model.noise_var)
        print(f"  {label:<26} {lml0:7.1f} ->{lml_best:8.1f}  {rmse:8.2f}  "
              f"{cover:7.2f}  {trend_l:6.0f} yr  {tail:+9.2f}"
              f"  {bias:+6.2f} / {sd:.2f}")

    base, rq, rbf = rows["base"], rows["rq"], rows["rbf"]
    print(
        "\n  The negative result stands, weakened. ML-II on the shipped kernel still\n"
        "  extrapolates WORSE than the unoptimized init ({:.2f} vs {:.2f} ppm): it buys\n"
        "  in-sample evidence by SHORTENING the trend to {:.0f} yr, and an RBF trend\n"
        "  mean-reverts beyond its lengthscale, so it undershoots an {:.0f}-yr rise.\n"
        "  A medium-term term confirms that diagnosis mechanically -- with one\n"
        "  present the evidence now prefers a trend of {:.0f} yr, LONGER than the\n"
        "  hand-set {:.0f}, and the RMSE falls {:.1f}x to {:.2f} ppm.\n"
        "\n  But it is not the scale mixture that does it. A plain RBF in the same\n"
        "  slot, same init, lands at {:.2f} ppm against RationalQuadratic's {:.2f} --\n"
        "  a {:.0f}% difference. What was missing was a medium-term component of ANY\n"
        "  shape, not a heavy tail. The evidence can tell them apart ({:+.1f} nats for\n"
        "  RQ) and the 11-year forecast cannot.\n"
        "\n  And it barely moves the calibration: 95% coverage is {:.2f} for the RQ\n"
        "  fit against {:.2f} for the hand-set init. ML-II maximizes evidence,\n"
        "  not forecast skill, and that is still the result."
        .format(base["rmse"], ref_rmse, base["trend_l"], horizon,
                rq["trend_l"], ref_trend_l, base["rmse"] / rq["rmse"], rq["rmse"],
                rbf["rmse"], rq["rmse"], 100 * abs(rbf["rmse"] - rq["rmse"]) / rq["rmse"],
                rq["lml"] - rbf["lml"], rq["cover"], ref_cover)
    )
    bl, rl = rows["base_lin"], rows["rq_lin"]
    print(
        "\n  A linear trend term helps the base kernel ({:.2f} -> {:.2f} ppm) less than\n"
        "  the medium-term term does. On top of RQ it leaves the forecast alone\n"
        "  ({:.2f} -> {:.2f} ppm, bias {:+.2f} -> {:+.2f}) and widens the band\n"
        "  (sd {:.2f} -> {:.2f}), which is where coverage {:.2f} -> {:.2f} comes from."
        .format(base["rmse"], bl["rmse"], rq["rmse"], rl["rmse"], rq["bias"],
                rl["bias"], rq["mean_sd"], rl["mean_sd"], rq["cover"], rl["cover"])
    )
    bq, rqq = rows["base_quad"], rows["rq_quad"]
    print(
        "\n  A curvature term moves the forecast itself. Both quadratic arms beat\n"
        "  the hand-set kernel's {:.2f} ppm ({:.2f} without the medium-term term,\n"
        "  {:.2f} with it), the bias falls to {:+.2f} / {:+.2f}, and coverage is\n"
        "  {:.2f} / {:.2f}: closer to nominal than any other ML-II fit, still under it."
        .format(ref_rmse, bq["rmse"], rqq["rmse"], bq["bias"], rqq["bias"],
                bq["cover"], rqq["cover"])
    )

    # The README reads the scale mixture off at a 20-year lag: how much of the
    # medium-term variance each fitted medium term still carries there. Slots
    # 6.. of theta are the medium term's (s2, l[, alpha]) in both arms.
    lag = np.array([[0.0], [20.0]])
    med_rq = RationalQuadratic(*rq["theta"][6:9])(lag, lag)
    med_rbf = RBF(*rbf["theta"][6:8])(lag, lag)

    # The step-by-step walkthrough's readings of the hand-set kernel, at the
    # lags it names. Pure kernel evaluations, no fit involved.
    def at(k, lags):
        return {f"{d:g}": float(k(np.zeros((1, 1)), np.array([[d]]))[0, 0])
                for d in lags}

    seasonal0 = (Periodic(s2=4.0, l=1.3, p=1.0, fixed=["p"])
                 * RBF(s2=1.0, l=90.0))
    walkthrough = dict(
        prior_var=float(make_kernel("rq")(np.zeros((1, 1)), np.zeros((1, 1)))[0, 0]),
        seasonal=at(seasonal0, (0.5, 1.0, 10.0)),
        short=at(Matern(nu=1.5, s2=0.5, l=1.0), (1.0, 3.0)),
        medium=at(RationalQuadratic(s2=0.66, l=1.2, alpha=0.78), (1.0, 5.0, 20.0)),
        medium_rbf_log=float(np.log(RBF(s2=0.66, l=1.2)(
            np.zeros((1, 1)), np.array([[20.0]]))[0, 0] / 0.66)),
    )

    # ---- refit on all data, extrapolate to 2040 ----
    # The RQ + quadratic composite: the best evidence and the best hold-out in
    # the table above, so it is what the headline figure shows. Same 2.5x
    # steps as its hold-out arm, centered on the full record this time.
    # Run to 5000 steps instead, the evidence gains 0.02 nats, the 2039 mean
    # moves 0.03 ppm and the half-width goes 3.22 -> 3.29: the RQ term's
    # (s2, l, alpha) keep drifting along a flat direction.
    c_all = float(t.mean())
    model_all, mean_all, hist_all = fit(t, y, steps=steps * 5 // 2, medium="rq",
                                        center=c_all, quadratic=True)
    # The composite the figure used to show, kept as the comparison: what the
    # curvature term does to the forecast is the thing a reader should see.
    model_rq, mean_rq, _ = fit(t, y, steps=steps, medium="rq")
    t_star = np.linspace(t.min(), 2040.0, 2000)
    mu_s, var_s = model_all.predict(t_star[:, None], include_noise=True)
    mu_s = mu_s + mean_all
    sd_s = np.sqrt(var_s)
    mu_rq = model_rq.predict(t_star[:, None], include_noise=True)[0] + mean_rq

    # The forecast as two numbers per model: the mean over the twelve months of
    # 2039 (a whole year, so the season averages out) and the mean half-width
    # of the 95% band over the same months.
    months = 2039.0 + (np.arange(12) + 0.5) / 12

    def year_2039(model, y_mean):
        mu, var = model.predict(months[:, None], include_noise=True)
        return dict(mean=float(np.mean(mu + y_mean)),
                    half_width=float(np.mean(1.96 * np.sqrt(var))))

    forecast = dict(rq_quad=year_2039(model_all, mean_all),
                    rq=year_2039(model_rq, mean_rq),
                    last_12_months=float(np.mean(y[-12:])))
    print("2039 annual mean, 95% half-width (last 12 observed months: "
          f"{forecast['last_12_months']:.1f} ppm):")
    for key, label in (("rq_quad", "RQ + Lin + Quad (figure)"),
                       ("rq", "RQ, no polynomial terms")):
        f = forecast[key]
        print(f"  {label:<26} {f['mean']:7.1f} +- {f['half_width']:.1f} ppm")

    # theta reports FREE params only -- the period is frozen and printed apart.
    names = (["trend s2", "trend l", "per s2", "per l", "decay s2", "decay l",
              "med s2", "med l", "med alpha", "short s2", "short l",
              "lin s2", "quad s2"])
    learned = np.exp(model_all.kernel.theta)
    assert len(names) == learned.size, (len(names), learned.size)
    tail_all = max(hist_all) - max(hist_all[:-len(hist_all) // 4])
    print(f"learned hyperparameters (LML {max(hist_all):.1f}, "
          f"last quarter {tail_all:+.2f}):")
    for n, v in zip(names, learned):
        print(f"  {n:>9}: {v:10.4g}")
    print(f"  {'per p':>9}: {1.0:10.4g}   (fixed at 1 yr)")
    print(f"  {'noise s2':>9}: {model_all.noise_var:10.4g}")

    # The README transcribes every number above from this file. --steps 2000
    # is a check, not the shipped run, so it does not overwrite the log.
    if steps == 800:
        save_results("co2", dict(
            n_obs=len(t), t_min=float(t.min()), t_max=float(t.max()),
            n_train=int(train.sum()), horizon=float(horizon),
            handset=dict(rmse=ref_rmse, cover=ref_cover, trend_l=ref_trend_l,
                         bias=ref_bias, mean_sd=ref_sd),
            arms=rows, center=c,
            lag20_share={"rq": float(med_rq[0, 1] / med_rq[0, 0]),
                         "rbf": float(med_rbf[0, 1] / med_rbf[0, 0])},
            full_fit=dict(theta=learned, noise_var=model_all.noise_var,
                          n_free=int(learned.size) + 1, center=c_all,
                          lml=max(hist_all), last_quarter=tail_all,
                          steps=steps * 5 // 2),
            forecast_2039=forecast,
            walkthrough=walkthrough,
        ))

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 3.6), constrained_layout=True,
        gridspec_kw={"width_ratios": [2.2, 1.0]},
    )
    ax = axes[0]
    ax.plot(t, y, ".", ms=1.2, alpha=0.5, label="NOAA monthly mean")
    ax.plot(t_star, mu_s, lw=0.9, color="C1", label="GP mean")
    ax.fill_between(t_star, mu_s - 1.96 * sd_s, mu_s + 1.96 * sd_s,
                    color="C1", alpha=0.25, lw=0, label="95% predictive")
    ax.axvline(t.max(), color="gray", ls=":", lw=1)
    ax.set_xlabel("year")
    ax.set_ylabel(r"CO$_2$ (ppm)")
    ax.set_title("Mauna Loa CO$_2$: trend + season + medium-term + short-term"
                 " + line + curvature", loc="left", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1]
    zoom = t_star > 2022
    ax.plot(t_star[zoom], mu_rq[zoom], lw=0.7, color="gray",
            label="without line + curvature")
    ax.plot(t_star[zoom], mu_s[zoom], lw=1.0, color="C1")
    ax.fill_between(t_star[zoom], (mu_s - 1.96 * sd_s)[zoom],
                    (mu_s + 1.96 * sd_s)[zoom], color="C1", alpha=0.25, lw=0)
    recent = t > 2022
    ax.plot(t[recent], y[recent], ".", ms=2.5, alpha=0.7)
    ax.axvline(t.max(), color="gray", ls=":", lw=1)
    ax.set_xlabel("year")
    ax.set_title("The forecast keeps the seasons", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    savefig(fig, "co2_forecast.png")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Mauna Loa CO2 GP experiment")
    ap.add_argument("--steps", type=int, default=800,
                    help="Adam steps per ML-II fit (800 ships; 2000 is the "
                         "convergence check the README quotes)")
    main(**vars(ap.parse_args()))
