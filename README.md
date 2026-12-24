# gp-from-scratch

![ci](https://github.com/porth-bot/gp-from-scratch/actions/workflows/ci.yml/badge.svg)

Gaussian process regression in pure NumPy (no GPy, no GPflow, no
scikit-learn in the library itself) with **every hand-derived gradient
checked against finite differences** and **every posterior cross-checked
against scikit-learn** in the tests. Kernels with analytic log-space
gradients, marginal-likelihood optimization, calibration analysis, and a
real-data forecast (Mauna Loa CO₂), plus the neural-tangent-kernel
correspondence: a from-scratch wide ReLU network converging to its analytic
GP limit as width grows.

![co2](figures/co2_forecast.png)

*Mauna Loa CO₂, 819 monthly means (1958–2026), fit with a hand-composed
kernel: RBF trend + (Periodic × RBF) drifting seasonality + RationalQuadratic
medium-term + Matérn-3/2 short-term + a line and a curvature term, whose
fourteen free hyperparameters are set by maximizing the evidence. The seasonal
period is frozen at exactly 1 year (known physics; it also removes a gradient
instability). The forecast to 2040 keeps the seasons because the kernel says
the correlation is exactly periodic.*

## Problem

A Gaussian process places a prior directly on functions: any finite set of
values $f(X)$ is jointly Gaussian with covariance $K_{ij} = k(x_i, x_j)$.
With Gaussian observation noise, the posterior is Gaussian in closed form
(no MCMC, no variational bound), so regression, uncertainty, and model
selection all reduce to linear algebra. This repo implements that linear
algebra from scratch, the kernels and their gradients by hand, and then
follows the same math out to its large-width neural-network limit.

Everything rests on one identity ($(f(X_*), y)$ is jointly Gaussian) and
Gaussian conditioning via the Schur complement (derived in
[`theory/derivations.md`](theory/derivations.md), Sec. 1):

$$\mu_* = K_*^\top (K + \sigma^2 I)^{-1} y, \qquad \Sigma_* = K_{**} - K_*^\top (K + \sigma^2 I)^{-1} K_*.$$

The inverse is never formed. With $L = \operatorname{chol}(K + \sigma^2 I)$,
predictions are two triangular solves and the log-determinant is
$2\sum_i \log L_{ii}$, free from the same factorization that gives the mean.
Hyperparameters come from **type-II maximum likelihood** (empirical Bayes):
maximize the log evidence

$$\log p(y \mid \theta) = -\tfrac12 y^\top \alpha - \sum_i \log L_{ii} - \tfrac{n}{2}\log 2\pi,$$

whose three terms are data fit, an Occam complexity penalty, and a constant.
Its gradient is the trace identity

$$\frac{\partial}{\partial\theta_j}\log p(y\mid\theta) = \tfrac12\operatorname{tr}\!\big[(\alpha\alpha^\top - K^{-1})\,\partial_{\theta_j}K\big],$$

derived in Sec. 2 and checked against central differences in the tests.

## What's implemented

| Module | Contents |
|---|---|
| [`gp/gp.py`](gp/gp.py) | Exact GP regression via Cholesky; posterior mean/variance; log marginal likelihood **and** its analytic gradient (trace identity); **closed-form leave-one-out CV** (predictive mean/variance and log-CV score from the *same* factorization: O(n³) once, not n refits; R&W 5.4.2); never forms $K^{-1}$ for prediction |
| [`gp/kernels.py`](gp/kernels.py) | RBF, Matérn (½, 3⁄2, 5⁄2), Periodic, RationalQuadratic (RBF scale mixture; → RBF as α→∞), **ARD** (per-dimension lengthscales; → isotropic RBF when equal), **Gibbs** (nonstationary: input-dependent lengthscale $\ell(x)=e^{a+bx}$, PSD for any positive $\ell(\cdot)$; → RBF exactly when $b=0$), **Linear** (Bayesian linear regression as a kernel, for trends that do not revert), each with analytic gradients in **log-parameter space**, plus `Sum`/`Product` composition and a **frozen-hyperparameter mask** (freeze e.g. a known period; `theta`/`grads`/`n_params` all honor it) |
| [`gp/optimize.py`](gp/optimize.py) | Adam on the (negative) log evidence, with a callback for path logging, plus **multi-start ML-II** (the evidence is multimodal, §9) |
| [`gp/rff.py`](gp/rff.py) | **Random Fourier features** (Rahimi & Recht 2007): the RBF's spectral density from Bochner's theorem, a cos/sin feature map that reproduces $k(x,x)$ *exactly*, and Bayesian linear regression in that feature space: the $O(n^3) \to O(nD^2)$ approximate GP (§10) |
| [`gp/laplace.py`](gp/laplace.py) | **Non-Gaussian likelihoods** via the Laplace approximation (R&W Alg. 3.1/3.2): Bernoulli-logit, Poisson-log and a Gaussian control, a damped Newton solve that factorizes $B = I + W^{1/2}KW^{1/2}$ rather than $K$, the approximate log evidence, and predictive probabilities averaged over the latent by Gauss-Hermite quadrature, and the evidence gradient with its implicit $d\hat f/d\theta$ term (R&W Alg. 5.1) so ML-II is gradient ascent rather than a grid (§16) |
| [`gp/ep.py`](gp/ep.py) | **Expectation propagation** (R&W Alg. 3.5/3.6) for the same likelihoods: sequential moment-matching site updates, tilted moments by a trapezoid rule on a window derived from log-concavity (checked against the probit closed form), the EP evidence in a form that never divides by a site precision (theory §10.7), predictions, and the evidence gradient at the fixed point (R&W (5.27), theory §10.8) with ML-II by gradient ascent on it. Exact on the Gaussian control through the quadrature, no special case (§17) |
| [`gp/svgp.py`](gp/svgp.py) | The **uncollapsed** sparse bound (Hensman et al. 2013): $q(u)=\mathcal N(m,S)$ in whitened coordinates, an unbiased minibatch estimate of the bound, and **natural-gradient** steps on minibatches. At the optimal $q(u)$ the bound and the predictions equal the collapsed SGPR's exactly, which is what the tests check. `elbo_grads` gives the bound's gradients in the kernel hyperparameters, $\sigma^2$ and $Z$ at fixed $q$, full-data or as unbiased minibatch estimates, and `train` alternates natural-gradient steps on $q$ with Adam steps on the rest (measured against full-batch SGPR in Limitations). `store=False` forms each batch's columns of $A$ on demand, so a fit holds $O(bM)$ of $A$ instead of $O(nM)$ |
| [`gp/nn.py`](gp/nn.py) | A finite-width one-hidden-layer ReLU network with **hand-written backprop**, the empirical object the NTK theory predicts |
| [`gp/ntk.py`](gp/ntk.py) | Arc-cosine kernels $\kappa_0,\kappa_1$ (Cho & Saul 2009), the NNGP and NTK of that network, and the **closed-form linearized-GD trajectory** as a geometric series |

The library depends on NumPy alone. scikit-learn appears only as an
**independent oracle**, in the test suite and in the parity benchmark
(§4), never inside the library, to cross-check posterior means, variances,
and marginal likelihoods against.

### Kernels set the prior

Before any data is seen, a GP *is* its kernel. Drawing sample paths from the
zero-mean prior (Cholesky-factor $K = k(X,X)$ and map standard normals,
$Lz \sim \mathcal N(0, K)$ (`gp.gp.sample_prior`)) shows what each kernel
assumes about the unknown function. Same lengthscale and variance throughout,
so only the kernel *family* changes:

![prior samples](figures/prior_samples.png)

The Matérn family is a smoothness dial: $\nu=\tfrac12$ gives continuous but
nowhere-differentiable paths (Ornstein–Uhlenbeck), $\nu=\tfrac32$ once-
differentiable, $\nu=\tfrac52$ twice-differentiable, and the RBF (the
$\nu\to\infty$ limit) infinitely smooth. The Periodic kernel's draws repeat
exactly, the same construction that lets the CO₂ model above extrapolate a
seasonal cycle. Derivations of the smoothness ladder are in
[`theory/derivations.md`](theory/derivations.md) §5.

## Results

### 1. Is the uncertainty real? (`experiments/validate.py`)

Three checks with known answers.

**Calibration across all levels.** On 40 functions drawn from a known Matérn
prior, the posterior z-scores on held-out latents should be standard normal,
so nominal $q$% intervals should cover $q$% of points, *for every* $q$, not
just 95%. They do; the reliability curve tracks the diagonal.

| nominal | 95% |
|---|---|
| empirical coverage | **0.948** |

**Hyperparameter recovery.** Data generated from known
$(\sigma_f^2,\ell,\sigma_n^2) = (2.0,\ 0.8,\ 0.05)$; ML-II from a generic init
over 8 replicate datasets recovers them:

| parameter | truth | median estimate |
|---|---|---|
| $\sigma_f^2$ | 2.0 | 2.10 |
| $\ell$ | 0.8 | 0.82 |
| $\sigma_n^2$ | 0.05 | 0.05 |

<p align="center"><img src="figures/calibration.png" width="360"><img src="figures/lml_surface.png" width="440"></p>

*Left: credible intervals mean what they say. Right: the evidence surface over
$(\log\ell, \log\sigma_n^2)$ with the Adam path climbing to the truth: the
fit-vs-complexity tradeoff made visible.*

### 2. Real data: Mauna Loa CO₂ (`experiments/co2.py`)

The classic GP demonstration (Rasmussen & Williams 2006, §5.4.3): the kernel
is *read off the physics* (a smooth rising trend, an annual cycle whose shape
drifts slowly, medium-term irregularity belonging to no single scale, and
short-term correlated weather) because independent additive processes add
their kernels:

$$k = \underbrace{\text{RBF}}_{\text{trend}} + \underbrace{\text{Periodic}\times\text{RBF}}_{\text{drifting season}} + \underbrace{\text{RationalQuadratic}}_{\text{medium-term}} + \underbrace{\text{Matérn-}3/2}_{\text{short-term}} \;(+\ \sigma^2).$$

The seasonal **period is frozen at exactly 1 year**, known physics, and a
numerical necessity: near a phase mismatch the periodic log-period gradient is
$\sim\!10^3$ at init, which destabilized Adam and made an earlier free-period
run diverge and fall back to its initialization. With the period pinned, the
remaining hyperparameters optimize smoothly at `lr=0.01` over 800 steps. The
last quarter of the run is worth $+0.04$ nats or less in every arm below. Three
of the five ML-II arms run at 800 steps are converged there: at 2000 steps
their hold-out RMSE moves by under 0.0001 ppm. The two RationalQuadratic arms are still creeping.
Without the linear term, 2000 steps buy another 0.06 nats, move the RMSE by
0.0015 ppm (3.19 either way), shorten the trend from 107 to 105 yr and lift
coverage from 0.32 to 0.35. With it they buy 0.08 nats, move the RMSE from 3.21
to 3.23 ppm and the trend from 69 to 66 yr, and lift coverage from 0.47 to 0.49.
No conclusion below changes.

The two quadratic-trend arms run 2000 steps, because 800 is not enough for
them and the difference is not cosmetic. Stopped at 800, the three-term one is
2.7 nats short of its optimum and reads 1.72 ppm with 0.96 coverage. Converged
it reads 1.94 ppm and 0.78, and nothing moves between step 2000 and step 6000.
Over the same stretch the RationalQuadratic one gains 0.02 nats, its RMSE is
1.88 ppm either way, and its coverage goes from 0.84 to 0.85.

**Honest out-of-sample evaluation.** Fit on data before 2015, forecast the
held-out 2015–2026 months (11.4 years the model never sees):

| model | LML: init → best | held-out RMSE | 95% coverage | trend $\ell$ |
|---|---|---|---|---|
| hand-set init (no optimization) | - | 2.46 ppm | **0.97** | 40 yr |
| ML-II, trend + season + short | −177.2 → −170.9 | 8.05 ppm | 0.09 | 21 yr |
| ML-II, + RationalQuadratic | −184.8 → −154.7 | 3.19 ppm | 0.32 | 107 yr |
| ML-II, + RBF *(control)* | −184.7 → −161.3 | 3.22 ppm | 0.36 | 109 yr |
| ML-II, + Linear | −176.5 → −165.5 | 5.88 ppm | 0.09 | 15 yr |
| ML-II, + RQ + Linear | −184.1 → −154.4 | 3.21 ppm | 0.47 | 69 yr |
| ML-II, + Quadratic trend | −175.4 → −157.3 | 1.94 ppm | 0.78 | 3 yr |
| ML-II, + RQ + Quadratic trend | −183.7 → **−150.7** | **1.88 ppm** | 0.84 | 83 yr |

The result worth reporting is still the one that *isn't* clean: **ML-II raises
the in-sample evidence and extrapolates worse.** On the three-term kernel it
prefers a *shorter* trend lengthscale (21 yr against the hand-set 40) that
captures in-sample wiggle, and an RBF trend mean-reverts beyond its
lengthscale, so the shorter one undershoots a decade of continued rise. (That
is this split. Of the seven forecast origins tried further down, five
reproduce it and two do not.)

That diagnosis is a claim about mechanism, so it can be tested, and R&W's own
CO₂ kernel supplies the test: it carries a fourth, medium-term term that this
one lacked. Wire one in and the evidence's preference **reverses**: it now
wants a trend of 107 yr, *longer* than the hand-set 40, while the hold-out
RMSE falls 2.5×, 8.05 → 3.19 ppm. The mean reversion was the mechanism, and it
is now measured rather than argued.

**But it is not RationalQuadratic's heavy tail that fixes it, which is what
this experiment was run to show.** Put an ordinary RBF in the same slot with
the same init and the hold-out lands at 3.22 ppm, 1% from RQ's 3.19, with
nearly the same trend (109 yr against 107). What the model was missing was a
medium-term component of *any* shape: something to absorb structure at a few
years that was otherwise being paid for out of the trend's lengthscale. The
scale mixture is not invisible. Fitted, RQ's shape parameter falls from 0.78 to
0.098, a very heavy tail: at a 20-year lag it still carries 55% of its own
variance, where the fitted RBF carries $3\times10^{-10}$. The **evidence can
see exactly that**, preferring RQ by 6.6 nats. The 11-year forecast cannot. Two
model-selection criteria disagreeing about a difference one of them resolves and the other cannot even detect.

**And it barely moves the calibration.** The RationalQuadratic fit covers 32% of
held-out points inside its nominal 95% band, against the hand-set kernel's
97%. The RMSE improved 2.5× and the error bars are still wrong by a factor. So
the section's result stands with a sharper edge on it: ML-II maximizes
evidence, not forecast skill, and the standard remedy closes 87% of the RMSE
gap to the hand-set kernel and about a quarter of the coverage gap (0.09 → 0.32
against a nominal 0.95). Reported as measured, not tuned to the held-out set. (This closes
[issue #2](https://github.com/porth-bot/gp-from-scratch/issues/2), which
predicted only the first half of that.)

**A trend that does not revert helps, and is not the missing piece either.** If
mean reversion is the mechanism, the direct remedy is a term that has none.
`Linear` is a Gaussian prior on a slope, and its variance grows without bound
away from the data instead of returning to a constant. Added to the three-term
kernel, it raises the evidence by 5.4 nats and cuts the RMSE by 27%, 8.05 →
5.88 ppm, well short of what the medium-term term does, and coverage stays at
0.09. The trend $\ell$ gets *shorter* still, 15 yr: with a line carrying the
long-run rise, the evidence spends the RBF on wiggle.

Added to the RationalQuadratic composite, it changes the error bars and not the
forecast. The evidence moves 0.3 nats and the RMSE is 3.21 against 3.19, but
coverage goes from 0.32 to 0.47. The mean signed error says why. All of these
models forecast too low, the two RQ fits by the same 2.8 ppm, which is most of
their RMSE. What changes is the width: the mean predictive sd
goes from 1.27 to 1.41 ppm, and the points nearest the edge come inside. The
hand-set kernel is low by 2.2 ppm too, and covers 97% because its sd is 1.63.
So the remaining error is a displaced level that neither a medium-term term nor
a constant slope removes.

**A trend that can accelerate is what moves the forecast.** A constant slope
cannot follow a rise that is speeding up, and this one is: about 0.8 ppm/yr in
the 1960s, about 2.0 in the decade before the split. The "quadratic trend" rows
add a curvature term beside the line. It needs no new kernel: the product of
two `Linear` kernels is $s^2 (x-c)^2 (x'-c)^2$, a Gaussian prior on the
coefficient of a parabola, with the second factor's scale frozen so the product
has one free parameter.

With it, ML-II beats the hand-set kernel on the hold-out for the first time
in this section: 1.94 ppm on the three-term kernel and 1.88 ppm on the
RationalQuadratic composite, against 2.46. The evidence agrees with the
forecast this time, 3.7 nats above the previous best. The mean signed error of
the RationalQuadratic fit falls from 2.8 to 1.7 ppm, and coverage rises to 0.78
and 0.84. The medium-term term, worth a factor of 2.5 earlier, is now worth 3%:
once a line and a parabola carry the long-run rise, the three-term kernel's
"trend" RBF shrinks to a 3 yr lengthscale and does the medium-term job itself.

So the headline needs a narrower reading. ML-II extrapolated worse than the
hand-set kernel in every arm whose trend could not accelerate, and better in
both arms where it could: the failure was in the kernel family. What is left is
calibration. Both quadratic fits still run 1.7 ppm low, which is most of their
RMSE, and neither reaches the nominal 0.95 that the hand-set kernel does. Two
caveats on the comparison itself. The curvature term was added after seeing the
other arms run low on this hold-out, so on this split it is not a blind test.
Its init was set from the training years and not tuned.

**The same seven fits on a second window, and the headline does not survive
it.** Everything above is one hold-out.
[`experiments/co2_second_window.py`](experiments/co2_second_window.py) rolls
the split back by the hold-out's own length: fit on the 545 months before
2003.6, forecast the 137 months from there to 2015. Kernels, inits and step
counts are imported from `co2.py` unchanged, so none of them was chosen with
these held-out months in view.

| second window | LML: init → best | held-out RMSE | 95% coverage | trend $\ell$ |
|---|---|---|---|---|
| not optimized (hand-set) | - | 3.91 ppm | 0.40 | 40 yr |
| trend + season + short | −136.4 → −133.4 | 3.80 ppm | 0.19 | 62 yr |
| + RationalQuadratic | −141.8 → −121.0 | 2.57 ppm | 0.88 | 67 yr |
| + RBF *(control)* | −141.4 → −127.0 | 2.52 ppm | 0.88 | 68 yr |
| + Linear | −136.3 → −133.5 | 3.84 ppm | 0.20 | 55 yr |
| + RQ + Linear | −141.6 → −120.5 | 2.89 ppm | 0.96 | 35 yr |
| + Quadratic trend | −136.0 → −123.9 | **0.37 ppm** | 1.00 | 3 yr |
| + RQ + Quadratic trend | −141.7 → **−116.8** | 0.38 ppm | 1.00 | 7 yr |

The curvature term holds up, by more than on the split it was chosen on. Both
quadratic fits forecast these eleven years to 0.37 and 0.38 ppm, against 3.91
for the hand-set kernel and 2.52 for the best fit without the term. Their mean
signed errors are −0.02 and −0.09 ppm, where every other row is between 2.07
and 3.40 ppm low. The evidence puts the RationalQuadratic one first again, 3.7
nats above the best fit without the term. Two smaller results carry over as
well. An RBF in the medium-term slot forecasts as well as
RationalQuadratic on 6.0 fewer nats of evidence. And the linear term widens the
RationalQuadratic fit's band without helping its forecast: the sd goes from
1.44 to 1.65 ppm and coverage from 0.88 to 0.96, while the RMSE gets worse.

What does not carry over is the result this section led with. **On this window
ML-II does not lose to the hand-set kernel.** All seven optimized rows are
below its 3.91 ppm, the three-term kernel among them at 3.80, with a trend
lengthscale that grows to 62 yr here where it shrank to 21 on the 2015 split.
The hand-set kernel's 0.97 coverage belonged to that split too: here it is
0.40, with the same predictive sd (1.65 against 1.63 ppm) around a forecast
that is 3.4 ppm low. So "ML-II raises the evidence and extrapolates worse" is a
statement about one split of these two (the seven origins below side with it
five times). What both splits support is narrower: every kernel
here whose trend cannot accelerate forecasts low, optimized or not, and the
two that can are the best two rows of both tables.

Calibration changes sign. The quadratic fits covered 0.78 and 0.84 of the
first hold-out and cover all of this one, with a predictive sd 3.5 and 3.7
times their RMSE. One band too narrow and one too wide is not evidence of a
calibrated band, and two windows cannot say which is typical. Seven origins,
below, say too narrow more often.

Convergence was checked for the three arms where it could matter, with the
script's `--steps` flag (these reruns are not logged). Run to 5000 steps, the
three-term quadratic fit does not move. The RationalQuadratic one arrives late
(its last quarter is worth 0.60 nats) but has arrived: 6000 steps add 0.014
nats, and it reads 0.38 ppm and 1.00 either way. RQ + Linear at 2000 steps
gains 0.04 nats and reads 2.86 ppm with 0.97 coverage. The other four arms
gain under 0.004 nats in their last quarter and were not rerun here. For the
RationalQuadratic one that was a mistake: at 2000 steps, in the run below, it
reads 2.52 ppm and 0.93.

This is not an independent test. Its training record is a prefix of the first
one's, and its held-out months are months the first split trained on. That
matters in one place: the curvature term's init, a prior sd of 0.02 ppm/yr² on
the parabola's coefficient, was set from the first split's training years,
which include these months. ML-II moves it to 0.012 on both splits. And the
decision to add a curvature term at all was made knowing the whole record.

**Seven forecast origins, and the curvature term has a failure of its own.**
[`experiments/co2_rolling.py`](experiments/co2_rolling.py) steps the split back
from 2015 by half the horizon at a time, to 1980.9, refitting on everything
before each origin and scoring the next 11.4 years. The first and third rows
are the two splits above, refitted. Cells are held-out RMSE in ppm, coverage of
the 95% band in parentheses; the growth column is the slope of the record over
the 11.4 years before the origin and over the held-out years, in ppm/yr.

| forecast from | growth: before → held out | hand-set | three-term | + RQ | + Quad | + RQ + Quad |
|---|---|---|---|---|---|---|
| 2015.0 | 2.07 → 2.54 | 2.46 (0.97) | 8.05 (0.09) | 3.19 (0.35) | 1.94 (0.78) | **1.88** (0.84) |
| 2009.3 | 1.96 → 2.43 | 2.79 (0.94) | 8.93 (0.39) | 3.14 (0.59) | 1.51 (0.99) | **1.35** (0.99) |
| 2003.6 | 1.78 → 2.07 | 3.91 (0.40) | 3.80 (0.19) | 2.52 (0.93) | **0.37** (1.00) | 0.38 (1.00) |
| 1997.9 | 1.38 → 1.96 | 5.89 (0.20) | 6.96 (0.03) | 6.16 (0.03) | **3.92** (0.10) | 4.13 (0.16) |
| 1992.2 | 1.60 → 1.78 | 1.17 (0.97) | 2.60 (0.62) | 2.50 (0.79) | 1.76 (0.81) | **1.17** (0.85) |
| 1986.6 | 1.55 → 1.38 | **0.84** (0.99) | 1.52 (0.83) | 1.19 (0.97) | 3.24 (0.38) | 3.06 (0.43) |
| 1980.9 | 1.26 → 1.60 | 0.99 (1.00) | **0.50** (1.00) | 0.69 (1.00) | 0.86 (0.93) | 0.88 (0.99) |

| over the origins | hand-set | three-term | + RQ | + Quad | + RQ + Quad |
|---|---|---|---|---|---|
| mean RMSE, all seven (ppm) | 2.58 | 4.62 | 2.77 | 1.94 | 1.84 |
| mean RMSE, four disjoint (ppm) | 2.13 | 3.74 | 2.23 | 1.23 | 1.08 |
| worst RMSE (ppm) | 5.89 | 8.93 | 6.16 | 3.92 | 4.13 |
| mean coverage, all seven | 0.78 | 0.45 | 0.67 | 0.71 | 0.75 |
| mean log density, all seven | −2.59 | −4.72 | −3.14 | −3.47 | −2.77 |
| mean log density, four disjoint | −2.22 | −3.50 | −2.26 | −1.67 | −1.59 |

On average the curvature term still wins. The RationalQuadratic composite with
it has the lowest mean RMSE, 1.84 ppm against 2.58 for the hand-set kernel, and
is at or below the hand-set kernel at six origins of seven (at 1992.2 the two
tie). But at 1986.6 both quadratic fits are the worst rows, 3.24 and 3.06 ppm
against the hand-set 0.84, forecasting 2.5 and 2.3 ppm too high with coverage
0.38 and 0.43. It is the one origin of the seven after which the growth rate
fell, 1.55 to 1.38 ppm/yr. A parabola fitted to a record that had been speeding
up keeps speeding up, which is the likely reason. So the two splits above, both
followed by faster growth, were the kind this term is good at.

That one miss is enough to change the ranking under a score that reads the
error bars. Averaged over all seven origins the held-out log predictive density
puts the hand-set kernel first, −2.59 against −2.77 per month, because the
quadratic fit scores −7.31 at 1986.6. Over the four origins whose held-out
windows do not overlap (which leave 1986.6 out) the order is the other way
round, −1.59 against −2.22. Seven overlapping windows do not settle that.

The section's first result comes back in part. Without the curvature term,
ML-II raises the evidence and forecasts worse than the hand-set kernel at five
origins of seven, for the three-term kernel and for the RationalQuadratic one
alike. The two exceptions are the same for both, 2003.6 and 1980.9, so the
second window above was one of the unusual ones. Nor is the evidence a guide to
which fit to trust: it ranks the RationalQuadratic composite with curvature
first at all seven origins, and that fit has the lowest RMSE of the four at
three.

No band here is calibrated. The best mean coverage is the hand-set kernel's
0.78, and the kernel in the headline figure averages 0.75, from 0.16 at 1997.9
to 1.00 at 2003.6. At 1997.9 growth went from 1.38 to 1.96 ppm/yr and every
kernel ran at least 3.5 ppm low.

Two notes on the run. The RationalQuadratic arm gets 2000 Adam steps here
instead of 800. At the two splits above that moves its RMSE by at most 0.05 ppm
and its coverage from 0.32 to 0.35 and from 0.88 to 0.93. On shorter records it
matters more: at 1992.2 it reads 1.33 ppm at step 800 and 2.50 at 2000, for
0.46 nats, so the shorter run would have flattered it (that comparison is not
logged). And the origins are not independent: the training records are nested,
neighboring held-out windows overlap by half, and the hand-set values and the
curvature term's init were chosen knowing years that the early origins hold
out.

**Choosing the kernel by past forecasts does worse than the evidence.** The
evidence picks the same fit at every origin and that fit is not always the best
one, so the obvious alternative is to pick whichever kernel has forecast best so
far. [`experiments/co2_select.py`](experiments/co2_select.py) does that from
the table above with no new fits: standing at an origin, score all five kernels
on forecasts from earlier origins whose window has already closed, take the
best, and read off how its refit did on the years that follow. The windows are
the full 11.4 years or the first 5.7, the score is log density or RMSE, and it
is read on the latest closed window or averaged over all of them. All eight
combinations are in the table, over the five origins from 1992.2 on, the ones
where every rule has a closed window to look at.

| kernel picked by | mean RMSE (ppm) | mean log density | mean coverage |
|---|---|---|---|
| evidence | **1.78** | **−2.20** | 0.77 |
| log density, 11.4 yr, latest | 3.02 | −3.60 | 0.60 |
| log density, 11.4 yr, all past | 3.14 | −3.52 | 0.74 |
| RMSE, 11.4 yr, latest | 2.47 | −2.63 | 0.72 |
| RMSE, 11.4 yr, all past | 3.42 | −3.15 | 0.60 |
| log density, 5.7 yr, latest | 3.21 | −3.69 | 0.58 |
| log density, 5.7 yr, all past | 3.18 | −3.67 | 0.58 |
| RMSE, 5.7 yr, latest | 2.50 | −3.27 | 0.70 |
| RMSE, 5.7 yr, all past | 2.67 | −4.16 | 0.70 |
| hand-set kernel, always | 3.25 | −3.00 | 0.70 |
| best log density in hindsight | 1.78 | −2.18 | 0.79 |

The best of the eight averages 2.47 ppm against 1.78 for the evidence. Out of
their 44 picks, one has a lower RMSE than the evidence's pick at the same
origin, by 0.02 ppm. The likely reason is the growth column above: the rate
keeps changing, so the kernel that suited the last window is often wrong for
the next one. At 2003.6, for instance, the latest closed 11.4-year window is
the one from 1992.2, where the hand-set kernel had the best log density. It
then missed by 3.91 ppm where the curvature fits missed by 0.37 and 0.38.

This is not evidence that the evidence can tell a good kernel from a bad one.
It named the same kernel every time, so its row is also the row for always
using the curvature composite, a kernel that was added knowing the whole
record. The five origins also leave out 1986.6, where that kernel fails.
The 5.7-year rules can choose there too, and over those six origins
the evidence averages 2.00 ppm and −3.06 against 2.63 and −4.66 for the
best of them, while always using the hand-set kernel gives 2.85 ppm and −2.76,
the best log density of the three. With five or six overlapping origins, the
safe reading is that validation on past windows did not help here.

**Averaging the kernels' forecasts gives the best mean log density, and it is
still not calibrated.** Instead of picking a kernel, keep all five fits
and forecast with their mixture, the average of their predictive distributions,
scored exactly: the mixture's log density, the RMSE of its mean, and coverage of
its central 95% interval, read from its CDF
([`experiments/co2_average.py`](experiments/co2_average.py)). A one-kernel
mixture reproduces the rolling log's numbers, and the test suite checks the
mixture scoring against closed forms and a numerical integral. Three
weightings, all fixed before any held-out year was looked at: equal over the
five kernels, equal over the four ML-II fits, and proportional to evidence over
those four. Over the seven origins and over the four disjoint windows:

| forecast | mean RMSE (ppm), all seven | mean log density | mean coverage | RMSE, disjoint four | log density, disjoint four | coverage, disjoint four |
|---|---|---|---|---|---|---|
| hand-set kernel | 2.58 | −2.59 | 0.78 | 2.13 | −2.22 | 0.84 |
| evidence's pick | **1.84** | −2.77 | 0.75 | **1.08** | **−1.59** | 0.92 |
| equal, five kernels | 2.66 | −2.29 | **0.81** | 1.94 | −1.88 | 0.91 |
| equal, four ML-II | 2.72 | −2.32 | 0.76 | 1.95 | −1.88 | 0.86 |
| evidence-weighted | 1.87 | **−2.19** | 0.75 | 1.10 | −1.60 | 0.92 |

The evidence-weighted mixture has the best mean log density of the five rows
over all seven origins, and an RMSE within 0.03 ppm of the pick. It is also
close to the pick in its weights: the curvature composite carries 0.90 to 0.98
of the evidence weight at every origin. Its density gain is the other 2 to 10
percent widening the band where the composite is overconfident: at 1986.6 the
pick scores −7.31 and the mixture −3.11, while the hand-set kernel scores −1.55
there. On the four disjoint windows it ties the pick (−1.60 against −1.59), so
the gain is not established at this sample size. The equal-weight mixture has
the closest coverage to nominal, 0.81, but its RMSE is second worst, behind
the four-fit mixture. No weighting's mean coverage reaches the nominal 0.95, so
the band problem in the headline forecast is not solved by averaging.

The forecast at the top of this README is that model, the RationalQuadratic
composite with the line and the curvature term, refit on all 819 months. It
used to be the composite with no polynomial terms, which the quadratic one
beats by 4.0 nats and 1.3 ppm on the split above. The right-hand panel keeps
the old mean as a gray line, and the two part ways within a decade: averaged
over the twelve months of 2039 the new fit forecasts 465.3 ppm and the old one
461.1, against 428.1 over the last twelve observed months. The 95% band changes
more than the mean does, from ±8.0 ppm to ±3.2. (Run to 5000 steps instead of
2000, the fit gains 0.02 nats, the mean moves 0.03 ppm and the band reads
±3.3.) Read that band with both hold-outs in mind: the same kernel covered 84%
of held-out points on the 2015 split, not 95%, and ran 1.7 ppm low, and on the
2003 split it covered all of them with a band several times its error. So ±3.2
is not a calibrated band. Over the seven origins its kernel averages 0.75
coverage, so too narrow is the likelier error. A parabola is also a strong
assumption thirteen years out, and nothing here tests it past 2026.

#### Building that kernel, step by step

The composite above is not a black box: it is four physical assumptions, each
one a kernel, combined with `+` and `×`. Two composition rules are all you
need, both a consequence of what a kernel *is* (a covariance):

- **Independent processes add.** If $y = f_1 + f_2$ with $f_1 \perp f_2$, then
  $\operatorname{Cov}(y) = \operatorname{Cov}(f_1) + \operatorname{Cov}(f_2)$, so
  $k = k_1 + k_2$. `Sum` (and the `k1 + k2` operator) does exactly this.
- **Modulation multiplies.** The covariance of a product of independent
  processes is the product of their covariances, so $k = k_1 \times k_2$ lets one
  kernel *gate* another. `Product` (and `k1 * k2`).

Read the physics off the Mauna Loa curve and translate each clause:

```python
from gp.kernels import RBF, Matern, Periodic, RationalQuadratic

# 1. A smooth, decades-long rising trend. RBF, big amplitude (sd 50 ppm),
#    long lengthscale (40 yr) so it is nearly constant across a few years.
trend    = RBF(s2=50.0**2, l=40.0)

# 2. An annual cycle whose SHAPE drifts slowly. Periodic gives the exact
#    12-month repeat (period frozen at 1 yr); multiplying by a long RBF
#    (l=90 yr) lets this year's cycle differ a little from a cycle decades away.
seasonal = Periodic(s2=4.0, l=1.3, p=1.0, fixed=["p"]) * RBF(s2=1.0, l=90.0)

# 3. Medium-term irregularity belonging to no one scale -- El Nino years and
#    the like. RationalQuadratic is a Gamma mixture of RBFs, so alpha dials
#    between "one lengthscale" (large) and "many" (small).
medium   = RationalQuadratic(s2=0.66, l=1.2, alpha=0.78)

# 4. Short-term correlated "weather". Matern-3/2, lengthscale ~1 yr, decays fast.
short    = Matern(nu=1.5, s2=0.5, l=1.0)

kernel = trend + seasonal + medium + short  # Sum of (RBF, Product, RQ, Matern)
```

The tree carries its own free-parameter bookkeeping, so ML-II optimizes it
without you tracking indices: `Sum`/`Product` split the flat `theta` vector by
each child's `n_params`, and a `fixed=` parameter simply disappears from the
count:

```python
>>> trend.n_params, seasonal.n_params, medium.n_params, short.n_params
(2, 4, 3, 2)                                # Periodic's p is frozen
>>> kernel.n_params                         # 11 free (+ noise_var = 12)
11
```

Every number in the composite has a reading you can check numerically. The
prior variance at a point is the sum of the parts (`k(x,x) = 2500 + 4 + 0.66 +
0.5 = 2505.16` ppm²). The `seasonal` term is worth watching because it is the
product:
at a **half-year** gap the annual cycle is in antiphase, so its covariance
collapses (`4.0 → 1.22`); at a **full year** it is back in phase (`≈ 4.0`); and
even **ten years** apart it is still `≈ 3.98`, because the RBF envelope
($\ell=90$ yr) has barely decayed. That is precisely "same-shaped season,
drifting by a hair per decade." The `short` Matérn, by contrast, falls from
`0.24` at one year to `0.017` at three: weather, not climate. And `medium` is
the one to read at long lag, because that is the whole reason for a scale
mixture: `0.66 → 0.50` at a year, `0.094` at five, and still `0.0115` at
**twenty**, where an RBF with the same variance and lengthscale is at
$e^{-139}$. Add them and you have a prior that already *looks like* the data
before a single hyperparameter is optimized, which is why the hand-set kernel
forecasts as well as it does (§2).

### 3. Wide networks *are* Gaussian processes (`experiments/ntk_experiments.py`)

The same GP math predicts the behavior of a neural network. For a
one-hidden-layer ReLU net $f(x) = \sqrt{2/m}\,a^\top\mathrm{relu}(Wx)$, two
infinite-width limits have closed forms built from the arc-cosine kernels
(Sec. 6–7): the outputs at initialization are a GP with covariance
$\mathrm{NNGP} = 2\kappa_1$, and training dynamics are governed by the
$\mathrm{NTK} = 2\kappa_1 + 2\kappa_0\,(x{\cdot}x')$.

**Outputs Gaussianize as width grows.** The finite net's output distribution
approaches the NNGP: its *variance* matches at any width (to $\le0.3\%$
here), but *Gaussianity* only arrives at rate $1/m$, visible as excess
kurtosis decaying:

| width $m$ | 4 | 16 | 64 | 256 |
|---|---|---|---|---|
| \|excess kurtosis\| | 3.75 | 0.95 | 0.23 | **0.057** |
| \|var − NNGP\|/NNGP | 0.0018 | 0.0024 | 0.0009 | 0.0023 |

**Trained-network predictions converge to closed-form kernel regression.** The
max gap between the actual net's GD trajectory and the linearized (NTK)
prediction shrinks with width:

| width $m$ | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|
| max \|net − linearized\| | 0.386 | 0.271 | 0.114 | **0.069** |

<p align="center"><img src="figures/nngp_convergence.png" width="360"><img src="figures/ntk_overlay.png" width="360"></p>

*Left: the output histogram tightening to the Gaussian NNGP as $m$ grows.
Right: a trained finite net (dots) tracking its analytic NTK-regression limit
(line).*

### 4. Parity and speed vs scikit-learn (`experiments/sklearn_parity.py`)

Fitting the *same* kernel at the *same* fixed hyperparameters, our NumPy
implementation reproduces scikit-learn's exact-GP posterior to floating-point
parity, at a small constant-factor time cost (both are $O(n^3)$; the ratio is
implementation overhead, not worse asymptotics):

| $n$ | max&#124;Δmean&#124; | max&#124;Δstd&#124; | ours (ms) | scikit-learn (ms) | ratio |
|---|---|---|---|---|---|
| 100 | 1.7e-10 | 1.7e-10 | 0.5 | 0.5 | 1.1× |
| 400 | 4.2e-11 | 1.2e-10 | 3.4 | 1.9 | 1.8× |
| 800 | 6.7e-11 | 7.8e-11 | 16.8 | 9.5 | 1.8× |

The point is the left two columns: the from-scratch math is correct to ~1e-10,
and the ~1.8× overhead is the honest price of readable NumPy over a tuned
library (timings: single core, best of 3).

Read that table as one run, in all six columns and not just the timing three.
The residues are the last bits of two different orderings of the same $O(n^3)$
arithmetic, so they belong to the BLAS as much as the seconds belong to the
machine: the digits above are the pinned environment on Apple Accelerate, and
another build will put them somewhere else in the same decade.
`logs/sklearn_parity.json` is whitelisted in `reproduce.sh` for exactly that
reason, and what the test suite holds this section to is the claim the section
makes: every residue below 1e-9, at both ends of the size range.

### 5. Heteroscedastic noise: a two-stage fit (`experiments/heteroscedastic.py`)

When the noise level varies with $x$, one global $\sigma^2$ can't win: the
band is too wide where data are clean and too narrow where they are noisy.
The two-stage remedy (Goldberg et al. 1998) fits a **second GP to the
log-noise**: take the signal GP's leave-one-out residuals (R&W §5.4.2), fit a
smooth GP to $\log r_i^2$, undo the $\log\chi^2_1$ bias
($\mathbb{E}[\log\chi^2_1]=-1.2704$), and refit with the per-point variances
$\sigma^2(x_i)$ on the diagonal (`fit(..., noise=...)`).

![heteroscedastic](figures/heteroscedastic.png)

The gain is calibration. On data whose noise grows left→right, nominal 95%
intervals should cover 95% *in every region*:

| | left (clean) 95% cover | right (noisy) 95% cover | test NLL |
|---|---|---|---|
| homoscedastic | 1.000 (over-covers) | 0.866 (under-covers) | 0.230 |
| heteroscedastic | 0.960 | 0.965 | **0.013** |

The single-noise fit splits the difference: too conservative on the left,
overconfident on the right; the two-stage fit tracks the true noise and is
well-calibrated across the domain (robust across seeds).

### 6. ARD: the model discovers which inputs matter (`experiments/ard.py`)

The isotropic RBF forces one lengthscale on every input axis. The **ARD**
kernel gives each axis its own $\ell_d$, and ML-II turns that into automatic
feature selection: the marginal likelihood gains nothing from covariance
structure along an irrelevant axis (it only pays the $\log|K|$ penalty), so the
optimizer drives that axis's lengthscale up until the kernel is flat along it.

Toy with two inputs where $y = \sin(2x_0) + 0.3x_0 + \varepsilon$ depends on
$x_0$ **only** ($x_1$ is pure noise). ML-II on an ARD-RBF from an isotropic
start ($\ell_0=\ell_1=1$):

| | relevant $x_0$ | noise $x_1$ |
|---|---|---|
| learned $\ell_d$ | 1.09 | **171** |
| relevance $1/\ell_d$ | 0.92 | **0.006** |

$x_1$'s lengthscale is driven **157× larger**, so $1/\ell_1 \approx 0$: the
prediction becomes invariant to $x_1$ (the three $x_1$-slices below coincide).
Decoupling the axes also raises the evidence: ARD log-marginal-likelihood
**77.2** vs the isotropic RBF's **13.8** on the same data, because one shared
lengthscale cannot be both short enough for $x_0$'s wiggle and long enough to
ignore $x_1$.

<p align="center"><img src="figures/ard_relevance.png" width="820"></p>

### 7. A 2D spatial GP: interpolation *and* honest uncertainty (`experiments/spatial2d.py`)

The GP story is clearest in 2D, where both the posterior mean and the posterior
**standard deviation** are surfaces you can look at. We sample a smooth two-bump
field on $[-3,3]^2$ at 140 scattered locations with noise sd $0.05$, fit an
isotropic RBF by ML-II, and predict on a dense grid:

| | value |
|---|---|
| held-out RMSE (field amplitude $\approx 1$) | **0.027** |
| latent 95% coverage on the grid | **0.973** |
| posterior sd, near data → gaps/edges | **0.019 → 0.113** |

The point is the third row (panel **c**): a GP does not just interpolate, it
reports *where it is guessing*: the standard deviation collapses at each
observation and swells in the gaps and past the domain edges, relaxing toward
the prior. That is the uncertainty a plain interpolator cannot give you.

<p align="center"><img src="figures/spatial2d.png" width="1000"></p>

### 8. When one lengthscale is not enough (`experiments/gibbs_kernel.py`)

Every kernel above is **stationary**: $k(x,x')$ depends only on $x-x'$, so one
lengthscale governs the whole input space. The **Gibbs (1997) kernel** relaxes
that: let $\ell(x)$ vary with the input, and

$$k(x,x') = \sigma_f^2 \sqrt{\frac{2\,\ell(x)\ell(x')}{\ell(x)^2+\ell(x')^2}}
\;\exp\!\Big(\frac{-(x-x')^2}{\ell(x)^2+\ell(x')^2}\Big)$$

is PSD for *any* positive $\ell(\cdot)$. The square-root prefactor is what buys
that: it damps the covariance between two points that disagree about the
lengthscale. With $\ell$ constant it equals 1 and the whole thing collapses to
the RBF exactly (tested). We take $\ell(x) = e^{a+bx}$, so the tilt $b$ is
learned by ML-II like any other hyperparameter.

The target is a **chirp**, $y=\sin(x^3)+\varepsilon$ on $[0,2.2]$: nearly flat
on the left, oscillating hard on the right, a ~20× spread of local lengthscale
inside one dataset. ML-II recovers exactly that ($n=60$):

| | learned lengthscale | log evidence |
|---|---|---|
| RBF (stationary) | $\ell = 0.183$, one number for the whole domain | 23.97 |
| **Gibbs** | $\ell(0)=1.55 \to \ell(2.2)=0.13$ (**11.8×** range) | **32.34** (**+8.4 nats**) |

**But does it predict better? Only when data is scarce**, and this is the
honest part. The evidence prefers Gibbs at every sample size, but a stationary
RBF is not helpless: it copes by picking the *short* lengthscale the rough
region demands ($0.18$, versus the $1.55$ the smooth region wants) and then
leaning on sheer data density to interpolate the smooth half anyway. That crutch
only exists while the data is dense:

| $n$ | evidence gap | smooth-region RMSE (Gibbs / RBF) | held-out NLL (Gibbs / RBF) |
|---|---|---|---|
| 40 | +5.5 nats | **0.105** / 0.128 | **−0.754** / −0.635 |
| 60 | +8.4 nats | **0.106** / 0.111 | **−0.786** / −0.744 |
| 90 | +10.8 nats | 0.092 / 0.093 | −0.906 / −0.891 |
| 140 | +11.3 nats | 0.110 / 0.112 | −0.868 / −0.848 |

So the claim is *not* "nonstationary kernels predict better". It is that a
stationary kernel pays for its wrong lengthscale **in the currency of data**,
and you only notice when data is what you are short of. At $n=90$ and $n=140$
the two smooth-region RMSEs are 0.001 and 0.003 apart; at $n=40$ they are 0.023
apart, and the Gibbs kernel cuts smooth-region RMSE by ~18%.

Scope, honestly: $\ell(x)=e^{a+bx}$ is *monotone*, which is the right shape for
a chirp and the wrong one for (say) a single localized bump. A richer $\ell(\cdot)$,
a second GP on $\log \ell$, as in Paciorek & Schervish (2004), is the natural
extension and is **not** implemented here. 1D input only.

<p align="center"><img src="figures/gibbs_kernel.png" width="1000"></p>

### 9. ML-II is non-convex: multi-start beats multimodal evidence (`experiments/multistart.py`)

Every result above sets the kernel by ML-II, maximizing the log marginal
likelihood over the hyperparameters. That objective is **not convex**, and in the
standard case it is genuinely **multimodal** (Rasmussen & Williams 2006, Fig.
5.5): a sparse, wiggly dataset admits two competing explanations, each a local
optimum of the evidence:

- **signal**: a short lengthscale with almost no observation noise (the function
  really wiggles), versus
- **noise**: a long, flat lengthscale with large noise (the wiggles are
  measurement error around a near-constant mean).

A single gradient ascent commits to whichever basin its initialization sits in.
On a 12-point set the two basins are decisively unequal, but a naive
long-lengthscale start lands in the *worse* one:

| fit | lengthscale $\ell$ | noise $\sigma^2$ | log evidence |
|---|---|---|---|
| signal-mode single start | 1.287 | ~0 | **−5.40** |
| noise-mode single start | 98.2 | 0.58 | −13.74 |
| **multi-start** (from the noise init) | 1.285 | ~0 | **−5.40** |

`gp.optimize.maximize_lml_multistart` runs Adam ML-II from several log-space
initializations, the model's own parameters plus draws sampled uniformly in a
log-space box (the same strategy as scikit-learn's `n_restarts_optimizer`), and
keeps the highest-evidence fit. Started in the noise basin, it still recovers the
signal optimum (+8.3 nats): the two short-$\ell$ rows are separate Adam runs
from different initializations, so they land 0.002 apart in $\ell$ and 0.0003
apart in log evidence rather than on identical parameters. With
`keep_init=True` restart 0 is the model's own parameters, so it can never
return worse evidence than the single fit it wraps. The right panel profiles
the evidence along the lengthscale (freezing $\ell$ on a grid via the
fixed-parameter mask and optimizing $\sigma_f^2, \sigma^2$ at each point): one
sharp peak at the signal lengthscale, a long flat plateau where the model has
given up and called everything noise.

<p align="center"><img src="figures/multistart.png" width="960"></p>

### 10. Random Fourier features: buying $O(nD^2)$ with Monte Carlo (`experiments/rff.py`)

Everything above is the *exact* GP, and every one of its costs is a cost of the
$n \times n$ Gram matrix. **Bochner's theorem** says a continuous stationary
kernel is positive definite exactly when it is the Fourier transform of a
finite non-negative measure; so, normalized, $k(x-x') = \sigma_f^2\,
\mathbb E_{w\sim p}[\cos(w\cdot(x-x'))]$ for the kernel's *spectral density*
$p(w)$, and for the RBF that density is exactly $\mathcal N(0, \ell^{-2}I)$
(short lengthscale $\Rightarrow$ wide band of frequencies). A kernel written
as an expectation can be estimated by Monte Carlo: draw $m = D/2$ frequencies,
pair a cosine with a sine at each,

$$z(x) = \sqrt{\sigma_f^2/m}\,\big[\cos(w_j\!\cdot\! x),\ \sin(w_j\!\cdot\! x)\big]_{j=1}^{m}, \qquad z(x)\cdot z(x') = \frac{\sigma_f^2}{m}\sum_j \cos\big(w_j\!\cdot\!(x-x')\big),$$

and the kernel becomes an explicit inner product in $\mathbb R^D$. The cos/sin
pairing rather than Rahimi & Recht's $\cos(w\cdot x + b)$ is a real choice:
both are unbiased, but paired has strictly lower variance for the RBF (proved
in [`theory/derivations.md`](theory/derivations.md) §8.2, and measured), and
$z(x)\cdot z(x) = \sigma_f^2$ holds **exactly** (per frequency, by
$\cos^2+\sin^2=1$), so the prior variance carries no Monte Carlo noise at all.

With the map fixed, the model is *not* an approximate GP: it is the exact GP of
the finite-rank kernel $k_D(x,x') = z(x)\cdot z(x')$, done in weight space at
$O(nD^2 + D^3)$ instead of function space at $O(n^3)$. `RFFRegressor` and
`GPRegressor(RFFMap(...))` are checked to agree to $10^{-8}$, which pins the
*only* error source to $k_D \approx k$.

**The rate.** Monte Carlo, so $D^{-1/2}$, with no dependence on input
dimension. Four times the features buys twice the accuracy:

| $D$ | max $\lvert k_D - k\rvert$ (median of 9 draws) | max $\lvert \mu_D - \mu_{\text{exact}}\rvert$ | max $\lvert s_D - s_{\text{exact}}\rvert$ |
|---|---|---|---|
| 16 | 0.472 | 0.034 &nbsp;*(worst draw 0.93)* | 0.018 |
| 64 | 0.239 | 0.022 | 0.010 |
| 256 | 0.125 | 0.021 | 0.006 |
| 1024 | 0.076 | 0.0095 | 0.0026 |
| 4096 | 0.035 | 0.0060 | 0.0016 |

(posterior columns at $n=800$, same hyperparameters both sides, against a
posterior mean spanning $\pm 1.52$.) 256× the features bought **13.5×** the
kernel accuracy where the rate predicts 16×. That exchange rate is the honest
summary of the method: RFF is a tool for making $n$ large, not for making error
small, and at $D=16$ the *spread over draws* reaches 0.93, i.e. a bad draw of
eight frequencies is simply a bad model.

**The payoff.** Cubic versus linear in $n$, so the curves cross and then
separate (fit + predict, same machine, $D = 512$):

| $n$ | exact GP | RFF, $D=512$ | speedup | max mean error |
|---|---|---|---|---|
| 500 | 0.006 s | 0.008 s | 0.8× | 2.2e−2 |
| 1000 | 0.026 s | 0.010 s | 2.7× | 8.8e−3 |
| 2000 | 0.160 s | 0.013 s | 12× | 9.0e−3 |
| 4000 | 1.19 s | 0.020 s | 59× | 9.2e−3 |
| 8000 | 8.36 s | 0.033 s | **252×** | 4.4e−3 |

**What breaks: variance starvation.** A rank-$D$ model has $D$ degrees of
freedom in total. Once $n \gg D$ the data pins essentially all of them and the
posterior variance collapses where an exact GP correctly widens. With
$n = 3000$ and a gap in $\lvert x\rvert < 1.2$, the exact posterior sd at the
gap centre is **0.97**, and RFF loses roughly half of it at $D = 64$
(Wang et al. 2018):

| | sd at the gap centre, median of 9 feature draws | range over the draws | max mean error *in the gap* | …*where the data are* |
|---|---|---|---|---|
| exact GP | 0.97 | - | - | - |
| $D = 2048$ | 0.954 &nbsp;(0.99×) | [0.922, 0.960] | 0.129 | 0.006 |
| $D = 64$ | 0.505 &nbsp;(0.52×) | **[0.088, 0.635]** | 0.527 | 0.009 |

Two things in that table are corrections to what this section used to claim,
both found by re-measuring it against a second approximation:

- **The error bar.** This section previously reported $D = 64$ giving **0.088**,
  a tenth of the honest uncertainty. That is a real fit, but it is
  `default_rng(0)`, and across nine draws of the feature map it is the *worst*
  of the nine, against a median of 0.505. At $D = 64$ the frequencies are few
  enough that which ones come up matters more than $D$ does: the spread runs
  7×, while at $D = 2048$ the same nine draws span only 0.922–0.960. The
  qualitative claim survives and the digits did not: even the best draw is 34%
  below exact, and no draw is close.
- **The mean.** This section previously said "the mean is still fine there".
  It is not: split by region, the median $D = 64$ draw is off by **0.527** in
  the gap and 0.009 where the data are, a 56× difference against a posterior
  mean spanning $\pm1.5$. The whole-domain max in the table above hid it,
  because 70% of the domain has data in it. Even $D = 2048$, whose error bar is
  99% of the honest one, is 22× worse in the gap than on the data. What fails
  in the gap is the *posterior*, not just its second moment.

Raising $D$ is the only fix within RFF. §11 keeps the kernel and approximates
the posterior instead, and §13 spends the same rank budget both ways in the
same gap.

<p align="center"><img src="figures/rff.png" width="960"></p>

One consequence worth stating plainly: `RFFMap` exposes no gradients, so ML-II
cannot be run through it as written: the frequencies are drawn *from* a
density that depends on $\ell$. Fit the exact GP's hyperparameters first (on a
subset if $n$ is large), then build the map at those values.

### 11. How many inducing points, and where they end up (`experiments/sparse.py`)

§10 replaced the *kernel* with a randomized finite-rank surrogate. The other
route keeps the model exactly and approximates the *posterior*: summarize $f$
through $M$ inducing variables $u = f(Z)$ at locations $Z$ you choose
(Titsias 2009; derived in [`theory/derivations.md`](theory/derivations.md) §9,
implemented in [`gp/sparse.py`](gp/sparse.py)). Augmenting the model with $u$
changes nothing (it is the same GP evaluated at $M$ more inputs), so with the
variational $q(u)$ collapsed to its optimum, the log evidence acquires a lower
bound

$$F = \log \mathcal N(y \mid 0,\, Q_{ff} + \sigma^2 I) - \tfrac{1}{2\sigma^2}\operatorname{tr}(K_{ff} - Q_{ff}), \qquad Q_{ff} = K_{fu}K_{uu}^{-1}K_{uf}.$$

The first term is the older DTC approximation; the trace term is the penalty
for an inducing set that fails to explain $f$, and it is what makes $F$ a
*bound*. That is not decoration: the DTC term alone measures **above** the exact
evidence (296.28 against 292.91 at $M = 16$, $n = 400$; a test, not a remark),
so dropping the trace does not give a looser bound, it gives something that is
not a bound at all.

Two questions follow. How large must $M$ be? And is optimizing $Z$ worth it,
which the bound licenses, because $Z$ are variational parameters rather than
model parameters, so more of them cannot overfit the way a free hyperparameter
would. The target is deliberately two-scale, $\sin(1.1x) + 0.6\sin(5x)$ for
$x > 0$ with $n = 800$ split 50/50 across $x = 0$, so one half of the domain is
5× harder than the other. The exact GP's own ML-II fit ($\ell = 0.4563$,
$\sigma^2 = 0.0093$ against a true $0.01$) gives log evidence **660.925**, and
every row below is a gap measured *below* that ceiling.

| $M$ | opt. $Z$: gap | mean err | sd err | frozen $Z$: gap | mean err | sd err |
|---|---|---|---|---|---|---|
| 2 | 1242.77 | 1.230 | 0.154 | 1573.45 | 1.555 | 0.031 |
| 4 | 901.41 | 0.660 | 0.133 | 928.14 | 0.766 | 0.118 |
| 8 | 868.16 | 0.647 | 0.065 | 872.10 | 0.621 | 0.033 |
| 12 | 269.23 | 0.134 | 0.127 | 849.22 | 0.611 | 0.077 |
| 16 | 79.37 | 0.088 | 0.087 | 187.61 | 0.212 | 0.073 |
| 24 | **1.39** | 0.017 | 0.010 | 4.25 | 0.021 | 0.016 |
| 32 | 0.00 | 0.0001 | 0.0000 | 0.11 | 0.0019 | 0.0017 |
| 64 | 1.6e−06 | 0.0000 | 0.0000 | 4.0e−06 | 0.0000 | 0.0000 |

The gap is monotone in $M$ and never negative in either arm: the bound
behaving as derived. Optimizing $Z$ is worth **1.3–2× in inducing points**
(optimized $M{=}8$ matches frozen $M{=}12$, optimized 32 matches frozen 48) for
4% more wall clock: 1.20 s against 1.15 s per fit, 400 Adam steps each. And the
transferable answer to "how large must $M$ be" is not a count but a spacing:
what matters is how finely $Z$ sample the *kernel*, and the gap collapses at
about **0.7 fitted lengthscales** between neighbours ($M{=}24$: 0.76 $\ell$,
gap 1.4 nats; $M{=}32$: 0.61 $\ell$, gap 0.00).

**Two things this experiment was written to show, and did not.**

- **Posterior error is not monotone in $M$**, in either arm. The optimized
  arm's sd error rises at $M = 12$ and again at 64; the frozen arm's at 4 and
  12. Nothing is broken: each $M$ is a *separate* joint ML-II fit, so the
  quantity that is monotone is the bound, which brackets one fixed number from
  below at every $M$. The posterior that fit implies carries no such guarantee,
  and the table is the reminder that "the bound converged" and "the posterior
  converged" are different claims.
- **The inducing points do not cluster where the function is hard.** Against a
  5× frequency ratio, the $M = 64$ optimum puts 36 of 64 (56%) in the fast half
  at a median spacing 1.15× denser: real, and far too weak to be the story. A
  control settles it: redraw the data 3:1 toward the *slow* half, leaving the
  function alone (the exact GP still fits $\ell = 0.4083$), and the sign
  reverses: 25 of 64 (39%) in the fast half, 1.71× denser where the **data**
  are. Density outweighs difficulty.

The natural explanation for that second one is wrong, and finite differences
say so. The tempting story is that $Z$ chase data because the trace penalty is a
sum of conditional variances at the *training inputs* and never looks at $y$.
But split $\partial F/\partial Z$ into its two terms at the quantile init and
the $y$-blind trace contributes 92.37 against the $y$-aware DTC term's 419.95,
the two summing to the analytic gradient to 1.1e−06, which is the check that
the split is real. Most of the force moving $Z$ is the part that *is* looking at
the data. The hypothesis this measurement was written to confirm is the one it
refuted.

<p align="center"><img src="figures/sparse.png" width="900"></p>

### 12. FITC: one flag, and a different way to fail (`experiments/fitc.py`)

FITC (Snelson & Ghahramani 2006) differs from the bound above in exactly one
move. Where VFE *penalizes* the shortfall $K_{ff} - Q_{ff}$ with a trace, FITC
*absorbs* its diagonal into the likelihood, giving every training point its own
extra noise $\Lambda_{ii} = k_{ii} - q_{ii}$. So both are one implementation
over a general observation diagonal $D$ ($\sigma^2 I$ for VFE,
$\Lambda + \sigma^2 I$ for FITC), sharing the factorization, the predictive
equations and the gradient contraction, with only the noise block branching.
`SGPR(..., method="fitc")` is the whole difference. Both are finite-difference
checked over 7 kernels in 1D and 2D, and at $Z = X$ both reproduce
`GPRegressor.lml_and_grad` while their $Z$-gradients vanish.

The consequence is that FITC's extra noise is heteroscedastic and, crucially,
*free*: wherever the inducing set explains $f$ badly, $\Lambda_{ii}$ absorbs the
misfit and $\sigma^2$ does not have to. On a clumped design (six clusters of 25,
true $\sigma^2 = 0.09$, five replicates per cell; the exact GP's own ML-II lands
at $0.0918 \pm 0.0093$ with coverage 0.959 and NLPD 0.266):

| $M$ | | fitted $\sigma^2$ | $\operatorname{tr}(K_{ff}-Q_{ff})$ | sd/exact | 95% cov. | NLPD |
|---|---|---|---|---|---|---|
| 6 | VFE | 0.1091 ± 0.0109 | 0.450 | 1.076 | 0.960 | 0.325 |
| 6 | FITC | 0.0522 ± 0.0283 | 8.712 | 1.033 | 0.920 | 0.529 |
| 10 | VFE | 0.1004 ± 0.0097 | 0.434 | 1.043 | 0.959 | 0.290 |
| 10 | FITC | 0.0457 ± 0.0141 | 8.022 | 0.984 | 0.909 | 0.366 |
| 20 | VFE | **0.0918** ± 0.0093 | 0.008 | 1.000 | 0.959 | 0.266 |
| 20 | FITC | 0.0279 ± 0.0184 | 10.446 | 0.956 | 0.880 | 0.611 |
| 40 | VFE | 0.0918 ± 0.0093 | 0.000 | 1.000 | 0.959 | 0.266 |
| 40 | FITC | 0.0567 ± 0.0157 | 5.481 | 0.968 | 0.933 | 0.314 |

VFE at $M = 20$ recovers the exact GP's ML-II noise to four decimals and drives
its shortfall to zero. FITC's shortfall *rises* with $M$ (8.7, 10.4, still 5.5
at $M = 40$) because nothing charges it for the shortfall; $\Lambda$ pays. What
that costs is calibration: at $M = 20$, held-out coverage 0.880 against a
nominal 0.95, and NLPD 0.611 against the exact GP's 0.266.

**Two results here were not the expected ones.**

- **"FITC drives the noise toward zero" is a tail, not the typical fit.** The
  cell means are a 1.6–3.2× underestimate: a bias, not a collapse. The
  collapse is real but lives in individual fits: 2 of 20 clumped fits land below
  a fifth of the truth (worst **0.00129**, 1.4% of $\sigma^2$), and 0 of 20 on
  the uniform control. Quoting the mean alone would hide the failure mode;
  quoting the worst case alone would overstate how often it happens.
- **The sign of the variance error depends on where you measure it.** At
  $M = 20$ clumped, FITC's predictive sd is 0.956× exact on held-out *data* and
  1.215× exact on a uniform grid over the same domain: too narrow where the
  data are, too wide between them. That is precisely what a per-point noise term
  should do, and it means "FITC is overconfident" is not a well-defined number
  without saying where.

**The counterweight, because the uniform control is not a FITC-only story:**
VFE's own bias runs the other way and is larger at small $M$. On the uniform
design at $M = 6$ it fits $\sigma^2 = 0.174$ (1.9× the truth) with a
predictive sd 1.37× exact. VFE cannot hide unexplained signal in $\Lambda$, so
it books it as noise. Being too conservative is the safe method's failure mode,
and the trace penalty is what buys it back as $M$ grows (0.750 → 0.004).

One last practical difference: FITC's objective is **not a bound in either
direction** (253 nats below the exact evidence at $M = 16$ and 1.1 nats above
it at $M = 32$, both tested), so unlike $F$ it cannot be read as a certificate
of how much evidence the approximation gave up.

<p align="center"><img src="figures/fitc.png" width="900"></p>

### 13. Two ways to spend a rank budget (`experiments/rff_vs_sparse.py`)

§10 and §11 are two routes to the same $O(nR^2)$: RFF approximates the kernel,
SGPR approximates the posterior. They differ in **where the rank goes**: RFF
picks $R$ global sinusoids from the spectral density before seeing the data;
SGPR picks $R$ local basis functions $k(\cdot, z_m)$ sited on the input space.
So put them in the same gap and see which spends the budget better.

The setup is *imported* from `rff.py` rather than restated: same target, same
$n = 3000$, same gap in $\lvert x\rvert < 1.2$, same kernel hyperparameters in
every arm, 5 datasets × 9 feature draws. **$Z$ is
never optimized**: it is placed at the data quantiles and left alone, so nothing
below is a tuned method beating an untuned one.

**Posterior sd at the gap centre** (exact GP: **0.9655**):

| rank $R$ | RFF, median [min, max] | SGPR, quantile $Z$ | SGPR, blind grid $Z$ |
|---|---|---|---|
| 16 | 0.072 &nbsp;[0.011, 0.232] | 0.998 | 0.840 |
| 32 | 0.100 &nbsp;[0.061, 0.529] | 0.969 | 0.965 |
| 64 | 0.504 &nbsp;[0.086, 0.637] | **0.9656** | 0.9655 |
| 256 | 0.765 &nbsp;[0.608, 0.952] | 0.9655 | 0.9655 |
| 2048 | 0.954 &nbsp;[0.919, 0.962] | 0.9655 | 0.9655 |

**Matched rank is not matched cost, and the two disagree.** Per unit of rank
RFF is *cheaper* (2.4× at $R = 2048$, up to 25× at small $R$) because SGPR
pays $nM$ kernel evaluations and two triangular solves where RFF pays one
matrix product. Judge instead by the cost to reach a fixed accuracy, and
require accuracy in **both moments**: the error bar within 5% of exact *and*
the posterior mean within 5% of the signal's span everywhere.

| | error bar only | mean only | both | cost |
|---|---|---|---|---|
| RFF | $R = 1024$ | never | **never** | - |
| SGPR, quantile $Z$ | $R = 4$ | $R = 32$ | **$R = 32$** | 0.0043 s = 0.9% of the exact GP |

RFF never gets there at any rank in the sweep: its in-gap mean error is still
0.201 at $R = 2048$, having fallen only 3.1× over a 32× rank increase, while
its error outside the gap is 0.006. Both halves of the criterion are load-
bearing, and the reason is in the SGPR row: at $R = 4$ SGPR reports the gap sd
as 1.0000, inside 5% of exact, but only because $Q_{**}\approx 0$ there, so it
has returned the *prior*. It is right about the error bar the way a model that
knows nothing is right, and its mean is off by 1.35. Scoring the error bar
alone would reward whichever method degrades toward the prior fastest.

**The counterweight: this is a result about placement, not about inducing
points.** Swap the data quantiles for a blind uniform grid over the domain and
SGPR loses the error bar too: sd **0.371** at $M = 12$ against the exact
0.9655, a 2.6× overconfidence, with a worst deficit of $-0.66$ across the grid.
The mechanism is in the decomposition
$\mathrm{var}(x_*) = [k_{**} - Q_{**}] + [K_{*u}\Sigma^{-1}K_{u*}]$ (§9.8): the
first bracket is a *margin* that only exists where $x_*$ is far from every $z$.
A grid puts an inducing point at $x = 0.364$, inside the empty region, which
spends the margin (0.093 there against 0.999 for quantile $Z$) and hands the
band to a $q(u)$ that the data *outside* the gap has over-determined.

| $Z$ rule | nearest $z$ | margin $k_{**}-Q_{**}$ | $K_{*u}\Sigma^{-1}K_{u*}$ | sd |
|---|---|---|---|---|
| data quantiles | $-1.424$ | 0.9991 | 0.0000 | 0.9996 |
| blind uniform grid | $+0.364$ | 0.0931 | 0.0446 | 0.3710 |

RFF is still worse than the blind grid at every matched rank, which is the
honest bound on how far this reaches. The usable summary: a placement rule that
follows the *data* (quantiles, or a random subset of $X$) keeps the error bar
for free, and one that follows the *domain* does not.

<p align="center"><img src="figures/rff_vs_sparse.png" width="960"></p>

### 14. What it all costs, measured (`experiments/cost_scaling.py`)

Every section above quoted a complexity ($O(n^3)$ and $O(n^2)$ for the exact
GP, $O(nM^2)$ and $O(nM)$ for SGPR), and none of them measured one. This does:
wall clock, peak memory, and the exponents they actually scale at, one
subprocess per cell (peak RSS is a high-water mark and cannot be reset in
process). Memory is reported twice on purpose. **NumPy bytes** is the peak of
what NumPy requested, which reproduces bit-for-bit on a given environment
(and counts every float at exactly 8 bytes on any of them); **RSS** is what the OS
backed, which is what decides whether a fit runs at all.

| $n$ | exact: s | exact: RSS | exact: NumPy | SGPR $M{=}64$: s | SGPR: RSS | speed-up |
|---|---|---|---|---|---|---|
| 1000 | 0.012 | 32 MB | 24 MB | 0.0027 | 5.8 MB | 4.6× |
| 4000 | 0.363 | 407 MB | 384 MB | 0.0087 | 14.5 MB | 42× |
| 8000 | 1.603 | 1.58 GB | 1.54 GB | 0.0167 | 25.2 MB | 96× |
| 16000 | 13.81 | 5.20 GB | - | 0.0342 | 45.8 MB | **404×** |
| 128000 | - | - | - | 0.351 | 338 MB | - |

**The exponents, and why two of them miss.** Fitted over the tail
($n \ge 2000$): exact time $n^{2.64}$ against a theoretical 3, exact memory
$n^{1.87}$ against 2, and NumPy bytes exactly $n^{2.00}$. SGPR gives
$n^{1.04}$ and $n^{0.99}$. The two that miss are not rounding, and the script
prints what is behind them rather than asserting constants:

- The *time* exponent is still climbing. The local exponent between
  consecutive sizes runs 1.66, 2.04, 2.85, 2.14, 3.11: the sweep only reaches
  the asymptotic regime at the top, because the $O(n^2)$ kernel evaluation is
  still 22% of the fit at $n = 8000$. Cholesky does not overtake it until
  $n = 4000$.
- The *RSS* exponent misses because RSS counts touched pages rather than
  requested bytes, and, it turns out, misses by a different amount every time.

**The RSS column does not reproduce, and that is worth more than the column
was.** Re-running this script five times on one idle machine put the $n=16000$
peak at 4.15, 4.46, 5.20, 5.46 and 5.89 GB, a **42% spread**, with the
fitted exponent landing anywhere in $[1.75, 1.92]$ and the resident/requested
ratio at $n = 8000$ running 0.93 to 1.03. Every NumPy-bytes figure was
bit-identical across all five. That is the allocator and the page cache, not the algorithm:
RSS is a high-water mark over pages the process has *touched*, and which pages
those are depends on what the process did before. So the table above is one
run, its RSS numbers are labelled as one run's, and anything extrapolated is
now fitted on the deterministic column instead. Found by re-running the suite,
not by reading it.

**The peak is three copies of the Gram matrix, exactly, and the Cholesky owns
two of them.** Traced at $n = 2400$: `sqdist` alone 2.00 × $8n^2$,
`kernel(X, X)` 2.00, `np.linalg.cholesky` given $K$ 2.00 (its private working
copy plus its output), and a whole `fit` 3.00: $K$ alive while LAPACK
factorizes a copy of it. The obvious economy, adding the noise diagonal in
place instead of building an $n \times n$ matrix to hold $n$ numbers, was tried
and **is not in the code**: the traced NumPy peak is *identical* with and
without it, because that allocation reaches 3 copies at its own moment too.
(The two peak-RSS readings were 1578.2 and 1578.5 MB. That pair is not the
evidence: a 0.3 MB gap sits far inside the run-to-run spread above and could
not have resolved a real change either way. The deterministic column is what
settles it.) Getting below 3 needs an in-place Cholesky, which NumPy does not
expose.

**The wall.** The largest exact fit run here is $n = 16000$: 13.8 s and, on
that run, 5.20 GB resident. Everything past it is extrapolation and is labelled
as such, but extrapolated from **what NumPy requests**, not from what the OS
backed, precisely because of the paragraph above. The requested law is not
fitted so much as confirmed: $24.1 \, n^{2.00}$ bytes at $r^2 = 1.0000$, which
is $3 \times 8n^2$: three copies of the Gram matrix, the constant the
paragraph above traces. It reaches this machine's 17.2 GB at
$n \approx 26{,}800$ and would want 240 GB at $n = 10^5$. That is the real end
of the exact GP: not a gradual slowdown but a fit that does not start.

One qualification on that constant, and CI is what found it. **The exponent is
portable; the 3 is not.** On the pinned NumPy 2.5.0 the traced peak is 3.00
copies; on the 2.0.2 that CI resolves for Python 3.9 it is **2.03**, because
there the Cholesky's working copy is taken somewhere `tracemalloc` cannot see.
Both builds give exactly $n^2$ and a whole number of copies, so the wall is
$16n^2$ rather than $24n^2$ there and arrives a factor of $\sqrt{3/2}$ later.
`cost_scaling.py` fits the prefactor rather than assuming it, so it reports
whichever is true where it runs; the test asserts the $n^2$ law and a copy
count in $\{2, 3\}$, which is what actually holds in both. "Deterministic"
turned out to mean *across runs of one environment*, not across environments,
which is still far better than RSS, and is worth stating precisely rather than
leaving as a word.

**The crossover, in the other direction.** SGPR at $M = 64$ is *dearer* than
the exact GP below $n \approx 170$: it still touches all $n$ points and then
does $M \times M$ algebra the exact fit does not.

**In $M$, the theory is barely visible.** At $n = 16000$ the measured time
exponent in $M$ is 0.55, not 2, because the $O(nM^2)$ Gram product is 13% of
the fit at $M = 64$ and does not overtake the $O(nM)$ kernel evaluation until
$M = 1024$. In the range anyone uses, SGPR is bandwidth-bound on evaluating
$k(Z, X)$, not flop-bound on the algebra the complexity is named after.

And what the speed-up cost, on the same data: at $M = 64$ the bound is within
$2.9 \times 10^{-5}$ nats of the exact log evidence at $n = 16000$, with
posterior sd error $3 \times 10^{-6}$. That is a fact about a smooth 1D target
with one lengthscale; §13 is the setting where the same $M$ is not nearly
enough, and it is the one to read this table against.

<p align="center"><img src="figures/cost_scaling.png" width="960"></p>

**One bug fell out of this.** `np.linalg.solve(L, B)` is not a triangular
solve. NumPy exposes no triangular solver, so handing it a Cholesky factor runs
a general LU with partial pivoting first ($\frac{2}{3}n^3$ flops, twice the
Cholesky that produced the factor) to get what substitution gets in $n^2$.
`fit` did it twice and `predict` once, so the exact GP spent about four
Choleskys re-factorizing a matrix it had already factorized. `gp/linalg.py`
now does blocked forward and back substitution (all GEMM except a $64 \times 64$
block solve per block row), agreeing with the LU path to 3.6e-16:

| | $n=2000$ | $n=4000$ | $n=8000$ | $n=16000$ |
|---|---|---|---|---|
| before | 0.160 s | 1.218 s | 7.698 s | 57.87 s |
| after | 0.054 s | 0.307 s | 1.527 s | 12.27 s |

The same fix in `gp/sparse.py` and `gp/rff.py` is worth a third at the top of
the rank sweep (SGPR $M = 1024$: 0.603 s → 0.393 s; RFF $D = 2048$: 0.670 s →
0.477 s) and nothing at $M = 64$, since there the factor is small. Every
number elsewhere in this README is unchanged: the suite, including the
scikit-learn parity oracle at 1e-8, passes untouched.

### 15. The same questions one dimension up (`experiments/sparse2d.py`)

The limitation this closes was written into §11's own entry in the list below:
every sparse measurement here was 1D, "put $Z$ at the data quantiles" is a rule
that only exists on a line, and the density-over-difficulty result was named as
exactly the kind of finding that need not survive a change of dimension. So:
$d = 2$, where the exact GP still runs and everything is still scored against the
real posterior. The target is §11's with one extra slow axis,
$\sin(1.1x_1) + \sin(1.1x_2) + 0.6\sin(5x_1)[x_1 > 0]$, so the hard half-plane is
the same object it was and the second axis adds dimension without adding
structure. $n = 1600$.

**The first thing that happens is that ML-II goes to the wrong optimum.**
Carrying §11's initialization over unchanged, the ordinary act of reusing a
script that works, lands the exact fit **1222 nats** below where every other
start lands:

| init $(s^2, \ell, \sigma^2)$ | fitted $s^2$ | $\ell$ | $\sigma^2$ | log evidence |
|---|---|---|---|---|
| (0.5, **2.0**, 0.3), §11's | 1.7607 | 1.8073 | 0.09499 | **−482.45** |
| (0.5, 0.5, 0.3) | 0.7535 | 0.5349 | 0.01021 | **739.71** |
| (1.0, 0.3, 0.05) | 0.7535 | 0.5349 | 0.01021 | 739.71 |
| (1.0, 1.0, 0.01) | 0.7535 | 0.5349 | 0.01021 | 739.71 |

The bad optimum fits $\sigma^2 = 0.095$ against a true noise variance of
**0.010**: it gives up on the fast component and calls it noise. §9 already
documents ML-II multimodality on a 1D problem; this is the same failure met by
accident rather than by construction, which is how it will be met in practice.
Every gap below is measured against the *best* start, 739.708.

**What replaces the quantiles.** Three frozen rules and one optimized arm, gap
to the exact log evidence in nats:

| $M$ | frozen: random subset | frozen: k-means | frozen: grid | optimized $Z$ |
|---|---|---|---|---|
| 16 | 1666.14 | 1367.86 | 1435.63 | 1324.24 |
| 32 | 1273.36 | 1241.96 | 1306.51 | 1230.32 |
| 64 | 1225.68 | 1224.16 | 1225.90 | 1222.26 |
| 128 | 1222.19 | 1171.38 | 1222.22 | **615.15** |
| 256 | 481.23 | **176.67** | 382.85 | **54.03** |

**k-means is the right 2D replacement**: 2.2× better than a uniform grid and
2.7× better than a random data subset at $M = 256$. (It is written from scratch
in the experiment, Lloyd with k-means++ seeding and 10 restarts; scikit-learn is
this repo's *test* oracle, not a dependency, so the tests compare the two on
inertia.)

**The flat column at ~1222 is the same basin, seen from the sparse side.** At
$M \le 64$ every arm's gap sits at the basin separation itself, because the
sparse model has the same choice of optimum and too few inducing points to
represent the short lengthscale, so it takes the smooth one. Reading those rows
as "a coarser approximation" would be wrong: they are fitting a different
function. **Optimizing $Z$ is what escapes first**: at $M = 128$ it reaches 615
while two of the three frozen placements are still stuck at 1222 and the third,
k-means, has only reached 1171. In 1D optimizing $Z$ was worth 1.3–2× in
inducing points; here it is worth the difference between resolving the signal
and calling it noise.

**The density-over-difficulty result cannot be settled here, and finding out why
is the more useful answer.** The raw numbers look like a clean reproduction:
the 3:1 skew toward the slow half moves the share of $Z$ in the fast half from
0.500 to 0.398 at $M = 256$, a shift of **−0.102** against 1D's −0.172, same
sign and 59% of the size. But the two arms are not fitting the same function.
The skewed arm leaves only 400 points in the fast half, and its *sparse* model
never escapes the long-lengthscale basin at any $M$ run here: it reads
$\ell = 1.950$ at $M = 128$ and again at $M = 256$, against its own exact GP's
$\ell = 0.5435$. That 1.950 is not a coincidence: it is, to four figures, the
skewed data's *own* smooth optimum (the control's exact GP has the same two
basins, at $\ell = 1.9495$ and $\ell = 0.5435$, 768 nats apart, and now two of
the four starts fall into the bad one rather than one). The uniform arm escapes
at $M = 128$ ($\ell = 0.615$). So the
comparison is between a model that has resolved the hard half and one that has
decided there isn't one, and a difference in where $Z$ sit does not mean what it
meant in 1D. The only $M$ where both arms are out of the basin is $M = 4$, where
both read 0.500 and the bound is 2400 nats adrift.

**What the control does establish is stronger than what it was built to test.**
In 1D, thinning the hard half 3:1 left both arms fitting the same function and
moved the inducing points. At $d = 2$ the same thinning stops the sparse model
from resolving the hard half *at all*, at every $M$ up to 256: density does not
merely outweigh difficulty in the placement of $Z$, it decides whether the model
represents the difficulty in the first place. That is a claim about this target
and this budget, not a general law, and the honest summary is that §11's
question changes character on the way up rather than answering yes or no.

**And the number §11 offered as transferable does transfer.** It proposed $Z$
spacing of about 0.7 fitted lengthscales as the portable form of the result. In
2D, measured as median nearest-neighbour distance among $Z$ over the fitted
$\ell$, the escaped cells read **1.02** at $M = 128$ and **0.74** at $M = 256$
(frozen k-means: 0.81 and 0.64). The smaller-$M$ rows read 0.48–3.65 and are not
comparable, because their $\ell$ is the smooth basin's.

**What does not transfer is the budget.** §11 reached a 1.4-nat gap at $M = 24$
and 1.6e−06 at $M = 64$. The same target with one more dimension and twice the
data needs $M = 256$ to reach 54 nats, 39× looser than 1D managed at $M = 24$,
and seven orders of magnitude looser than 1D's $M = 64$ row, at four times the
inducing points. The curse of dimensionality lands on $M$, and the
inducing-point budget is where a practitioner will feel it first.

Honest scope: one seed, one target, and $d = 2$. Two dimensions is enough to
break the quantile rule and to show which conclusions are about dimension rather
than about a line, but "survives at $d = 2$" is not "survives at $d = 20$", and
nothing here tests the latter.

<p align="center"><img src="figures/sparse2d.png" width="960"></p>

### 16. A likelihood that is not Gaussian (`experiments/laplace.py`)

Every section above this one assumes $y = f(x) + \varepsilon$ with Gaussian
$\varepsilon$, and that assumption is not a convenience: it is the reason
§1's conditioning formula gives an exact posterior at all. The Limitations
section has named the obvious next gap since v1.0: binary labels, counts,
anything whose observation model is not a normal density. Then the posterior

$$p(f \mid y) \propto p(y\mid f)\, \mathcal{N}(f \mid 0, K)$$

is not Gaussian and $p(y)$ is an $n$-dimensional integral. `gp/laplace.py`
implements the standard answer (fit the Gaussian that matches the posterior's
mode and the curvature there), and this section measures how wrong it is.

The derivation is in [`theory/derivations.md` §10](theory/derivations.md): the
mode equation $\hat f = K \nabla \log p(y \mid \hat f)$, the Woodbury
rearrangement that lets the Newton step factorize
$B = I + W^{1/2} K W^{1/2}$ instead of $K$ (whose conditioning is unbounded and
which §14 already caught this repo mishandling once), the evidence
$\log \hat Z = \Psi(\hat f) - \tfrac12 \log |B|$, and the predictive equations.

<p align="center"><img src="figures/laplace.png" width="1000"></p>

**The control comes first: with a Gaussian likelihood, Laplace is exact.** The
posterior is Gaussian, the mode is its mean, $W = \sigma^{-2}$ is constant, and
the log-determinant completes the exact log marginal likelihood. So `LaplaceGP`
must reproduce `GPRegressor`, through entirely separate code, and it does:

| | predictive mean | predictive variance | $\log p(y)$ | Newton iterations |
|---|---|---|---|---|
| max abs. difference | < 1e-13 | < 1e-13 | < 1e-13 | 2 |

Two iterations because $\Psi$ is exactly quadratic there, so Newton is exact in
one and the second one detects it. This is the same discipline as §11's
$Z = X$ check: prove the algebra against a known answer before measuring
anything approximate.

**Then the approximation, against an oracle that shares none of its
assumptions.** The exact evidence is available by importance sampling *from the
prior*: draw $f \sim \mathcal{N}(0,K)$, weight by $\prod_i p(y_i \mid f_i)$,
average. For a Bernoulli likelihood those weights are bounded by 1, so the
estimator of $p(y)$ is unbiased with finite variance by construction; nothing
about the posterior's shape is assumed. §10's annealed-importance-sampling study
is the reason it is run at five seeds with the spread reported next to every
number it judges: an ESS read a perfect 1.000 there on an answer that was wrong.

| $s^2$ | 0.25 | 1 | 4 | 16 | 64 |
|---|---|---|---|---|---|
| $\log \hat Z - \log Z$ (nats) | −0.0069 | −0.0330 | −0.0770 | −0.1295 | **−0.1728** |
| oracle's own sd | 0.0020 | 0.0034 | 0.0037 | 0.0037 | 0.0054 |
| $\max_x \lvert \Delta p \rvert$ | 0.0012 | 0.0106 | 0.0347 | 0.0862 | **0.1675** |
| latent sd, Laplace / exact | 0.997 | 0.985 | 0.967 | 0.945 | **0.929** |
| oracle ESS fraction | 0.27 | 0.10 | 0.052 | 0.037 | 0.028 |

**The error is one-signed and it is set by the prior, not by the data.** The
evidence is *always* underestimated and the latent posterior is *always* too
narrow, at every amplitude tried and at $n=1$ against exact quadrature
(`tests/test_laplace.py` asserts both directions rather than printing them).
Both grow with $s^2$: a bigger prior variance lets the latent run out into the
region where $\log \sigma$ is linear rather than quadratic, and a Gaussian
fitted at the mode is a poor description of a posterior with tails that heavy.
Over a 256× range in $s^2$ the evidence error grows 25× and the worst
probability error 142×.

**And $n$ barely moves it, which was not the expectation.** Bernstein–von Mises
says the posterior concentrates and becomes Gaussian as data accumulates, so
the approximation should improve. At fixed $s^2=4$:

| $n$ | 4 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| $\log \hat Z - \log Z$ | −0.087 | −0.092 | −0.102 | −0.128 | −0.122 |
| oracle's own sd | 0.0022 | 0.0023 | 0.0046 | 0.0113 | 0.0266 |
| $\max_x \lvert \Delta p \rvert$ | 0.031 | 0.035 | 0.035 | 0.031 | 0.025 |
| oracle ESS fraction | 0.270 | 0.112 | 0.019 | 0.0053 | 0.0016 |

The total evidence error grows 1.4× while $n$ grows 8×, so *per observation*
it falls 5.7×, which is the concentration effect, arriving as a much weaker
statement than "the approximation gets better". The probability error does not
improve at all over this range. **The honest caveat is in the same table:** the
oracle's effective sample size falls 166× across it and its own standard error
grows 12×, so at $n=32$ the measurement is 4.6 standard errors from zero and
would not survive being pushed much further. The oracle runs out before the
method does, and that is a statement about the oracle.

**The mistake that costs more than the approximation.** With a fitted model in
hand it is tempting to report $\sigma(\mu_*)$ (push the latent mean through the
link) instead of $\mathbb{E}[\sigma(f_*)]$. Jensen makes that one-signed too
(the plug-in is always further from $\tfrac12$), and on the demo dataset the gap
reaches **0.078 in probability where the Laplace approximation's own error
against the exact answer is 0.034**. The shortcut is 2.3× worse than the thing
everyone worries about. Panel (b) shows both.

**ML-II by grid search, and the grid caught its own first answer.** The
approximate evidence over $(s^2, \ell)$ is mapped exhaustively, because a grid
is the one method that shows the whole surface and shows when its own argmax has
run into an edge. The first version of that search stopped at $s^2 = 64$ and
reported 64 as the optimum; `on_edge` now flags a boundary argmax, and widening
the grid finds the real one at $s^2 = 245$. Panels (e) and (f):

| labels | optimal $s^2$ | optimal $\ell$ | $\log \hat Z$ |
|---|---|---|---|
| separable | 245.1 | 0.775 | −7.94 |
| 15% flipped | 2.08 | 0.775 | −14.76 |

The amplitude moves **118×** while the lengthscale does not move at all, which is
the sensible reading of what $s^2$ means for a classifier: it is how far the
latent is allowed to run, i.e. how confident the labels are permitted to be.
With perfectly separable labels Laplace's evidence keeps paying for a larger
amplitude for two and a half decades and then turns over. The turn is the
approximation's and not the evidence's: §17 measures the true evidence along
this axis and finds it still rising at $s^2 = 4096$.

**The evidence gradient, and what it is actually worth.** The grid is no longer
the only option: `LaplaceGP.log_evidence_grad` implements
$d\log\hat Z/d\theta$, including the *implicit* term through
$d\hat f/d\theta$ that the earlier version of this section named as the next
gap. It is not a line of algebra: $\hat f$ maximizes $\Psi$, not $\log\hat
Z$, so differentiating the mode equation is required and the likelihood's
**third** derivative appears through $\partial W/\partial f$ (theory §10.5).
Three checks, because a wrong version of this is very plausible: it reproduces
`GPRegressor.lml_and_grad` to $10^{-8}$ under a Gaussian likelihood (where the
implicit term is exactly zero); across fifteen likelihood × kernel cells it
agrees with central differences to $3.3\times10^{-6}$ of the gradient's own
magnitude in the worst cell; and **deleting the implicit term, or flipping its
sign, moves that disagreement to $2.8\times10^{-2}$ and $5.5\times10^{-2}$**,
four orders of magnitude, and R&W (5.23) prints the opposite sign to the one
used here, so the finite difference settles it rather than the citation. The
criterion is disagreement relative to the *gradient's* magnitude rather than a
per-component `rtol`, because a central difference's error is set by the
objective's scale: CI caught the first version of the check demanding the same
relative precision from an $\alpha$ entry 250× smaller than its neighbour, and
whether that is delivered depends on the BLAS.

24 points, 15% flipped labels (§5 of the experiment):

| kernel | method | fits | result | $\log\hat Z$ |
|---|---|---|---|---|
| RBF (2 params) | $21\times17$ grid | 357 | $s^2 = 2.081$, $\ell = 0.775$ | −14.7613 |
| | Adam, 3 starts | 250 each | all three: $2.481$, $0.762$ | **−14.7513** |
| RationalQuadratic (3 params) | $13^3$ grid | 2197 | $\alpha = 50$, *the top of the grid* | −14.7708 |
| | Adam, 3 starts | 250 each | $\alpha = 57.8$, $63.6$, $771$ | −14.754 … −14.752 |

The two-parameter row is the boring one: same optimum, found between grid
points, at 70% of the cost, and no sign of the multimodality §5 found under a
Gaussian likelihood. The three-parameter row is the argument, and it is not
about speed. The grid spends 6× more fits and returns a boundary value for
$\alpha$; the ascents beat it from every start but finish at $\alpha$ values a
factor of 13 apart while agreeing on $s^2$ to 0.2%, on $\ell$ to 0.5% and on the
evidence to 0.003 nats. **Neither method resolves $\alpha$**: RQ tends to RBF
as $\alpha\to\infty$, so the evidence is genuinely flat in that direction and
there is no interior optimum to find. What the gradient buys is making that
flatness visible in a few hundred fits instead of hiding it behind an argmax on
an edge.

**What this does not do.** No probit link (it needs $\log \Phi$, and this
library is NumPy-only by rule; see the Provenance note on scikit-learn). The
comparison against expectation propagation is §17: it cuts the probability
errors above about tenfold where the oracle can resolve them, but leaves most
of the evidence error at large $s^2$, so the evidence column above is partly
what approximate inference costs on this model, not only what Laplace costs.

### 17. Expectation propagation, against the same oracle (`experiments/ep.py`)

§16 ended on a caveat: expectation propagation is the other standard
approximation for this model and usually the more accurate one, so its numbers
were what *Laplace* costs and not necessarily what approximate inference costs.
`gp/ep.py` implements EP (R&W Alg. 3.5 and 3.6) and this section runs it
through §16's two sweeps: same data, same kernels, same oracle seeds and sample
counts, so the Laplace rows below are §16's numbers again and the EP rows sit
beside them.

EP fits the Gaussian by matching moments one likelihood factor at a time
instead of at the mode. Each update needs the normalizer, mean and variance of
a one-dimensional "tilted" density, and for the logit link those have no closed
form, so `gp/ep.py` integrates them numerically on a window it derives from the
density's concavity. The evidence formula and the cancellation that keeps it
stable when a site carries almost no information are in
[`theory/derivations.md` §10.7](theory/derivations.md).

<p align="center"><img src="figures/ep.png" width="1000"></p>

**The control first.** With a Gaussian likelihood EP is exact, and `gp/ep.py`
has no special case for it, so this checks the quadrature, the site updates and
the evidence together against `GPRegressor`:

| | predictive mean | predictive var | log evidence | sweeps |
|---|---|---|---|---|
| max abs. difference | < 1e-13 | < 1e-13 | < 1e-12 | 2 |

The tests add three exact checks the experiment cannot make: the tilted moments
against the probit link's closed form at a cavity variance of 64, a single site
against direct quadrature, and three sites against a brute-force 3-D integral,
where EP is within 2e-3 nats at $s^2 = 64$ and Laplace is off by more than 0.2.

**The amplitude sweep** ($n = 12$, $\ell = 1$, errors against §16's oracle):

| $s^2$ | 0.25 | 1 | 4 | 16 | 64 |
|---|---|---|---|---|---|
| Laplace $\log \hat Z - \log Z$ (nats) | −0.0069 | −0.0330 | −0.0770 | −0.1295 | −0.1728 |
| EP $\log Z_{EP} - \log Z$ (nats) | −0.0003 | −0.0013 | −0.0147 | −0.0605 | −0.1270 |
| oracle's own sd | 0.0020 | 0.0034 | 0.0037 | 0.0037 | 0.0054 |
| second oracle minus first | −0.0007 | −0.0001 | +0.0013 | +0.0025 | +0.0021 |
| Laplace $\max \lvert\Delta p\rvert$ | 0.0012 | 0.0106 | 0.0347 | 0.0862 | 0.1675 |
| EP $\max \lvert\Delta p\rvert$ | 0.0001 | 0.0004 | 0.0016 | 0.0066 | 0.0167 |
| oracle's own sd of $p$ | 0.0004 | 0.0008 | 0.0011 | 0.0009 | 0.0019 |
| Laplace latent sd / exact | 0.997 | 0.985 | 0.967 | 0.945 | 0.929 |
| EP latent sd / exact | 1.000 | 0.999 | 0.991 | 0.971 | 0.951 |
| EP sweeps | 4 | 5 | 6 | 8 | 9 |

**EP fixes the probabilities and only part of the evidence.** Up to $s^2 = 4$
EP's probability error is at or below the oracle's own sd, so the oracle can
only say it is small; at $s^2 = 16$ and $64$ it is resolvable and 13 and 10
times smaller than Laplace's (0.1675 to 0.0167 at $s^2 = 64$). The evidence does
not follow. At $s^2 = 0.25$ and $1$ EP's evidence error is inside the oracle's
sd, at $s^2 = 4$ it removes 81% of Laplace's, and at $s^2 = 64$ only 27%: EP is
still 0.127 nats low there, over twenty times the oracle's own sd. EP's latent sd also comes out
short at large amplitude, by 4.9% against Laplace's 7.1%.

**I did not expect that 0.127, so it was measured a second way.** The second
oracle shares nothing with the first: it importance-samples from a
4-degree-of-freedom t centred on EP's own posterior (covariance inflated 1.2×)
instead of from the prior, keeps an effective sample size of 41% to 61%
against the prior sampler's 2.8% to 27%, and agrees with it to 0.0025 nats or
better in every column. So the shortfall belongs to EP on this model, not to
the oracle. Where EP *is* nearly exact on the evidence is small problems: on
the three-point test above it is within 2e-3 nats even at $s^2 = 64$.

**And unlike Laplace's, EP's evidence error grows with $n$.** The size sweep
($s^2 = 4$) is scored here against the second oracle, because the prior
sampler's sd reaches 0.027 nats by $n = 32$ while the t sampler's stays at or
below 0.003:

| $n$ | 4 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| Laplace error vs second oracle (nats) | −0.0863 | −0.0939 | −0.1059 | −0.1247 | −0.1128 |
| EP error vs second oracle (nats) | −0.0006 | −0.0093 | −0.0211 | −0.0290 | −0.0274 |
| second oracle's sd | 0.0012 | 0.0008 | 0.0020 | 0.0015 | 0.0030 |
| prior oracle's sd | 0.0022 | 0.0023 | 0.0046 | 0.0113 | 0.0266 |
| Laplace $\max \lvert\Delta p\rvert$ | 0.0310 | 0.0354 | 0.0348 | 0.0309 | 0.0245 |
| EP $\max \lvert\Delta p\rvert$ | 0.0018 | 0.0014 | 0.0022 | 0.0023 | 0.0034 |

Laplace's evidence error moves within 0.086 to 0.125 nats across the sweep. EP's starts near zero at
$n = 4$ and reaches about 0.03 by $n = 24$, still a quarter of Laplace's or
less. The probability errors at $n \ge 24$ are scored against the prior
oracle, whose own sd there (0.005) is larger than EP's error, so those two EP
cells say "below the oracle's resolution" and nothing finer.

**The evidence gradient.** `EPGP.log_evidence_grad` returns
$\partial\log Z_{EP}/\partial\theta$ and `gp.ep.maximize_evidence` runs Adam
on it. At a fixed point of EP the derivative through the sites vanishes, so
the gradient is the two terms of a Gaussian marginal likelihood with the sites
standing in for the data (R&W (5.27), theory §10.8): no implicit term and no
third derivative, unlike Laplace's in §16. It is only the gradient once EP has
converged, and `tests/test_ep.py` measures both sides of that: at `fit`'s
default tolerance it agrees with central differences of full refits to 7.9e-8
of the gradient's size or better over eight likelihood and kernel pairs, and
stopped after two sweeps the same formula is off by 1.3e-2. Under a Gaussian
likelihood it reproduces `GPRegressor.lml_and_grad`.

**ML-II through each approximation.** Both gradients exist now, so the
comparison §16 could not make is run on §16's two $n = 24$ datasets. With 15%
of the labels flipped the evidence has an interior optimum, each method climbs
its own evidence from $(s^2, \ell) = (1, 1)$ for 250 Adam steps, and the second
oracle then estimates the true evidence at both landing points:

| ascent on | $s^2$ | $\ell$ | Laplace $\log \hat Z$ there | EP $\log Z_{EP}$ there | oracle $\log Z$ there | oracle's sd |
|---|---|---|---|---|---|---|
| Laplace's evidence | 2.481 | 0.762 | −14.7513 | −14.6259 | −14.6113 | 0.0014 |
| EP's evidence | 2.911 | 0.713 | −14.7632 | −14.6154 | −14.5974 | 0.0015 |

Both runs are converged (twice the steps moves neither optimum in the fourth
digit). EP asks for 17% more amplitude and a 6% shorter lengthscale, and the
true evidence at its optimum is 0.014 nats higher than at Laplace's,
6.6 times the oracle's sd on that difference. That is a small gain: the two
fitted classifiers' probabilities differ by at most 0.039 anywhere on
$[-3, 3]$. With an interior optimum, which approximation does the ML-II hardly
matters here.

**With separable labels it matters, because one of the two optima is not
real.** §16's grid put Laplace's optimum at $s^2 = 245$. Along the slice
$\ell = 0.8$, from $s^2 = 1$ to $4096$:

<p align="center"><img src="figures/ep_ml2.png" width="760"></p>

| $s^2$ | 16 | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|
| Laplace $\log \hat Z$ | −8.7359 | −8.1053 | −7.9372 | −8.1290 | −8.5111 |
| EP $\log Z_{EP}$ | −8.5778 | −7.9297 | −7.7157 | −7.6568 | −7.6419 |
| oracle $\log Z$ | −8.4621 | −7.6949 | −7.3779 | −7.2590 | −7.2189 |
| oracle's sd | 0.0015 | 0.0018 | 0.0028 | 0.0060 | 0.0116 |

Laplace's evidence peaks at $s^2 = 256$ and then falls 0.57 nats by 4096. The
true evidence does not peak: over the same stretch the oracle rises 0.16 nats
and never falls at any of the 13 amplitudes, and EP's evidence rises at every
one of them too. There is an independent check on where the oracle is heading.
As $s^2 \to \infty$ the logistic likelihood becomes a step, so the evidence
tends to the prior probability of the observed sign pattern, which no
amplitude changes. Counting prior draws gives −7.210 (sd 0.004 over three
seeds of four million draws), and the oracle's last point is 0.009 below it,
inside its own sd of 0.012. So the evidence on separable labels climbs to a
plateau, and the interior optimum at 245 belongs to the Laplace approximation.
Maximising over $\ell$ on a 33-point grid at each amplitude does not rescue
it: Laplace's profile still peaks at 256 and sits 0.06 to 0.09 nats lower at
every larger amplitude, and EP's profile still rises at every step.

EP gets the shape right and the level wrong. Its shortfall against the oracle
grows from 0.006 nats at $s^2 = 1$ to 0.42 at 4096, where Laplace's is 1.29,
and it flattens out 0.43 nats under the limit. This also explains what a first
attempt at this comparison ran into: an Adam ascent on EP's evidence with
separable labels was still climbing at $s^2 = 533$ after 250 steps. It was not
slow, there is no optimum for it to reach.

**What this does not do.** The separable comparison stops at $s^2 = 4096$:
every EP fit up to there converges in 21 sweeps or fewer, and beyond it some
need thousands, so those points were left out instead of plotted unconverged.
Both ML-II comparisons are one dataset and one kernel family each. Nothing
sparse. The sweeps are one dataset per cell, so how the EP shortfall depends
on the labels, not just on $s^2$ and $n$, is not measured.

## Reproduce

One command, from a clean clone:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
./reproduce.sh                  # tests, mypy, then all 24 experiments: over an hour
```

`requirements.txt` pins the exact versions every committed figure and number was
produced with (Python 3.12.13); `pyproject.toml` keeps lower bounds instead, so
CI goes on testing against current releases on 3.9 and 3.12.

**How exact is it? The script tells you, rather than this paragraph asking to
be believed.** Rerunning the whole suite in that pinned environment regenerates
19 of the 23 committed PNGs byte-for-byte: every experiment is seeded and
NumPy's bit generators are stable across versions, so the datasets, the ML-II
fits, and the tables are identical. The four that differ are
`sklearn_parity.png`, `rff.png`, `rff_vs_sparse.png` and `cost_scaling.png`,
all of which plot wall-clock and so measure the machine; their accuracy
claims (agreement to ~1e-10; the $D^{-1/2}$ error curve; the *exponents*
rather than the seconds) are the portable ones.

`reproduce.sh` ends by checking exactly that against `git status`, and names
any *other* figure that changed. That check exists because the claim was false
when it was written: `co2_forecast.png` and `ntk_linearization.png` had been
shipping as an older environment's bytes: visually the same figure (the CO₂
one is identical pixel for pixel, the NTK one differs in 3 pixels of 372k, and
every number in this README is unchanged), but not what the pinned code
produces. Nothing would have noticed, because nothing was looking. They have
been rebuilt; from now on a drifted figure is a line of output on anyone's
first run.

To run a single experiment instead (timings from one `reproduce.sh` run on one
machine; §14 measured how little wall clock reproduces, so read them as orders
of magnitude):

```bash
pytest                          # 658 tests (incl. docstring examples); RuntimeWarnings are errors
mypy                            # static type check of the public API (gp/)
cd experiments
python prior_samples.py         # ~1 s  (kernel prior gallery)
python validate.py              # ~3 s
python co2.py                   # ~10 min (nine ML-II fits; --steps 2000 for the convergence check)
python co2_second_window.py     # ~7 min (the same seven hold-out fits, split rolled back to 2003.6)
python co2_rolling.py           # ~8 min (seven forecast origins, 28 fits in a process pool)
python co2_select.py            # ~1 s  (picks the kernel by past forecasts; reads co2_rolling's log)
python co2_average.py           # ~1 s  (averages the five kernels' forecasts; reads co2_rolling's log)
python ntk_experiments.py       # ~5 s
python sklearn_parity.py        # ~1 s  (parity + speed vs scikit-learn)
python heteroscedastic.py       # ~1 s  (two-stage input-dependent noise)
python ard.py                   # ~1 s  (per-dimension lengthscales, relevance)
python spatial2d.py             # ~1 s  (2D field: mean + uncertainty surfaces)
python gibbs_kernel.py          # ~2 s  (nonstationary: input-dependent lengthscale)
python multistart.py            # ~6 s  (ML-II multimodality; multi-restart escapes a bad basin)
python rff.py                   # ~25 s (random Fourier features: rate, speed, and variance starvation)
python sparse.py                # ~80 s (sparse GPs: joint ML-II over Z, convergence in M)
python fitc.py                  # ~3 min (FITC vs VFE: the noise it hides in Lambda)
python rff_vs_sparse.py         # ~40 s (features vs inducing points, same gap)
python cost_scaling.py          # ~60 s (time, memory, exponents; --max-n 8000 skips the top)
python sparse2d.py              # ~12 min (sparse GPs one dimension up; the longest single step)
python laplace.py               # ~133 s (Laplace vs an oracle; + ML-II by gradient vs grid)
python ep.py                    # ~75 s (EP vs Laplace vs two oracles, ML-II through each)
```

Figures land in `figures/`. Every table above is printed by the scripts, and
the sections that have been instrumented so far also write their numbers to
`logs/<experiment>.json`, which `tests/test_readme_numbers.py` checks this
README's tables against and `reproduce.sh` checks for drift alongside the
figures. Sixteen of the seventeen sections are covered so far; the test names the
other one (§14), so the gap is visible rather than assumed away.

Seeds are fixed. The only data file, `data/co2_mm_mlo.txt` (the Mauna Loa
monthly record), is committed, so there is nothing to download.

## Design notes

- **Tests assert theory, not just plumbing.** Every kernel gradient is checked
  against central differences; posterior mean, variance, and log marginal
  likelihood are cross-checked against scikit-learn's `GaussianProcessRegressor`
  on shared data; kernels are verified PSD; the frozen-parameter mask is tested
  to zero exactly the right gradient entries.
- **The docs are executable.** The public API's docstring examples are run by
  pytest (`--doctest-modules`), and each recovers a known answer rather than
  printing a plausible-looking number: the LOO example checks the closed form
  against an actual brute-force refit, and the NTK example lands on the exact
  rationals the arc-cosine kernels give at $\theta = 0$. Documentation that
  drifts from the code fails CI.
- **The theory doc has exercises.** [`theory/derivations.md`](theory/derivations.md)
  §9 poses five problems with collapsed solutions: deriving the leave-one-out
  identity, identifying the "it's all noise" evidence optimum as the
  infinite-lengthscale plateau in closed form, proving that warping preserves
  positive-definiteness (and where that argument stops short of the Gibbs
  kernel), proving that random features starve the posterior variance, and
  deriving the $-1.2704$ log-$\chi^2$ correction in the heteroscedastic fit.
  Each ends by naming the test that checks it.
- **The inverse is never formed for prediction.** One Cholesky gives the mean
  (two triangular solves), the pointwise variance (a solve against $K_*$), and
  the log-determinant (a diagonal sum) at once. $K^{-1}$ is materialized only
  inside the LML gradient, where the trace identity genuinely needs it.
- **Gradients live in log space.** All positive hyperparameters are
  parameterized by their logs, so optimization is unconstrained and the chain
  rule contributes one clean factor per parameter (Sec. 4).
- **The NTK section is empirical, not just quoted.** `gp/nn.py` is a real
  finite-width network with hand-written backprop; the tables above measure it
  converging to the analytic kernels, rather than asserting the limit.

## Limitations / next

- **Exact inference is still $O(n^3)$.** Random Fourier features (§10) lift the
  ceiling (252× at $n=8000$), but they buy accuracy at the Monte Carlo rate and
  starve the predictive variance once $n \gg D$, so they are a *mean*
  accelerator, not a drop-in replacement. Inducing points (§11–§13, Titsias
  2009) are the alternative that keeps the error bar, and on the gap benchmark
  they reach a fixed accuracy in both moments at rank 32 where RFF does not
  reach it at 2048, but they carry their own failure mode (a $z$ in an empty
  region is overconfident, §9.8), and FITC (§12) trades the bound for a
  per-point noise term that hides the misfit rather than reporting it.
- **The bound is collapsed, so every evaluation is a full pass over $y$.**
  Optimizing $q(u)$ analytically is what makes $F$ tight and cheap, and it is
  also what rules out minibatching: $F$'s log determinant is not a sum over
  points, so a minibatch gives no unbiased estimate of it, and every
  hyperparameter step touches all $n$ points. Keeping $q(u)$ explicit and
  stochastic, SVGP (Hensman et al. 2013), is the standard next step, and half
  of it is here: [`gp/svgp.py`](gp/svgp.py) fits $q(u)$ by natural gradients on
  minibatches, and with step $1/t$ one pass over an equal-size partition
  reproduces the collapsed optimum to float precision (a property of the
  Gaussian likelihood, tested in `tests/test_svgp.py`). With `store=False` it
  forms each batch's columns of $A$ on demand, and doubling $n$ then adds
  about 8 bytes per point to the peak (the shuffled indices) where storing $A$
  adds at least $8M$. **This bullet used to say §14's $n = 128{,}000$ row was
  bounded by memory and that SVGP would get past it. At fixed hyperparameters
  that was wrong:** $F$ reads $y$ only through $AA^\top$, $Ay$, $y^\top y$ and
  $\sum_i \lambda_i$, which are sums, so the collapsed bound streams in the
  same chunks, and the $1/t$ pass above is exactly that streamed computation
  (theory §9.9). What minibatching buys is a hyperparameter step that does not
  wait for a full pass. The gradient such a step needs is here:
  `SVGP.elbo_grads` returns the uncollapsed bound's gradients in the kernel
  hyperparameters, $\sigma^2$ and $Z$ at fixed $q(u)$, as unbiased minibatch
  estimates, checked against finite differences and, at the optimal $q(u)$,
  against the collapsed bound's own gradient (they agree to float precision
  there, and at the off-optimum $q(u)$ the tests use they are further apart
  than the gradient is large). `SVGP.train` uses it: on each minibatch a
  natural-gradient step on $q(u)$, then an Adam step on the hyperparameters,
  $\sigma^2$ and $Z$. With the full batch and $\rho = 1$ it retraces
  `maximize_elbo` step for step (tests; `experiments/svgp.py`'s control at
  $n = 4000$, $Z$ frozen, ends 1.1e-7 from it after 600 steps, rounding
  that Adam carries forward). **Measured against full-batch SGPR at
  $n = 4000$, $M = 15$, it needs more passes over the data, not fewer.** SGPR's
  ascent is within 0.06 nats of converged after 600 passes. The usual recipe
  (batch 100, $\rho = 0.1$, Adam at 0.01) ends 2.6 to 4.1 nats short of it
  after 750 passes over three batch orders, scored by the collapsed bound at
  the hyperparameters it reached, with the signal variance still climbing
  (1.40 to 1.88 against SGPR's 3.22). The $q(u)$ it carries is another 16 to
  20 nats below the best one there, the spread a constant $\rho$ leaves.
  Adam at 0.05, the full-batch step size, is worse rather than faster: 9.8 to
  24.7 nats short after 750 passes, 84 at one earlier read-out, with the
  lengthscale wandering to 0.86 to 1.05 against 1.69. So where one full pass
  is cheap this loop has nothing to offer. **At $n = 200{,}000$, the regime it
  exists for, it is far ahead early and then gets worse, never near SGPR's
  optimum.** Same function, init and settings
  ([`experiments/svgp_large_n.py`](experiments/svgp_large_n.py)), batch 100,
  so 2000 minibatch steps per pass, scored against SGPR's ascent after 1200
  passes. After one pass the recipe is 384 to 487 nats short where SGPR is
  244,215 short, and after 10 passes 33 to 64 short where SGPR is 200,153
  short. SGPR is 38,677 short at 50 passes and 3.5 at 100, already closer
  than any read-out of the recipe, and within 0.13 nats at 600. The recipe's
  closest read-out is at 10 passes; at 20 it is 110 to 318 nats short again,
  with the lengthscale past SGPR's 1.65 at 0.92 to 1.35 and the signal
  variance at 0.32 to 0.94 against 2.71. Adam at 0.05 is never closer than
  108 nats. So counted in passes, SVGP buys a fast rough fit at large $n$,
  not the optimum. **What stops the drift is decaying Adam's rate, not
  decaying $\rho$.** [`experiments/svgp_drift.py`](experiments/svgp_drift.py)
  continues the recipe to 50 passes and changes one setting at a time, each
  decay being one untuned schedule (constant for a pass, then one over the
  passes so far). Left constant, it is 295 to 409 nats short at 50 passes.
  With Adam's rate decayed it is closer at every later read-out, and 25 to 43
  short at 50; it pays for that early, at 113 to 153 short after 10 passes.
  With $\rho$ decayed instead it is 129 to 182 short at 50, and the signal
  variance goes the wrong way, to 0.075 to 0.093. Decaying both is slower
  than decaying Adam's rate alone (223 to 266). A batch of 1000 is 212 to
  226 short and still improving, but 50 of its passes are only 10,000 steps,
  as many as the recipe takes in 5, so that arm stops before the point where
  the recipe turned. The decayed run could still turn later than 50 passes:
  its rates add up to about 4.9 passes at the constant one. It is closer than
  the constant run is at 5 passes (100 to 167), so decay does more than slow
  the clock, but SGPR after 100 passes is still closer than any of them.
  Deep or learned kernels are not here either, which is
  the other half of what modern sparse GPs do with $Z$.
- **The sparse results now reach $d = 2$, and one of the questions this bullet
  used to ask came back unanswerable rather than answered.** §15 settles two
  parts: k-means replaces the quantile rule, and "$Z$ spacing ≈ 0.7 fitted
  lengthscales" transfers (0.74 at $M = 256$). It does not settle the
  density-over-difficulty result: the density-skewed arm never escapes the
  long-lengthscale optimum at any $M$ run, so its inducing points and the
  uniform arm's are not describing the same fitted function, and the −0.102
  shift that looks like a reproduction cannot be read as one. What replaces it
  is a claim about resolution rather than placement: at $d = 2$, thinning the
  hard half stops the model from representing it at all. The budget does not
  transfer either ($M = 256$ for a 54-nat gap, where 1D reached 1.4 nats at
  $M = 24$). All of it is one seed, one target, one dimension above the line;
  nothing here tests $d = 10$ or $d = 20$, where $Z$'s $Md$ parameters and the
  volume of the domain are the real problem and no exact GP is available to
  score against.
- **RFF hyperparameters are not learned.** The feature map has no gradients, so
  ML-II has to be run on an exact GP (or a subset) first and the map built at
  those values; §8.6 of the theory doc sketches the reparameterization that
  would make the map differentiable in $\ell$.
- **On the 2015 split ML-II extrapolates the CO₂ series worse than the
  hand-set kernel unless the trend can accelerate, and its error bars are
  short even then. On a second split it does not lose, and the error bars are
  long.**
  On the 2015 split, a medium-term term takes the mean-reversion pressure off the trend and the
  hold-out RMSE falls 2.5×, but
  the fit still covers 32% of held-out points in a nominal 95% band (§2).
  A linear term lifts that coverage to 47% by widening the band and leaves the
  RMSE where it was. A curvature term on top is what moves the forecast: 1.88
  ppm against the hand-set 2.46, with 84% coverage, still under nominal. That
  term was added after seeing the other fits run low on the same hold-out, so
  it is not a blind test there. Rolled back one window (fit before 2003.6,
  forecast to 2015, nothing re-chosen), the two curvature fits are again the
  best, at 0.37 and 0.38 ppm against the hand-set 3.91, but they cover every
  held-out point where the first split had them under nominal, and the
  hand-set kernel's 97% coverage falls to 40%. So the curvature term is
  supported twice and no band here is calibrated: the headline figure's ±3.2
  ppm for 2039 comes from a kernel that was too narrow on one split and too
  wide on the other. The two splits share most of their training data, so
  they are not two independent tests. Over seven forecast origins (1980.9 to
  2015) the curvature composite has the lowest mean RMSE, 1.84 ppm against the
  hand-set 2.58, and averages 75% coverage. It fails at the one origin after
  which growth slowed (3.06 ppm against 0.84 at 1986.6), and that is enough to
  put it behind the hand-set kernel on mean log predictive density. Choosing
  the kernel by its past forecasts instead of the evidence does not fix that:
  eight versions of the rule average 2.47 ppm at best over five origins, where
  the evidence's pick averages 1.78. Averaging the kernels' forecasts instead
  of picking one was run next (§2): the evidence-weighted mixture has the best
  mean log density but ties the pick on the four disjoint windows, and no
  weighting gets coverage to nominal.
- **Non-Gaussian likelihoods reach as far as Laplace and no further.** §16 adds
  Bernoulli-logit and Poisson-log through the Laplace approximation, with the
  error measured against an importance-sampling oracle rather than assumed: it
  is one-signed (the evidence is always under-estimated, the latent posterior
  always too narrow) and it is set by the prior amplitude, not by $n$: 0.007
  nats at $s^2=0.25$ and 0.173 at $s^2=64$, while eight-fold more data moves it
  1.4×. ML-II is no longer restricted to a grid: the evidence gradient, implicit
  term and all, is implemented and finite-difference checked (theory §10.5),
  but three things still stop there. **Expectation propagation (§17) does not
  close the evidence gap.** It has its own evidence gradient now, and ML-II
  through it lands 0.014 nats of true evidence above ML-II through Laplace
  with flipped labels, but EP's evidence is still 0.127 nats low at $s^2=64$
  by two independent oracles, so a better approximation of the same Gaussian
  form does not close that gap. And **the oracle that measures all of it runs
  out before the method does**: prior importance sampling has an effective
  sample size that falls 166× between $n=4$ and $n=32$, so nothing above
  $n \approx 32$ is checked against an exact answer at all. And **the gradient
  does not make a flat direction identifiable**: on a three-parameter RQ kernel
  three ascents agree on the evidence to 0.003 nats while landing a factor of 13
  apart in $\alpha$, because RQ tends to RBF as $\alpha\to\infty$ and there is
  no interior optimum there to find. Nothing here is sparse either: every
  Laplace quantity factorizes an $n\times n$ matrix, so §§11–13's inducing
  points and this section do not meet.

## References

Rasmussen & Williams (2006) *Gaussian Processes for Machine Learning*
(conditioning, LML, the CO₂ example); Cho & Saul (2009) (arc-cosine kernels);
Jacot, Gabriel & Hongler (2018) (the NTK); Lee et al. (2018) / Matthews et al.
(2018) (NNGP) and Lee et al. (2019) (linearized wide networks); Kingma & Ba
(2015) (Adam); MacKay (1998) (the periodic kernel via warping); Goldberg,
Williams & Bishop (1998) (the two-stage heteroscedastic GP); Gibbs (1997) and
Paciorek & Schervish (2004) (the nonstationary input-dependent-lengthscale
kernel); Bochner (1932), Rahimi & Recht (2007), Sutherland & Schneider (2015)
and Wang et al. (2018) (random Fourier features and variance starvation);
Titsias (2009) (the variational bound and inducing-point optimization),
Snelson & Ghahramani (2006) (FITC), Quiñonero-Candela & Rasmussen (2005) (the
DTC/FITC/SoR family the bound sits in) and Bauer, van der Wilk & Rasmussen
(2016) (the VFE-vs-FITC comparison §12 re-measures).
Full list with roles in [`theory/derivations.md`](theory/derivations.md).

## Part of a from-scratch series

Same bar in each: the core written out by hand, every non-obvious claim checked
against a closed form or an independent oracle, limitations stated rather than
buried.

| Repo | Built from scratch |
| --- | --- |
| **gp-from-scratch** *(this repo)* | GP regression, kernels with hand-derived gradients, ML-II, and the NTK/NNGP wide-network correspondence |
| [mcmc-from-scratch](https://github.com/porth-bot/mcmc-from-scratch) | Metropolis-Hastings, Gibbs, HMC, MALA, NUTS, parallel tempering, validated against exact posteriors |
| [grokking-transformer](https://github.com/porth-bot/grokking-transformer) | A transformer that groks modular arithmetic, and the Fourier circuit it learns |
| [pinn-from-scratch](https://github.com/porth-bot/pinn-from-scratch) | Physics-informed networks: exact autograd PDE residuals against closed-form solutions |
| [diffusion-from-scratch](https://github.com/porth-bot/diffusion-from-scratch) | Score matching, reverse-time samplers, and the probability-flow ODE, against exact scores at every noise level |

The NTK stack in section 3 is what the other two lean on, which makes the links
real rather than decorative. pinn-from-scratch's spectral-bias result (a
physics-informed network fits low frequencies first, and stalls on high ones
until random Fourier features flatten the spectrum) is the $(1-\eta\lambda_i)^s$
contraction derived here in [`theory/derivations.md`](theory/derivations.md)
§6–7, applied to a PDE residual. And mcmc-from-scratch's Bayesian-neural-network
experiment is the other side of section 3's coin: infinite width gives the
closed-form posterior computed here, finite width has none, so it samples the
weight posterior with HMC instead.

## Provenance

Built as a study resource, with every derivation written out in
[`theory/derivations.md`](theory/derivations.md) and every non-obvious claim
tested (finite-difference gradient checks, closed-form ground truths, and
scikit-learn as an independent oracle). MIT license.

*Suggested GitHub topics:* `gaussian-processes` `kernel-methods`
`neural-tangent-kernel` `bayesian-inference` `numpy` `from-scratch`
`uncertainty-quantification`
