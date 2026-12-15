"""SVGP's full loop against full-batch SGPR, on one problem where both run.

``SVGP.train`` alternates a natural-gradient step on q(u) with an Adam step on
the kernel hyperparameters, sigma^2 and Z, both on the same minibatch. This
script asks what that buys and costs against ``maximize_elbo`` on the collapsed
bound, from the same initialization, on n = 4000 points with M = 15.

Every arm is scored the same way: the collapsed bound F (SGPR's, a full pass)
evaluated at the hyperparameters and Z the arm ended on. F is the best any
q(u) can do there, so it judges where the hyperparameters went and leaves the
q(u) a stochastic fit carries out of it. That second part is reported on its
own, as the uncollapsed bound minus F at the same point (zero at the optimal
q(u), negative anywhere else).

Three measurements.

1. **The control.** Full batch with rho = 1 lands q(u) on its optimum at every
   step, where the gradients equal the collapsed bound's, so the run must be
   ``maximize_elbo``'s step for step. Reported as the largest parameter
   difference over the run. It is run with Z frozen. At this init (l = 2.5,
   inducing points 0.57 apart, cond(Kuu) about 9e10) the Z gradients are of
   order 1e-5 against 3e3 for the hyperparameters, below what either
   implementation resolves: the two disagree in sign on several of them, and
   Adam's first step is lr * sign(g), so with Z free the runs part by 0.1 at
   step 1 for a reason that says nothing about SVGP. ``tests/test_svgp.py``
   checks the Z case at a well-conditioned init, where it holds to 1e-9
   over 40 steps. Here, over 600, the frozen-Z run ends about 1e-7 away:
   the gradients agree to about 1e-10 relative, and Adam carries the
   rounding forward.
2. **The usual recipe** (b = 100, rho = 0.1, Adam lr = 0.01, the defaults
   Salimbeni et al. 2018 use for natural-gradient SVGP), three minibatch
   orders, read at 3000, 12000 and 30000 steps (75, 300 and 750 passes).
3. **A larger Adam step** (lr = 0.05, as the full-batch reference uses), same
   seeds and read-outs.

Output: logs/svgp.json. No figure: the section is a Limitations bullet, and
the numbers it quotes are the ones checked.
"""

import numpy as np

from common import save_results
from gp.kernels import RBF
from gp.optimize import maximize_elbo
from gp.sparse import SGPR
from gp.svgp import SVGP

N, M = 4000, 15
NOISE0 = 0.3
REF_STEPS, REF_LR = 600, 0.05
B, RHO = 100, 0.1
READ_AT = (3000, 12000, 30000)
SEEDS = (0, 1, 2)


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-4, 4, N)).reshape(-1, 1)
    y = np.sin(1.5 * X).ravel() + 0.1 * rng.standard_normal(N)
    return X, y


def init_kernel():
    return RBF(s2=0.4, l=2.5)


def z0():
    return np.linspace(-4, 4, M).reshape(-1, 1)


def collapsed_F(X, y, params, Z):
    model = SGPR(RBF(), Z=Z, noise_var=1.0)
    model.params = params
    return float(model.fit(X, y).elbo())


def reference(X, y, steps=REF_STEPS, optimize_Z=True):
    traj = []
    res = maximize_elbo(SGPR(init_kernel(), Z=z0(), noise_var=NOISE0), X, y,
                        lr=REF_LR, steps=steps, optimize_Z=optimize_Z,
                        callback=lambda t, th, v: traj.append(th.copy()))
    return res, np.array(traj)


def control(X, y):
    _, ref_traj = reference(X, y, optimize_Z=False)
    traj = []
    svgp = SVGP(init_kernel(), Z=z0(), noise_var=NOISE0)
    svgp.train(X, y, batch_size=N, steps=len(ref_traj), lr=REF_LR, rho=1.0,
               optimize_Z=False, store=True,
               callback=lambda t, th, v: traj.append(th.copy()))
    return float(np.max(np.abs(np.array(traj) - ref_traj)))


def stochastic(X, y, lr, seed):
    svgp = SVGP(init_kernel(), Z=z0(), noise_var=NOISE0)
    reads: "dict[int, dict[str, float]]" = {}

    def cb(t, vec, value):
        if t in READ_AT:
            params = vec[:3]
            F = collapsed_F(X, y, params, vec[3:].reshape(M, 1))
            reads[t] = dict(F=F, q_gap=svgp.elbo() - F,
                            s2=float(np.exp(params[0])), l=float(np.exp(params[1])),
                            noise=float(np.exp(params[2])), passes=t * B / N)

    svgp.train(X, y, batch_size=B, steps=max(READ_AT), lr=lr, rho=RHO,
               rng=np.random.default_rng(seed), callback=cb)
    return reads


def main():
    X, y = make_data()
    res, _ = reference(X, y)
    res_long, _ = reference(X, y, steps=4 * REF_STEPS)
    out = dict(
        n=N, M=M, batch=B, rho=RHO, read_at=list(READ_AT), seeds=list(SEEDS),
        reference=dict(F=res.elbo, F_4x_steps=res_long.elbo, steps=REF_STEPS,
                       s2=float(np.exp(res.params[0])), l=float(np.exp(res.params[1])),
                       noise=float(np.exp(res.params[2]))),
        control_frozen_Z_max_param_diff=control(X, y),
    )
    print(f"reference F {res.elbo:.3f} ({4 * REF_STEPS} steps: {res_long.elbo:.3f})")
    print("control (Z frozen): max parameter difference "
          f"{out['control_frozen_Z_max_param_diff']:.2e}")
    arms: "dict[str, dict[str, dict[str, dict[str, float]]]]" = {}
    for name, lr in (("lr_0.01", 0.01), ("lr_0.05", 0.05)):
        arm = {}
        for seed in SEEDS:
            reads = stochastic(X, y, lr, seed)
            arm[str(seed)] = {str(t): r for t, r in reads.items()}
            for t, r in reads.items():
                print(f"{name} seed {seed} t={t:6d}: F - ref {r['F'] - res.elbo:8.3f}"
                      f"  q gap {r['q_gap']:8.3f}  s2 {r['s2']:.3f}  l {r['l']:.3f}"
                      f"  noise {r['noise']:.5f}")
        arms[name] = arm
    out["arms"] = arms
    save_results("svgp", out)


if __name__ == "__main__":
    main()
