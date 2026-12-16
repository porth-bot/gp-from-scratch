"""SVGP against full-batch SGPR at an n where one pass is expensive.

``experiments/svgp.py`` ran both on n = 4000, where a full pass is cheap, and
SVGP needed more passes than SGPR to get near SGPR's optimum. That is not the
regime SVGP is for. Hensman et al.'s case is that a minibatch hyperparameter
step does not wait for a full pass, so when n is large SVGP takes n / b steps
in the time SGPR takes one. This script runs the same problem (same function,
noise, init, M = 15, both optimizers' settings) at n = 200,000, fifty times
larger, and counts cost in passes over the data for both.

* **SGPR**: ``maximize_elbo`` at lr = 0.05, one full pass per step. Read at
  each pass count as the best collapsed bound F seen so far, which is what
  ``maximize_elbo`` would return if stopped there.
* **SVGP**: ``SVGP.train`` with the usual recipe (b = 100, rho = 0.1) at
  Adam lr = 0.01 and 0.05, three minibatch orders, streamed (``store=False``).
  b = 100 is 2000 steps per pass. Read at fractions and multiples of a pass,
  scored as in ``svgp.py``: F at the hyperparameters and Z the arm ended on,
  plus the gap between its q(u) and the optimal one there.

The scoring pass for each read-out is not counted as cost: it is the
measurement, not part of either method.

Output: logs/svgp_large_n.json. Wall clock is not logged (it is not
reproducible); on the machine this was written on one SGPR step at this n took
about as long as 1000 SVGP steps.
"""

import numpy as np

import svgp as small
from common import save_results
from gp.optimize import maximize_elbo
from gp.sparse import SGPR
from gp.svgp import SVGP

N, M = 200_000, small.M
B, RHO = small.B, small.RHO
STEPS_PER_PASS = N // B
REF_STEPS, REF_LR = 1200, small.REF_LR
REF_READ = (1, 2, 5, 10, 20, 50, 100, 200, 300, 600, 1200)
SVGP_READ_PASSES = (0.25, 0.5, 1, 2, 5, 10, 20)
SEEDS = small.SEEDS
LRS = (("lr_0.01", 0.01), ("lr_0.05", 0.05))


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-4, 4, N)).reshape(-1, 1)
    y = np.sin(1.5 * X).ravel() + 0.1 * rng.standard_normal(N)
    return X, y


def reference(X, y):
    best = -np.inf
    reads: "dict[str, dict[str, float]]" = {}

    def cb(t, theta, value):
        nonlocal best
        best = max(best, float(value))
        if t in REF_READ:
            reads[str(t)] = dict(F=best)

    res = maximize_elbo(SGPR(small.init_kernel(), Z=small.z0(), noise_var=small.NOISE0),
                        X, y, lr=REF_LR, steps=REF_STEPS, callback=cb)
    reads[str(REF_STEPS)].update(s2=float(np.exp(res.params[0])),
                                 l=float(np.exp(res.params[1])),
                                 noise=float(np.exp(res.params[2])))
    return reads


def stochastic(X, y, lr, seed):
    svgp = SVGP(small.init_kernel(), Z=small.z0(), noise_var=small.NOISE0)
    read_steps = {int(round(p * STEPS_PER_PASS)): p for p in SVGP_READ_PASSES}
    reads: "dict[str, dict[str, float]]" = {}

    def cb(t, vec, value):
        if t in read_steps:
            params = vec[:3]
            F = small.collapsed_F(X, y, params, vec[3:].reshape(M, 1))
            reads[str(read_steps[t])] = dict(
                F=F, q_gap=svgp.elbo() - F, s2=float(np.exp(params[0])),
                l=float(np.exp(params[1])), noise=float(np.exp(params[2])))

    svgp.train(X, y, batch_size=B, steps=max(read_steps), lr=lr, rho=RHO,
               rng=np.random.default_rng(seed), callback=cb, store=False)
    return reads


def main():
    X, y = make_data()
    ref = reference(X, y)
    F_ref = ref[str(REF_STEPS)]["F"]
    for t in REF_READ:
        print(f"SGPR {t:5d} passes: F - final {ref[str(t)]['F'] - F_ref:12.3f}")
    out: "dict[str, object]" = dict(n=N, M=M, batch=B, rho=RHO, steps_per_pass=STEPS_PER_PASS,
               seeds=list(SEEDS), reference=ref, reference_steps=REF_STEPS)
    arms: "dict[str, dict[str, dict[str, dict[str, float]]]]" = {}
    for name, lr in LRS:
        arm = {}
        for seed in SEEDS:
            reads = stochastic(X, y, lr, seed)
            arm[str(seed)] = reads
            for p, r in reads.items():
                print(f"{name} seed {seed} {p:>5s} passes: F - SGPR final "
                      f"{r['F'] - F_ref:10.3f}  q gap {r['q_gap']:10.3f}  s2 {r['s2']:.3f}"
                      f"  l {r['l']:.3f}  noise {r['noise']:.5f}")
        arms[name] = arm
    out["arms"] = arms
    save_results("svgp_large_n", out)


if __name__ == "__main__":
    main()
