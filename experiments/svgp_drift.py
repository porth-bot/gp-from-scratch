"""What stops SVGP's drift at n = 200,000?

``experiments/svgp_large_n.py`` found that the usual recipe (b = 100,
rho = 0.1, Adam at 0.01, all constant) gets closest to SGPR's optimum after 10
passes and is further away again at 20. This script runs the same problem, init
and minibatch orders to 50 passes and changes one thing at a time:

* **constant**: the recipe as it was, continued to 50 passes.
* **rho_decay**: rho_t = 0.1 for the first pass, then 0.1 / (passes so far).
* **lr_decay**: the same schedule on Adam's rate, 0.01 then 0.01 / passes.
* **both_decay**: both.
* **batch_1000**: the recipe with b = 1000, so 200 steps per pass, not 2000.

One schedule per arm, chosen before the runs and not tuned. Every arm is
scored as in ``svgp_large_n.py``: the collapsed bound at the hyperparameters
and Z it reached, plus the gap from its own q(u) to the best one there. The
shortfalls are taken against SGPR's 1200-pass ascent on the same data, read
from logs/svgp_large_n.json, so run that script first.

The 15 runs are independent and go to a process pool. Each seeds its own
generator, so the log does not depend on the number of workers.

Output: logs/svgp_drift.json.
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import svgp as small
import svgp_large_n as big
from common import save_results
from gp.svgp import SVGP

LR = 0.01
READ_PASSES = (1, 2, 5, 10, 20, 50)
WORKERS = 5
# arm: (batch size, decay rho?, decay lr?)
ARMS = {
    "constant": (big.B, False, False),
    "rho_decay": (big.B, True, False),
    "lr_decay": (big.B, False, True),
    "both_decay": (big.B, True, True),
    "batch_1000": (1000, False, False),
}


def after_one_pass(base, steps_per_pass):
    """base during the first pass, then base / (passes so far)."""
    return lambda t: base * min(1.0, steps_per_pass / t)


def run(job):
    arm, seed = job
    b, decay_rho, decay_lr = ARMS[arm]
    spp = big.N // b
    X, y = big.make_data()
    svgp = SVGP(small.init_kernel(), Z=small.z0(), noise_var=small.NOISE0)
    read_steps = {p * spp: p for p in READ_PASSES}
    reads: "dict[str, dict[str, float]]" = {}

    def cb(t, vec, value):
        if t in read_steps:
            params = vec[:3]
            F = small.collapsed_F(X, y, params, vec[3:].reshape(big.M, 1))
            reads[str(read_steps[t])] = dict(
                F=F, q_gap=svgp.elbo() - F, s2=float(np.exp(params[0])),
                l=float(np.exp(params[1])), noise=float(np.exp(params[2])))

    svgp.train(X, y, batch_size=b, steps=max(read_steps),
               lr=after_one_pass(LR, spp) if decay_lr else LR,
               rho=after_one_pass(big.RHO, spp) if decay_rho else big.RHO,
               rng=np.random.default_rng(seed), callback=cb, store=False)
    return reads


def main():
    log = Path(__file__).resolve().parent.parent / "logs" / "svgp_large_n.json"
    ref = json.loads(log.read_text())
    F_ref = ref["reference"][str(ref["reference_steps"])]["F"]

    jobs = [(arm, seed) for arm in ARMS for seed in big.SEEDS]
    arms: "dict[str, dict[str, dict[str, dict[str, float]]]]" = {a: {} for a in ARMS}
    with Pool(WORKERS) as pool:
        for (arm, seed), reads in zip(jobs, pool.imap(run, jobs)):
            arms[arm][str(seed)] = reads
            for p, r in reads.items():
                print(f"{arm:10s} seed {seed} {p:>3s} passes: F - SGPR final "
                      f"{r['F'] - F_ref:10.3f}  q gap {r['q_gap']:10.3f}"
                      f"  s2 {r['s2']:.3f}  l {r['l']:.3f}", flush=True)
    save_results("svgp_drift", dict(
        n=big.N, M=big.M, rho=big.RHO, lr=LR, seeds=list(big.SEEDS),
        batch={a: v[0] for a, v in ARMS.items()}, arms=arms))


if __name__ == "__main__":
    main()
