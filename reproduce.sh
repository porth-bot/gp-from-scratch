#!/usr/bin/env bash
#
# Regenerate every figure in figures/ and every number in the README, end to
# end, from a clean checkout.
#
#     ./reproduce.sh              # full suite, over an hour (see below)
#     PYTHON=/path/to/python ./reproduce.sh
#
# The last fully timed run was 1537 s (~26 min) from a fresh clone on the
# pinned environment. Four steps are most of it -- 16 (sparse2d, 684 s), 3
# (CO2, 322 s with four ML-II fits; it now runs eight), 13 (FITC, 40 fits,
# 171 s), 17 (Laplace, 83 s); 18 (EP, ~30 s) and 19 (SVGP, ~10 min wall
# clock on an M4, 180 s of CPU) were added after that run
# -- against 229 s for the other thirteen experiments and 48 s for the tests
# and mypy. Steps 1 to 19 come to ~38 min, that run's ~28 plus step 19; Sec. 14 is the
# section about why two runs of the same work disagree by that much, so take
# either as an order of magnitude and neither as a property of the code.
# The README's "over an hour" adds steps 20 and 21 to those ~38 min: 21 (15
# runs in a 5-process pool) measured at 350 s, 20's SGPR reference at about
# 700 s, and 20's six SVGP runs are an estimate.
# Step 22 (seven ML-II fits on n = 545) measured at 422 s on its own.
# Step 23 (28 ML-II fits over seven origins, in a process pool)
# measured at 365 to 645 s. Step 24 refits nothing and takes about a second.
#
# There is nothing to download and no cached state: the library is NumPy, the
# only data file (data/co2_mm_mlo.txt, the Mauna Loa monthly record) is
# committed, and every experiment is seeded, so a rerun recomputes the figures
# rather than replaying stored ones. (The two torch repos in the series ship
# trained checkpoints instead, because retraining them takes hours. Here the
# whole suite is minutes.)
#
# Determinism: every experiment draws from np.random.default_rng(<fixed seed>)
# and NumPy guarantees its bit generators are stable across versions, so the
# datasets, fits, and tables reproduce exactly on the pinned environment in
# requirements.txt. What is NOT reproducible is anything holding a clock or a
# resident-set size, and that is more than one column: a fresh-clone rerun
# leaves exactly four of the 22 PNGs modified -- sklearn_parity, rff,
# rff_vs_sparse and cost_scaling -- and all four are the ones that plot
# seconds. cost_scaling also plots peak RSS, which Sec. 14 measured at a 42%
# spread over five runs on one idle machine, so its bytes column (traced NumPy
# allocations, bit-identical) is the one to read. The portable claims are the
# accuracy columns: sklearn agreement to ~1e-10, the RFF and SGPR error rates,
# and the n^2 memory law rather than its prefactor. logs/ is checked the same
# way as figures/, with one excused file: Sec. 4's parity residues are the last
# bits of two orderings of the same arithmetic, so they move with the BLAS.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "${PY}" ]; then
    if [ -x .venv/bin/python ]; then PY="$PWD/.venv/bin/python"; else PY="python3"; fi
fi

echo "=================================================================="
echo "gp-from-scratch: full reproduction"
echo "python:     $("$PY" -V 2>&1)  ($PY)"
"$PY" - <<'EOF'
import importlib
for name in ("numpy", "matplotlib", "sklearn"):
    try:
        m = importlib.import_module(name)
        print(f"{name+':':11s} {m.__version__}")
    except ImportError:
        print(f"{name+':':11s} MISSING")
EOF
echo "=================================================================="

started=$SECONDS

step() {  # step <label> <script> [args...]
    local label="$1"; shift
    echo
    echo "------------------------------------------------------------------"
    echo ">>> $label"
    echo "------------------------------------------------------------------"
    local t0=$SECONDS
    "$PY" "$@"
    echo "    [${label}: $((SECONDS - t0))s]"
}

# The test suite first: the tests are what license the README's claims (the
# sklearn oracle, the finite-difference gradient checks, the LOO identity
# against brute-force refits). If they fail, the figures below are not worth
# regenerating.
step "test suite (unit tests + doctests)" -m pytest -q
step "static type check (mypy, gp/)"      -m mypy

step "1. kernel prior gallery"                          experiments/prior_samples.py
step "2. exact-GP validation (calibration, recovery)"   experiments/validate.py
step "3. Mauna Loa CO2 (ML-II x9, see co2.py)"          experiments/co2.py
step "4. NNGP / NTK correspondence"                     experiments/ntk_experiments.py
step "5. parity + speed vs scikit-learn"                experiments/sklearn_parity.py
step "6. two-stage heteroscedastic noise"               experiments/heteroscedastic.py
step "7. ARD: per-dimension relevance"                  experiments/ard.py
step "8. 2D spatial field"                              experiments/spatial2d.py
step "9. Gibbs kernel (input-dependent lengthscale)"    experiments/gibbs_kernel.py
step "10. ML-II multimodality and multi-start"          experiments/multistart.py
step "11. random Fourier features (rate, speed, gaps)"  experiments/rff.py
step "12. sparse GPs: joint ML-II over Z, convergence"  experiments/sparse.py
step "13. FITC vs VFE: the noise it hides in Lambda"    experiments/fitc.py
step "14. features vs inducing points, same gap"        experiments/rff_vs_sparse.py
step "15. cost: seconds, bytes, and the exponents"      experiments/cost_scaling.py
step "16. sparse GPs at d=2: what survives the lift"   experiments/sparse2d.py
step "17. Laplace: a likelihood that is not Gaussian"   experiments/laplace.py
step "18. expectation propagation vs Laplace vs oracles" experiments/ep.py
step "19. SVGP's full loop vs full-batch SGPR"          experiments/svgp.py
step "20. the same loop at n = 200,000"                experiments/svgp_large_n.py
step "21. which decay stops its drift (reads 20's log)" experiments/svgp_drift.py
step "22. CO2 again, split rolled back one window"      experiments/co2_second_window.py
step "23. CO2 a third way: seven forecast origins"      experiments/co2_rolling.py
step "24. CO2 kernel picked by past score (reads 23's log)" experiments/co2_select.py
step "25. CO2 forecasts averaged over the kernels (reads 23's log)" experiments/co2_average.py

echo
echo "=================================================================="
echo "done in $((SECONDS - started))s. figures/:"
ls -1 figures/
echo "=================================================================="

# Check the reproduction claim instead of asserting it. Everything above was
# just regenerated from seeded code, so any figure that now differs from the
# committed copy is either an expected machine-dependent one (the four that plot
# wall-clock) or real drift between the code and what the repo ships -- which is
# how figures/co2_forecast.png and figures/ntk_linearization.png sat stale, an
# older environment's bytes, until someone rebuilt them from a clean clone.
TIMING_FIGURES="figures/sklearn_parity.png figures/rff.png figures/rff_vs_sparse.png figures/cost_scaling.png"
# Logs that measure the build rather than the code, excused for the same reason
# the four figures above are. Only one so far: Sec. 4's parity residues are the
# last bits of two different orderings of the same O(n^3) arithmetic, so they
# belong to the BLAS (Accelerate here, OpenBLAS on CI) the way seconds belong
# to the machine. The portable claim there is "below 1e-9", which
# tests/test_readme_numbers.py asserts instead of the digits.
MACHINE_LOGS="logs/sklearn_parity.json"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    # Only worktree-vs-index differences count as drift. The porcelain format
    # is XY<space>path, X the index status and Y the worktree's: a figure that
    # is merely *newly staged* reads "A  path" and is not drift at all. The
    # first version of this check took field 2 unconditionally and duly
    # reported a brand-new figure as "the repo is shipping figures its own code
    # no longer produces", which is exactly the false alarm that trains people
    # to ignore the check.
    # logs/ is checked the same way, and for the same reason one step further
    # on: tests/test_readme_numbers.py holds the README's tables against those
    # JSON files, so a log that drifts from what the code now produces would
    # let the test go on passing against a stale measurement. One log is
    # excused, for the reason MACHINE_LOGS gives above.
    changed=$(git status --porcelain -- figures/ logs/ \
        | awk '{ y = substr($0, 2, 1); if (y == "M" || substr($0,1,2) == "??") print $2 }')
    unexpected=""
    for f in ${changed}; do
        case " ${TIMING_FIGURES} ${MACHINE_LOGS} " in
            *" ${f} "*) ;;
            *) unexpected="${unexpected} ${f}" ;;
        esac
    done
    echo
    if [ -z "${changed}" ]; then
        echo "reproduction: every committed figure and log came back byte-for-byte."
        echo "(Even the two wall-clock plots landed on identical bytes here.)"
    elif [ -z "${unexpected}" ]; then
        echo "reproduction: byte-for-byte except the artifacts that measure the"
        echo "machine rather than the code, as documented:"
        for f in ${changed}; do echo "    ${f}   (machine-dependent: wall clock, or BLAS residues)"; done
    else
        echo "reproduction: UNEXPECTED drift -- these differ from the committed"
        echo "copies and are none of the excused machine-dependent ones, so the"
        echo "repo is shipping artifacts its own code no longer produces."
        echo "Inspect, then commit the regenerated files:"
        for f in ${unexpected}; do echo "    ${f}"; done
        echo "(these may also differ; that is expected: ${TIMING_FIGURES} ${MACHINE_LOGS})"
    fi
    echo "=================================================================="
fi
