"""The README's measured numbers, checked against the logs the runs wrote.

Three of the five repos in this series already have this instrument, and in
every one of them it found drifted numbers on its first run: three in
grokking's README, seven in diffusion's, seven in pinn's. This repo did not
have it, and could not: it committed **no logs at all**. Twenty-one figures and
a `reproduce.sh` that checks all of them byte-for-byte, so no *figure* here can
go stale -- and nothing whatever looking at a number typed into a table, of
which the README has several hundred across seventeen result sections.

`experiments/common.save_results` closes the first half of that: an experiment
now writes the quantities its section quotes to `logs/<name>.json` beside the
figure it saves, and `reproduce.sh` reports a log that comes back different the
same way it reports a figure that does. This file is the second half.

**It covers sixteen of the seventeen sections so far**, and `NOT_YET` below names
the other one explicitly rather than leaving the hole to be discovered:
`test_every_result_section_is_either_instrumented_or_listed` fails when a
section is added or renamed, so extending the README forces a decision about
its numbers instead of quietly widening the gap. Sections go in as their
experiments learn to write logs, cheapest script first: §§1 and 9 arrived
together, then §§4 to 7, all of whose scripts finish in seconds, then §§3 and 8.

**Three drifted cells so far, and all three are the same mistake.** Every one
is a number rounded once by the script and then rounded again by hand, in the
direction that flattered the section:

* §9 gave the multi-start fit a lengthscale of 1.29, which is the *signal-mode*
  fit's value. `multistart.py` prints three decimals, and 1.285 rounded up by
  hand becomes 1.29 while the 1.2845 behind it goes down to 1.28. The two rows
  are separate Adam runs that land in the same basin, and the table presented
  them as landing on identical parameters.
* §5's two-stage fit covered 0.965 on the noisy half, printed at three decimals
  and typed as 0.96.
* §4's n=100 max|dstd| read 1.6e-10 for a measured 1.6512e-10.

The fix in each case is to quote the precision the script prints, not to nudge
the last digit, because a table written to one digit fewer than the run reports
invites the same error again. §§1, 3, 6 and 7 came back clean.

§8 was a different kind of miss. Its cells were all right, and the sentence
under its table was not: "at n=140 the two are indistinguishable to three
decimals", beside a row reading 0.110 / 0.112 and -0.868 / -0.848. No n in the
sweep satisfies it. The sentence now quotes the smooth-region RMSE gaps, which
`test_section_8_the_gap_is_paid_in_data` checks.

§15 was §8's kind of miss, twice. All 36 of its table cells came back clean and
two of its sentences did not. One set the 2D density shift "against 1D's
-0.150", a number §11 never measured: logs/sparse.json holds 36 of 64 inducing
points in the fast half and 25 of 64 under the skew, which is -0.172, and the
-0.150 was 56% minus 41%, the second of which comes from a docstring older than
the run. The other said "all three frozen placements are still stuck at 1222"
two paragraphs under a table whose k-means cell reads 1171.38. Both are fixed
in the README, and two tests hold them there:
`test_section_15_density_shift_and_the_1d_shift_it_is_set_against` and
`test_section_15_the_flat_column_is_the_basin_seen_from_the_sparse_side`.

Where a column is not the kind of thing a stored number can pin, this file says
so instead of asserting it: §4's residues move with the BLAS and its
milliseconds with the machine, so the timings are not logged at all and the
claim under test is "every residue below 1e-9" rather than the digits. See
`test_section_4_parity_residues_are_below_the_claimed_order`.

§14 is the one section left, for a stronger version of the same reason. Nearly
everything it quotes is wall clock or peak RSS, and the section itself measured
RSS at a 42% spread across five runs of one idle machine. What a log could hold
is the traced NumPy-bytes column and the 24 n^2 law fitted to it. Those repeat
run to run but belong to the NumPy build (3.00 copies of the Gram matrix on
2.5.0, 2.03 on 2.0.2), so that log would need the excuse in `reproduce.sh` that
§4's has, and until it exists `tests/test_bench.py` carries the portable form
of the claim: an n^2 law, and two or three copies.

Pure stdlib plus numpy (which the whole suite already needs), so this runs
wherever the rest of the tests do. No matplotlib, no experiment imports.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
README = (ROOT / "README.md").read_text()

# Which result section each committed log backs. Keys are log stems; values are
# the "### N." the section heading opens with.
INSTRUMENTED = {
    "validate": "1.",
    "co2": "2.",
    "ntk_experiments": "3.",
    "sklearn_parity": "4.",
    "heteroscedastic": "5.",
    "ard": "6.",
    "spatial2d": "7.",
    "gibbs_kernel": "8.",
    "multistart": "9.",
    "rff": "10.",
    "sparse": "11.",
    "fitc": "12.",
    "rff_vs_sparse": "13.",
    "sparse2d": "15.",
    "laplace": "16.",
    "ep": "17.",
}

# Logs that back a Limitations bullet rather than a result section.
LIMITATIONS_ONLY = {"svgp", "svgp_large_n", "svgp_drift"}

# Second logs behind a section that INSTRUMENTED already counts once.
SECOND_LOGS = {"co2_second_window": "2.", "co2_rolling": "2.",
               "co2_select": "2.", "co2_average": "2."}

# The sections whose experiments do not write a log yet. Listed, not silent:
# the test below pins this against the README's own headings.
NOT_YET = [
    "14.",
]


# -- reading the README ------------------------------------------------------

def section(number: str) -> str:
    """The text of the `### <number> ...` result section."""
    parts = re.split(r"^### ", README, flags=re.M)
    hits = [p for p in parts if p.startswith(number + " ")]
    assert len(hits) == 1, f"'### {number}' matched {len(hits)} sections"
    return hits[0]


def cells(text: str, row_starts_with: str) -> list[str]:
    """The cells of the one markdown table row beginning with the given label.

    Bold markers and the non-breaking minus the README uses for negative
    numbers (U+2212, not a hyphen) are stripped here, so a caller compares
    numbers rather than typography.
    """
    rows = [
        ln for ln in text.splitlines()
        if ln.startswith("|") and ln.lstrip("| ").startswith(row_starts_with)
    ]
    assert len(rows) == 1, (
        f"{row_starts_with!r} begins {len(rows)} table rows, expected 1"
    )
    # Split on unescaped pipes only: a label like `\|excess kurtosis\|` is
    # one cell, not three.
    out = [c.strip().replace("**", "").replace("−", "-")
           for c in re.split(r"(?<!\\)\|", rows[0].strip().strip("|"))]
    return out


def quoted(text: str, pattern: str) -> str:
    """The one capture group of `pattern` in `text` (a tuple, if it has several)."""
    hits = re.findall(pattern, text)
    assert len(hits) == 1, f"{pattern!r} matched {len(hits)} times, expected 1"
    return hits[0]


# The README spells small counts out ("two of the four starts", "seven orders
# of magnitude"), and a count typed as a word drifts the way a digit does.
SPELLED = {word: k for k, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen".split())}


def assert_rounds_to(measured: float, printed: str, what: str) -> None:
    """The README's rounded number is what the measurement rounds to.

    Checking a tolerance would accept 0.0165 printed as 0.016; checking the
    rounding does not. The decimals come from the printed string, so the test
    holds the README to the precision it chose to claim.
    """
    printed = printed.strip()
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    assert round(float(measured), decimals) == float(printed), (
        f"{what}: README prints {printed}, the log holds {measured!r}, which "
        f"rounds to {round(float(measured), decimals)} at {decimals} dp"
    )


def assert_formats_to(measured: float, printed: str, what: str) -> None:
    """Same idea as ``assert_rounds_to``, for a number written as 1.7e-10.

    ``assert_rounds_to`` counts decimals after the point, which is meaningless
    in scientific notation ("1.7e-10" would read as five). Here the printed
    string fixes the significant digits and the measurement is reformatted the
    same way, which is how the cell was produced in the first place.
    """
    mantissa = printed.strip().split("e")[0]
    sig = len(mantissa.split(".")[1]) if "." in mantissa else 0
    formatted = f"{float(measured):.{sig}e}"
    assert formatted == printed.strip(), (
        f"{what}: README prints {printed}, the log holds {measured!r}, which "
        f"formats to {formatted}"
    )


def log(name: str) -> dict:
    path = LOGS / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is not present; run its experiment")
    return json.loads(path.read_text())


# -- Sec. 1: is the uncertainty real? (experiments/validate.py) --------------

def test_section_1_calibration_at_the_nominal_95_level():
    cal = log("validate")["calibration"]
    body = section("1.")
    assert_rounds_to(
        cal["coverage_at_nominal_95"],
        cells(body, "empirical coverage")[1],
        "Sec. 1 empirical coverage at nominal 95%",
    )
    # "On 40 functions drawn from a known Matern prior" -- and 100 held-out
    # latents per function, which is where the z-score count comes from.
    assert int(quoted(body, r"On (\d+) functions drawn")) == cal["n_functions"]
    assert cal["n_zscores"] == cal["n_functions"] * 100


def test_section_1_calibration_curve_tracks_the_diagonal():
    """The claim the figure makes, as a number rather than a picture.

    "nominal q% intervals should cover q%, *for every* q, not just 95%" is the
    section's actual assertion; the single table cell above only pins q = 95.
    The measured worst deviation across the 40-point nominal grid is 0.030.
    """
    cal = log("validate")["calibration"]
    nominal = np.asarray(cal["curve_nominal"])
    empirical = np.asarray(cal["curve_empirical"])
    assert nominal.shape == empirical.shape
    assert abs(empirical - nominal).max() < 0.05, (
        "the reliability curve no longer tracks the diagonal, which §1's "
        f"'for every q' claim rests on (worst gap {abs(empirical - nominal).max():.3f})"
    )


def test_section_1_hyperparameter_recovery_table():
    rec = log("validate")["recovery"]
    body = section("1.")
    assert int(quoted(body, r"over (\d+) replicate datasets")) == rec["n_replicates"]
    for row, key in (
        (r"$\sigma_f^2$", "s2"),
        (r"$\ell$", "l"),
        (r"$\sigma_n^2$", "noise_var"),
    ):
        _, truth, median = cells(body, row)
        assert float(truth) == rec["truth"][key], (
            f"Sec. 1 quotes a truth of {truth} for {key}, the run generated "
            f"data from {rec['truth'][key]}"
        )
        assert_rounds_to(rec["median"][key], median,
                         f"Sec. 1 median ML-II estimate of {key}")


# -- Sec. 2: Mauna Loa CO2 (experiments/co2.py) -----------------------------

CO2_ROWS = (
    ("ML-II, trend + season + short", "base"),
    ("ML-II, + RationalQuadratic", "rq"),
    ("ML-II, + RBF", "rbf"),
    ("ML-II, + Linear", "base_lin"),
    ("ML-II, + RQ + Linear", "rq_lin"),
    ("ML-II, + Quadratic trend", "base_quad"),
    ("ML-II, + RQ + Quadratic trend", "rq_quad"),
)


def unit(cell: str, suffix: str) -> str:
    assert cell.endswith(suffix), f"{cell!r} does not end in {suffix!r}"
    return cell[: -len(suffix)].strip()


def test_section_2_hand_set_row():
    ref = log("co2")["handset"]
    _, lml, rmse, cover, trend = cells(section("2."), "hand-set init")
    assert lml == "-"
    assert_rounds_to(ref["rmse"], unit(rmse, "ppm"), "Sec. 2 hand-set RMSE")
    assert_rounds_to(ref["cover"], cover, "Sec. 2 hand-set coverage")
    assert_rounds_to(ref["trend_l"], unit(trend, "yr"), "Sec. 2 hand-set trend l")


@pytest.mark.parametrize("row, arm", CO2_ROWS)
def test_section_2_ml_ii_rows(row, arm):
    a = log("co2")["arms"][arm]
    _, lml, rmse, cover, trend = cells(section("2."), row)
    init, best = (x.strip() for x in lml.split("→"))
    assert_rounds_to(a["lml0"], init, f"Sec. 2 {arm} initial LML")
    assert_rounds_to(a["lml"], best, f"Sec. 2 {arm} best LML")
    assert_rounds_to(a["rmse"], unit(rmse, "ppm"), f"Sec. 2 {arm} RMSE")
    assert_rounds_to(a["cover"], cover, f"Sec. 2 {arm} coverage")
    assert_rounds_to(a["trend_l"], unit(trend, "yr"), f"Sec. 2 {arm} trend l")


def test_section_2_the_data_and_the_split():
    c = log("co2")
    assert_rounds_to(c["horizon"], quoted(section("2."), r"\(([\d.]+) years the model"),
                     "Sec. 2 held-out horizon")
    head = README.split("## Problem")[0]
    assert int(quoted(head, r"CO₂, (\d+) monthly means")) == c["n_obs"]
    first, last = quoted(head, r"monthly means \((\d{4}–\d{4})\)").split("–")
    assert (int(first), int(last)) == (int(c["t_min"]), int(c["t_max"]))
    # "fourteen free hyperparameters": thirteen in the kernel plus the noise.
    n_free = SPELLED[quoted(head, r"whose\s+(\w+) free hyperparameters")]
    assert n_free == c["full_fit"]["n_free"] == len(c["full_fit"]["theta"]) + 1


def test_section_2_the_runs_are_converged_at_800_steps():
    """"the last quarter of the run is worth +0.04 nats or less in every arm".

    It read +0.02 until this file existed; the RQ arm's last quarter is
    +0.027. The RQ + Linear arm, added later, is the slowest at +0.036.
    """
    arms = log("co2")["arms"]
    claim = quoted(section("2."), r"worth \$\+([\d.]+)\$\s+nats or less")
    worst = max(a["last_quarter"] for a in arms.values())
    assert_rounds_to(worst, claim, "Sec. 2 largest last-quarter LML gain")


def test_section_2_ratios_and_gaps_in_the_prose():
    c = log("co2")
    base, rq, rbf, ref = (c["arms"]["base"], c["arms"]["rq"], c["arms"]["rbf"],
                          c["handset"])
    body = section("2.")
    assert_rounds_to(base["rmse"] / rq["rmse"],
                     quoted(body, r"RMSE falls ([\d.]+)×"), "Sec. 2 RMSE ratio")
    assert_rounds_to(100 * abs(rbf["rmse"] - rq["rmse"]) / rq["rmse"],
                     quoted(body, r"(\d+)% from RQ's"), "Sec. 2 RQ-vs-RBF RMSE gap")
    assert_rounds_to(rq["lml"] - rbf["lml"],
                     quoted(body, r"preferring\s+RQ\s+by\s+([\d.]+)\s+nats"),
                     "Sec. 2 evidence margin for RQ")
    assert_rounds_to(100 * rq["cover"], quoted(body, r"covers (\d+)% of"),
                     "Sec. 2 best ML-II coverage")
    assert_rounds_to(100 * ref["cover"], quoted(body, r"hand-set kernel's\s+(\d+)%"),
                     "Sec. 2 hand-set coverage in prose")
    # "closes 87% of the RMSE gap ... about a quarter of the coverage gap
    # (0.09 → 0.32 against a nominal 0.95)". It read "about two-thirds" and
    # "none of the coverage gap" until this file existed.
    closed = (base["rmse"] - rq["rmse"]) / (base["rmse"] - ref["rmse"])
    assert_rounds_to(100 * closed, quoted(body, r"closes (\d+)% of the RMSE"),
                     "Sec. 2 share of the RMSE gap closed")
    cov_closed = (rq["cover"] - base["cover"]) / (0.95 - base["cover"])
    assert 0.2 < cov_closed < 0.3, f"'about a quarter' of the coverage gap: {cov_closed:.3f}"
    pair = re.findall(r"\((0\.\d+) → (0\.\d+)\s+against a nominal 0\.95\)", body)
    assert len(pair) == 1
    assert_rounds_to(base["cover"], pair[0][0], "Sec. 2 base coverage in prose")
    assert_rounds_to(rq["cover"], pair[0][1], "Sec. 2 RQ coverage in prose")
    # Limitations repeats the ratio and the coverage.
    lim = README.split("## Limitations")[1].split("\n## ")[0]
    assert_rounds_to(base["rmse"] / rq["rmse"],
                     quoted(lim, r"hold-out RMSE falls ([\d.]+)×"), "Limitations RMSE ratio")
    assert_rounds_to(100 * rq["cover"], quoted(lim, r"still covers (\d+)% of"),
                     "Limitations coverage")


def test_section_2_the_linear_trend_arms():
    c = log("co2")
    a, ref, body = c["arms"], c["handset"], section("2.")
    base, rq, bl, rl = a["base"], a["rq"], a["base_lin"], a["rq_lin"]
    assert_rounds_to(bl["lml"] - base["lml"],
                     quoted(body, r"raises the evidence by ([\d.]+) nats"),
                     "Sec. 2 evidence gain, base + Linear")
    assert_rounds_to(100 * (1 - bl["rmse"] / base["rmse"]),
                     quoted(body, r"cuts the RMSE by (\d+)%"),
                     "Sec. 2 RMSE cut, base + Linear")
    assert_rounds_to(bl["cover"], quoted(body, r"coverage stays at\s+([\d.]+\d)\."),
                     "Sec. 2 coverage, base + Linear")
    assert_rounds_to(bl["trend_l"], quoted(body, r"\*shorter\* still, (\d+) yr"),
                     "Sec. 2 trend l, base + Linear")
    gain = rl["lml"] - rq["lml"]
    assert_rounds_to(gain, quoted(body, r"The evidence moves ([\d.]+) nats"),
                     "Sec. 2 evidence gain, RQ + Linear")
    assert_rounds_to(rl["rmse"], quoted(body, r"RMSE is ([\d.]+) against 3\.19"),
                     "Sec. 2 RMSE, RQ + Linear")
    assert_rounds_to(rl["cover"], quoted(body, r"from 0\.32 to ([\d.]+\d)\. The mean"),
                     "Sec. 2 coverage, RQ + Linear")
    # "All of these models forecast too low, the two RQ fits by the same 2.8,
    # which is most of their RMSE."
    low = quoted(body, r"by the same ([\d.]+) ppm")
    for arm in (rq, rl):
        assert_rounds_to(arm["bias"], low, "Sec. 2 mean signed error")
        assert arm["bias"] ** 2 > 0.75 * arm["rmse"] ** 2
    assert min(x["bias"] for x in [*a.values(), ref]) > 0
    sds = re.findall(r"goes from ([\d.]+) to ([\d.]+) ppm", body)
    assert len(sds) == 1
    assert_rounds_to(rq["mean_sd"], sds[0][0], "Sec. 2 predictive sd, RQ")
    assert_rounds_to(rl["mean_sd"], sds[0][1], "Sec. 2 predictive sd, RQ + Linear")
    assert_rounds_to(ref["bias"], quoted(body, r"is low by ([\d.]+) ppm"),
                     "Sec. 2 hand-set mean signed error")
    assert_rounds_to(ref["mean_sd"], quoted(body, r"because its sd is ([\d.]+\d)\."),
                     "Sec. 2 hand-set predictive sd")
    lim = README.split("## Limitations")[1].split("\n## ")[0]
    assert_rounds_to(100 * rl["cover"], quoted(lim, r"lifts that coverage to (\d+)%"),
                     "Limitations coverage with a linear term")


def test_section_2_the_quadratic_trend_arms():
    c = log("co2")
    a, ref, body = c["arms"], c["handset"], section("2.")
    rq, rl, bq, rqq = a["rq"], a["rq_lin"], a["base_quad"], a["rq_quad"]
    others = [v for k, v in a.items() if not k.endswith("_quad")]
    # "about 0.8 ppm/yr in the 1960s, about 2.0 in the decade before the
    # split": least-squares slopes of the committed series, not of any fit.
    raw = np.loadtxt(ROOT / "data" / "co2_mm_mlo.txt", comments="#")
    t, ppm = raw[raw[:, 3] > 0, 2], raw[raw[:, 3] > 0, 3]
    early, late = quoted(body, r"about ([\d.]+) ppm/yr in\s+the 1960s, "
                               r"about ([\d.]+) in the decade before")
    for (lo, hi), printed in (((1960, 1970), early), ((2005, 2015), late)):
        m = (t >= lo) & (t < hi)
        assert_rounds_to(np.polyfit(t[m], ppm[m], 1)[0], printed,
                         f"Sec. 2 rise rate {lo}-{hi}")
    # "ML-II beats the hand-set kernel on the hold-out for the first time".
    three, four, hand = quoted(
        body, r"([\d.]+) ppm on the three-term kernel and ([\d.]+) ppm on the\s+"
              r"RationalQuadratic composite, against ([\d.]+)\.")
    assert_rounds_to(bq["rmse"], three, "Sec. 2 RMSE, quadratic trend")
    assert_rounds_to(rqq["rmse"], four, "Sec. 2 RMSE, RQ + quadratic trend")
    assert_rounds_to(ref["rmse"], hand, "Sec. 2 hand-set RMSE in prose")
    assert max(bq["rmse"], rqq["rmse"]) < ref["rmse"] < min(x["rmse"] for x in others)
    # "The evidence agrees ... 3.7 nats above the previous best."
    assert rqq["lml"] == max(x["lml"] for x in a.values())
    assert rl["lml"] == max(x["lml"] for x in others)
    assert_rounds_to(rqq["lml"] - rl["lml"],
                     quoted(body, r"([\d.]+) nats above the previous best"),
                     "Sec. 2 evidence gain, RQ + quadratic trend")
    before, after = quoted(body, r"falls from ([\d.]+) to ([\d.]+) ppm, and coverage")
    assert_rounds_to(rq["bias"], before, "Sec. 2 mean signed error, RQ")
    assert_rounds_to(rqq["bias"], after, "Sec. 2 mean signed error, RQ + quadratic")
    cov = quoted(body, r"coverage rises to ([\d.]+)\s+and ([\d.]+)\.")
    assert_rounds_to(bq["cover"], cov[0], "Sec. 2 coverage, quadratic trend")
    assert_rounds_to(rqq["cover"], cov[1], "Sec. 2 coverage, RQ + quadratic trend")
    assert_rounds_to(100 * (bq["rmse"] / rqq["rmse"] - 1),
                     quoted(body, r"is now worth (\d+)%"),
                     "Sec. 2 what the medium-term term is worth with a quadratic")
    assert_rounds_to(bq["trend_l"], quoted(body, r"shrinks to a (\d+) yr lengthscale"),
                     "Sec. 2 trend l, quadratic trend")
    # "Both quadratic fits still run 1.7 ppm low, which is most of their RMSE,
    # and neither reaches the nominal 0.95 that the hand-set kernel does."
    low = quoted(body, r"still run ([\d.]+) ppm low")
    for arm in (bq, rqq):
        assert_rounds_to(arm["bias"], low, "Sec. 2 mean signed error, quadratic arms")
        assert arm["bias"] ** 2 > 0.75 * arm["rmse"] ** 2
        assert arm["cover"] < 0.95 < ref["cover"]
        # The convergence paragraph: these two arms ship at 2000 steps.
        assert arm["steps"] == 2000
    assert all(x["steps"] == 800 for x in others)
    assert "quadratic-trend arms run 2000 steps" in body
    # The paragraph about the model behind the hero figure.
    nats, ppm_gap = quoted(body, r"beats by ([\d.]+) nats and ([\d.]+) ppm")
    assert_rounds_to(rqq["lml"] - rq["lml"], nats, "Sec. 2 hero model's evidence lead")
    assert_rounds_to(rq["rmse"] - rqq["rmse"], ppm_gap, "Sec. 2 hero model's RMSE lead")
    # The hero fit is the RQ + quadratic composite: same parameter count as
    # its hold-out arm, same step budget, and converged by the same measure.
    full = c["full_fit"]
    assert full["n_free"] == len(rqq["theta"]) + 1 and full["steps"] == rqq["steps"]
    assert 0 <= full["last_quarter"] < 0.05
    assert int(quoted(body, r"refit on all (\d+) months")) == c["n_obs"]
    f = c["forecast_2039"]
    new, old, last = quoted(
        body, r"the new fit forecasts ([\d.]+) ppm and the old one\s+([\d.]+), "
              r"against ([\d.]+) over the last twelve observed months")
    assert_rounds_to(f["rq_quad"]["mean"], new, "Sec. 2 2039 mean, RQ + quadratic")
    assert_rounds_to(f["rq"]["mean"], old, "Sec. 2 2039 mean, RQ")
    assert_rounds_to(f["last_12_months"], last, "Sec. 2 last twelve observed months")
    hw_old, hw_new = quoted(body, r"from ±([\d.]+) ppm to ±([\d.]+)\.")
    assert_rounds_to(f["rq"]["half_width"], hw_old, "Sec. 2 2039 half-width, RQ")
    assert_rounds_to(f["rq_quad"]["half_width"], hw_new,
                     "Sec. 2 2039 half-width, RQ + quadratic")
    # "The 95% band changes more than the mean does."
    assert (f["rq"]["half_width"] - f["rq_quad"]["half_width"]
            > f["rq_quad"]["mean"] - f["rq"]["mean"] > 0)
    cov, low, again = quoted(
        body, r"covered (\d+)%\s+of held-out points on the 2015 split, not\s+95%, "
              r"and ran ([\d.]+) ppm low, and on the\s+2003 split it covered "
              r"all of them with a band several times its error\. "
              r"So ±([\d.]+)\s+is not a calibrated band")
    assert again == hw_new
    second = log("co2_second_window")
    hero2 = second["arms"]["rq_quad"]
    assert int(second["start"]) == 2003 and hero2["cover"] == 1.0
    assert hero2["mean_sd"] > 3 * hero2["rmse"]              # "several times"
    assert_rounds_to(100 * rqq["cover"], cov, "Sec. 2 hero model's hold-out coverage")
    assert_rounds_to(rqq["bias"], low, "Sec. 2 hero model's hold-out bias")
    lim = README.split("## Limitations")[1].split("\n## ")[0]
    lim_rmse, lim_hand, lim_cov = quoted(
        lim, r"moves the forecast: ([\d.]+)\s+ppm against the hand-set ([\d.]+), "
             r"with (\d+)% coverage")
    assert_rounds_to(rqq["rmse"], lim_rmse, "Limitations RMSE, RQ + quadratic")
    assert_rounds_to(ref["rmse"], lim_hand, "Limitations hand-set RMSE")
    assert_rounds_to(100 * rqq["cover"], lim_cov, "Limitations coverage, RQ + quadratic")
    assert_rounds_to(f["rq_quad"]["half_width"],
                     quoted(lim, r"figure's ±([\d.]+)\s+ppm for 2039"),
                     "Limitations 2039 half-width")


def test_section_2_the_fitted_scale_mixture_at_a_20_year_lag():
    """The sentence used to quote 1.7%, which is the hand-set RQ at 20 yr
    (0.0115 / 0.66, the walkthrough's number), not the fitted one whose
    difference the evidence is said to see. Fitted, alpha falls to 0.098 and
    the 20-year share is 55%."""
    c = log("co2")
    body = section("2.")
    alpha = c["arms"]["rq"]["theta"][8]
    assert_rounds_to(alpha, quoted(body, r"falls from 0\.78\s+to\s+([\d.]+), a very"),
                     "Sec. 2 fitted RQ alpha")
    assert_rounds_to(100 * c["lag20_share"]["rq"],
                     quoted(body, r"still carries (\d+)% of its own\s+variance"),
                     "Sec. 2 fitted RQ share at a 20-yr lag")
    assert_formats_to(c["lag20_share"]["rbf"],
                      quoted(body, r"fitted RBF carries \$(\d)\\times10\^\{-10\}\$")
                      + "e-10", "Sec. 2 fitted RBF share at a 20-yr lag")


def test_section_2_kernel_walkthrough_readings():
    w = log("co2")["walkthrough"]
    body = section("2.")
    assert_rounds_to(w["prior_var"], quoted(body, r"= ([\d.]+)`\s+ppm²"),
                     "Sec. 2 prior variance")
    assert_rounds_to(w["seasonal"]["0.5"], quoted(body, r"`4\.0 → ([\d.]+)`"),
                     "Sec. 2 seasonal at half a year")
    assert_rounds_to(w["seasonal"]["1"], quoted(body, r"in phase \(`≈ ([\d.]+)`\)"),
                     "Sec. 2 seasonal at one year")
    assert_rounds_to(w["seasonal"]["10"], quoted(body, r"still `≈ ([\d.]+)`"),
                     "Sec. 2 seasonal at ten years")
    assert_rounds_to(w["short"]["1"], quoted(body, r"falls from\s+`([\d.]+)` at one year"),
                     "Sec. 2 Matern at one year")
    assert_rounds_to(w["short"]["3"], quoted(body, r"`([\d.]+)` at three"),
                     "Sec. 2 Matern at three years")
    assert_rounds_to(w["medium"]["1"], quoted(body, r"`0\.66 → ([\d.]+)` at a year"),
                     "Sec. 2 RQ init at one year")
    assert_rounds_to(w["medium"]["5"], quoted(body, r"`([\d.]+)` at five"),
                     "Sec. 2 RQ init at five years")
    assert_rounds_to(w["medium"]["20"], quoted(body, r"still `([\d.]+)` at\s+\*\*twenty"),
                     "Sec. 2 RQ init at twenty years")
    assert_rounds_to(w["medium_rbf_log"], quoted(body, r"\$e\^\{(-\d+)\}\$"),
                     "Sec. 2 RBF log-share at twenty years")


# -- Sec. 2, second hold-out window (experiments/co2_second_window.py) -------

CO2_SECOND_ROWS = (
    ("trend + season + short", "base"),
    ("+ RationalQuadratic", "rq"),
    ("+ RBF", "rbf"),
    ("+ Linear", "base_lin"),
    ("+ RQ + Linear", "rq_lin"),
    ("+ Quadratic trend", "base_quad"),
    ("+ RQ + Quadratic trend", "rq_quad"),
)
NO_CURVATURE = ("base", "rq", "rbf", "base_lin", "rq_lin")


def second_window_text() -> str:
    """Sec. 2 from the second-window paragraph to the end of its caveats."""
    body = section("2.")
    start = body.index("**The same seven fits on a second window")
    return body[start:body.index("**Seven forecast origins")]


def test_section_2_second_window_is_the_first_one_rolled_back():
    c, w = log("co2"), log("co2_second_window")
    assert w["end"] == 2015.0 and w["horizon"] == c["horizon"]
    assert w["start"] == w["end"] - w["horizon"]
    assert w["n_train"] + w["n_test"] == c["n_train"]
    text = second_window_text()
    months, start = quoted(text, r"fit on the (\d+) months before\s+([\d.]+),")
    assert int(months) == w["n_train"]
    assert_rounds_to(w["start"], start, "second window start")
    n_test, end = quoted(text, r"forecast the (\d+) months from there to (\d+)\.")
    assert int(n_test) == w["n_test"] and float(end) == w["end"]
    # Same step counts as the first window's arms, which is the claim
    # "step counts are imported unchanged".
    for arm, a in w["arms"].items():
        assert a["steps"] == c["arms"][arm]["steps"], arm


def test_section_2_second_window_hand_set_row():
    ref = log("co2_second_window")["handset"]
    _, lml, rmse, cover, trend = cells(second_window_text(), "not optimized")
    assert lml == "-"
    assert_rounds_to(ref["rmse"], unit(rmse, "ppm"), "second window hand-set RMSE")
    assert_rounds_to(ref["cover"], cover, "second window hand-set coverage")
    assert trend == cells(section("2."), "hand-set init")[4]


@pytest.mark.parametrize("row, arm", CO2_SECOND_ROWS)
def test_section_2_second_window_ml_ii_rows(row, arm):
    a = log("co2_second_window")["arms"][arm]
    _, lml, rmse, cover, trend = cells(second_window_text(), row)
    init, best = (x.strip() for x in lml.split("→"))
    assert_rounds_to(a["lml0"], init, f"second window {arm} initial LML")
    assert_rounds_to(a["lml"], best, f"second window {arm} best LML")
    assert_rounds_to(a["rmse"], unit(rmse, "ppm"), f"second window {arm} RMSE")
    assert_rounds_to(a["cover"], cover, f"second window {arm} coverage")
    assert_rounds_to(a["trend_l"], unit(trend, "yr"), f"second window {arm} trend l")


def test_section_2_second_window_what_carries_over():
    w = log("co2_second_window")
    arms, ref = w["arms"], w["handset"]
    bq, rqq, rq, rbf, rl = (arms[k] for k in
                            ("base_quad", "rq_quad", "rq", "rbf", "rq_lin"))
    text = second_window_text()
    lo, hi, hand, best = quoted(
        text, r"to ([\d.]+) and ([\d.]+) ppm, against ([\d.]+)\s+for the "
              r"hand-set kernel and ([\d.]+) for the best fit without")
    assert_rounds_to(bq["rmse"], lo, "second window quadratic RMSE")
    assert_rounds_to(rqq["rmse"], hi, "second window RQ + quadratic RMSE")
    assert_rounds_to(ref["rmse"], hand, "second window hand-set RMSE")
    assert_rounds_to(min(arms[k]["rmse"] for k in NO_CURVATURE), best,
                     "second window best RMSE without curvature")
    b1, b2 = quoted(text, r"signed errors are −([\d.]+) and −([\d.]+) ppm")
    assert_rounds_to(-bq["bias"], b1, "second window quadratic bias")
    assert_rounds_to(-rqq["bias"], b2, "second window RQ + quadratic bias")
    others = [ref["bias"]] + [arms[k]["bias"] for k in NO_CURVATURE]
    lo, hi = quoted(text, r"every other row is between ([\d.]+)\s+and ([\d.]+) ppm low")
    assert_rounds_to(min(others), lo, "second window smallest low bias")
    assert_rounds_to(max(others), hi, "second window largest low bias")
    # "The evidence puts the RationalQuadratic one first again": on both logs.
    for c in (w, log("co2")):
        assert max(c["arms"], key=lambda k: c["arms"][k]["lml"]) == "rq_quad"
    assert_rounds_to(rqq["lml"] - max(arms[k]["lml"] for k in NO_CURVATURE),
                     quoted(text, r"first again, ([\d.]+)\s+nats above"),
                     "second window evidence margin")
    assert_rounds_to(rq["lml"] - rbf["lml"],
                     quoted(text, r"RationalQuadratic on ([\d.]+) fewer nats"),
                     "second window RQ over RBF evidence")
    assert abs(rbf["rmse"] - rq["rmse"]) < 0.03 * rq["rmse"]   # "as well as"
    sd0, sd1, c0, c1 = quoted(
        text, r"the sd goes from\s+([\d.]+) to ([\d.]+) ppm and coverage "
              r"from ([\d.]+) to ([\d.]+),")
    assert_rounds_to(rq["mean_sd"], sd0, "second window RQ sd")
    assert_rounds_to(rl["mean_sd"], sd1, "second window RQ + Linear sd")
    assert_rounds_to(rq["cover"], c0, "second window RQ coverage")
    assert_rounds_to(rl["cover"], c1, "second window RQ + Linear coverage")
    assert rl["rmse"] > rq["rmse"]                          # "gets worse"


def test_section_2_second_window_what_does_not_carry_over():
    c, w = log("co2"), log("co2_second_window")
    arms, ref = w["arms"], w["handset"]
    text = second_window_text()
    # "All seven optimized rows are below its 3.91 ppm"; on the first split
    # the opposite held for every arm without a curvature term.
    hand, base = quoted(text, r"below its ([\d.]+) ppm, the three-term kernel "
                              r"among them at ([\d.]+),")
    assert SPELLED[quoted(text, r"All (\w+) optimized rows").lower()] == len(arms)
    assert all(a["rmse"] < ref["rmse"] for a in arms.values())
    assert all(c["arms"][k]["rmse"] > c["handset"]["rmse"] for k in NO_CURVATURE)
    assert_rounds_to(ref["rmse"], hand, "second window hand-set RMSE")
    assert_rounds_to(arms["base"]["rmse"], base, "second window base RMSE")
    here, there = quoted(text, r"grows to (\d+) yr here where it shrank to (\d+)")
    assert_rounds_to(arms["base"]["trend_l"], here, "second window base trend l")
    assert_rounds_to(c["arms"]["base"]["trend_l"], there, "first window base trend l")
    first_cov, cov, sd, sd_first, low = quoted(
        text, r"kernel's ([\d.]+) coverage belonged to that split too: here "
              r"it is\s+([\d.]+), with the same predictive sd \(([\d.]+) "
              r"against ([\d.]+) ppm\) around a forecast\s+that is ([\d.]+) ppm low")
    assert_rounds_to(c["handset"]["cover"], first_cov, "first window hand-set coverage")
    assert_rounds_to(ref["cover"], cov, "second window hand-set coverage")
    assert_rounds_to(ref["mean_sd"], sd, "second window hand-set sd")
    assert_rounds_to(c["handset"]["mean_sd"], sd_first, "first window hand-set sd")
    assert_rounds_to(ref["bias"], low, "second window hand-set bias")
    # "every kernel here whose trend cannot accelerate forecasts low ... and
    # the two that can are the best two rows of both tables".
    for d in (c, w):
        assert d["handset"]["bias"] > 0
        assert all(d["arms"][k]["bias"] > 0 for k in NO_CURVATURE)
        worst_quad = max(d["arms"][k]["rmse"] for k in ("base_quad", "rq_quad"))
        assert worst_quad < d["handset"]["rmse"]
        assert worst_quad < min(d["arms"][k]["rmse"] for k in NO_CURVATURE)


def test_section_2_second_window_calibration_and_convergence():
    c, w = log("co2"), log("co2_second_window")
    arms = w["arms"]
    bq, rqq = arms["base_quad"], arms["rq_quad"]
    text = second_window_text()
    c1, c2 = quoted(text, r"quadratic fits covered ([\d.]+) and ([\d.]+) of the")
    assert_rounds_to(c["arms"]["base_quad"]["cover"], c1, "first window quadratic coverage")
    assert_rounds_to(c["arms"]["rq_quad"]["cover"], c2, "first window RQ + quadratic coverage")
    assert bq["cover"] == rqq["cover"] == 1.0               # "cover all of this one"
    r1, r2 = quoted(text, r"predictive sd ([\d.]+) and ([\d.]+)\s+times their RMSE")
    assert_rounds_to(bq["mean_sd"] / bq["rmse"], r1, "second window quadratic sd / RMSE")
    assert_rounds_to(rqq["mean_sd"] / rqq["rmse"], r2, "second window RQ + quadratic sd / RMSE")
    assert_rounds_to(rqq["last_quarter"],
                     quoted(text, r"last quarter is worth ([\d.]+) nats"),
                     "second window RQ + quadratic last quarter")
    rest = [arms[k]["last_quarter"] for k in ("base", "rq", "rbf", "base_lin")]
    bound = float(quoted(text, r"arms\s+gain under ([\d.]+) nats"))
    assert bound - 0.001 < max(rest) < bound   # a bound, and not a loose one
    # The fitted prior sd on the parabola's coefficient, last slot of theta.
    fitted = quoted(text, r"ML-II moves it to ([\d.]+) on both splits")
    for d in (c, w):
        for k in ("base_quad", "rq_quad"):
            assert_rounds_to(math.sqrt(d["arms"][k]["theta"][-1]), fitted,
                             f"fitted curvature sd, {k}")


def test_limitations_co2_bullet_quotes_the_second_window():
    c, w = log("co2"), log("co2_second_window")
    lim = README.split("## Limitations / next")[1].split("## References")[0]
    r1, r2, hand = quoted(lim, r"best, at ([\d.]+) and ([\d.]+) ppm against "
                               r"the hand-set ([\d.]+),")
    assert_rounds_to(w["arms"]["base_quad"]["rmse"], r1, "Limitations quadratic RMSE")
    assert_rounds_to(w["arms"]["rq_quad"]["rmse"], r2, "Limitations RQ + quadratic RMSE")
    assert_rounds_to(w["handset"]["rmse"], hand, "Limitations hand-set RMSE")
    first, second = quoted(lim, r"hand-set kernel's (\d+)% coverage falls to (\d+)%")
    assert_rounds_to(100 * c["handset"]["cover"], first, "Limitations first coverage")
    assert_rounds_to(100 * w["handset"]["cover"], second, "Limitations second coverage")
    assert_rounds_to(w["start"], quoted(lim, r"fit before ([\d.]+),"),
                     "Limitations second window start")
    # "too narrow on one split and too wide on the other", for the headline kernel.
    assert c["arms"]["rq_quad"]["cover"] < 0.95 < w["arms"]["rq_quad"]["cover"]


# -- Sec. 2, seven forecast origins (experiments/co2_rolling.py) -------------

ROLLING_COLUMNS = ("handset", "base", "rq", "base_quad", "rq_quad")


def rolling_text() -> str:
    body = section("2.")
    start = body.index("**Seven forecast origins, and the curvature term")
    return body[start:body.index("**Choosing the kernel by past forecasts")]


def rolling_rows() -> dict:
    """{origin as printed: {column: scores}}, the hand-set kernel included."""
    return {f"{o['start']:.1f}": {"handset": o["handset"], **o["arms"]}
            for o in log("co2_rolling")["origins"]}


def test_section_2_rolling_origins_repeat_the_two_logged_splits():
    """Origins 0 and 2 are the splits co2.py and co2_second_window.py ran.

    Same data, kernels, inits and step counts, so every shared arm has to
    agree. The RationalQuadratic arm runs longer here and may only move by
    what the README says it moves by.
    """
    origins = log("co2_rolling")["origins"]
    moved = float(quoted(rolling_text(), r"moves its RMSE by at most ([\d.]+)\s+ppm"))
    for o, name in ((origins[0], "co2"), (origins[2], "co2_second_window")):
        ref = log(name)
        assert o["n_train"] == ref["n_train"]
        for key in ("rmse", "cover", "bias", "mean_sd"):
            assert o["handset"][key] == pytest.approx(ref["handset"][key], rel=1e-9)
            for arm in ("base", "base_quad", "rq_quad"):
                assert o["arms"][arm]["steps"] == ref["arms"][arm]["steps"]
                assert o["arms"][arm][key] == pytest.approx(
                    ref["arms"][arm][key], rel=1e-9), (name, arm, key)
        assert o["arms"]["rq"]["steps"] == 2000 and ref["arms"]["rq"]["steps"] == 800
        assert abs(o["arms"]["rq"]["rmse"] - ref["arms"]["rq"]["rmse"]) <= moved
    # The coverage it moves, and the second window's corrected reading.
    pairs = quoted(rolling_text(), r"coverage from ([\d.]+) to ([\d.]+) and from "
                                   r"([\d.]+) to ([\d.]+)\. On shorter")
    logged = [log(n)["arms"]["rq"]["cover"] for n in ("co2", "co2_second_window")]
    here = [origins[k]["arms"]["rq"]["cover"] for k in (0, 2)]
    for value, printed in zip((logged[0], here[0], logged[1], here[1]), pairs):
        assert_rounds_to(value, printed, "RQ coverage at 800 and 2000 steps")
    rmse, cover = quoted(second_window_text(),
                         r"in the run below, it\s+reads ([\d.]+) ppm and ([\d.]+)\.")
    assert_rounds_to(origins[2]["arms"]["rq"]["rmse"], rmse, "second window converged RQ RMSE")
    assert_rounds_to(here[1], cover, "second window converged RQ coverage")


def test_section_2_rolling_origins_are_spaced_by_half_the_horizon():
    d = log("co2_rolling")
    origins, horizon = d["origins"], log("co2")["horizon"]
    assert SPELLED[quoted(rolling_text(), r"\*\*(\w+) forecast origins").lower()] \
        == len(origins)
    for k, o in enumerate(origins):
        assert o["start"] == pytest.approx(2015.0 - k * horizon / 2)
        assert o["end"] == pytest.approx(o["start"] + horizon)
    assert_rounds_to(horizon, quoted(rolling_text(), r"scoring the next ([\d.]+) years"),
                     "rolling horizon")
    assert_rounds_to(origins[-1]["start"],
                     quoted(rolling_text(), r"at a time, to ([\d.]+), refitting"),
                     "earliest origin")
    # The summary block is what the per-origin rows average to.
    for arm in ROLLING_COLUMNS:
        rows = [r[arm] for r in rolling_rows().values()]
        for key, sub in (("all", rows), ("disjoint", rows[::2])):
            s = d["summary"][arm][key]
            assert s["mean_rmse"] == pytest.approx(np.mean([r["rmse"] for r in sub]))
            assert s["worst_rmse"] == max(r["rmse"] for r in sub)
            assert s["mean_cover"] == pytest.approx(np.mean([r["cover"] for r in sub]))
            assert s["mean_lpd"] == pytest.approx(np.mean([r["lpd"] for r in sub]))


@pytest.mark.parametrize("k", range(7))
def test_section_2_rolling_table_row(k):
    o = log("co2_rolling")["origins"][k]
    origin = f"{o['start']:.1f}"
    row = cells(rolling_text(), origin)
    before, after = (x.strip() for x in row[1].split("→"))
    assert_rounds_to(o["growth_before"], before, f"growth before {origin}")
    assert_rounds_to(o["growth_heldout"], after, f"growth after {origin}")
    for arm, cell in zip(ROLLING_COLUMNS, row[2:]):
        rmse, cover = quoted(cell, r"^([\d.]+) \(([\d.]+)\)$")
        assert_rounds_to(rolling_rows()[origin][arm]["rmse"], rmse, f"{origin} {arm} RMSE")
        assert_rounds_to(rolling_rows()[origin][arm]["cover"], cover, f"{origin} {arm} coverage")


@pytest.mark.parametrize("label, key, over", [
    ("mean RMSE, all seven", "mean_rmse", "all"),
    ("mean RMSE, four disjoint", "mean_rmse", "disjoint"),
    ("worst RMSE", "worst_rmse", "all"),
    ("mean coverage", "mean_cover", "all"),
    ("mean log density, all seven", "mean_lpd", "all"),
    ("mean log density, four disjoint", "mean_lpd", "disjoint"),
])
def test_section_2_rolling_summary_row(label, key, over):
    summary = log("co2_rolling")["summary"]
    for arm, cell in zip(ROLLING_COLUMNS, cells(rolling_text(), label)[1:]):
        assert_rounds_to(summary[arm][over][key], cell, f"{label} {arm}")


def test_section_2_rolling_curvature_wins_on_average_and_fails_once():
    d, rows, text = log("co2_rolling"), rolling_rows(), rolling_text()
    s = d["summary"]
    ours, hand = quoted(text, r"lowest mean RMSE, ([\d.]+) ppm against ([\d.]+) for")
    assert_rounds_to(s["rq_quad"]["all"]["mean_rmse"], ours, "rolling mean RMSE")
    assert_rounds_to(s["handset"]["all"]["mean_rmse"], hand, "rolling hand-set mean RMSE")
    assert min(s, key=lambda a: s[a]["all"]["mean_rmse"]) == "rq_quad"
    below = [o for o, r in rows.items() if r["rq_quad"]["rmse"] <= r["handset"]["rmse"]]
    assert SPELLED[quoted(text, r"hand-set kernel at (\w+) origins of seven \(")] == len(below)
    tie = quoted(text, r"\(at ([\d.]+) the two\s+tie\)")
    assert abs(rows[tie]["rq_quad"]["rmse"] - rows[tie]["handset"]["rmse"]) < 0.005
    # The failure, and what sets that origin apart.
    where = quoted(text, r"But at ([\d.]+) both quadratic fits are the worst")
    bad = rows[where]
    assert set(sorted(bad, key=lambda a: bad[a]["rmse"])[-2:]) == {"base_quad", "rq_quad"}
    q1, q2, h, b1, b2, c1, c2 = quoted(
        text, r"worst rows, ([\d.]+) and ([\d.]+) ppm\s+against the hand-set "
              r"([\d.]+), forecasting ([\d.]+) and ([\d.]+) ppm too high with "
              r"coverage\s+([\d.]+) and ([\d.]+)\.")
    for arm, r, b, c in (("base_quad", q1, b1, c1), ("rq_quad", q2, b2, c2)):
        assert_rounds_to(bad[arm]["rmse"], r, f"{where} {arm} RMSE")
        assert_rounds_to(-bad[arm]["bias"], b, f"{where} {arm} overshoot")
        assert_rounds_to(bad[arm]["cover"], c, f"{where} {arm} coverage")
    assert_rounds_to(bad["handset"]["rmse"], h, f"{where} hand-set RMSE")
    slowed = [o for o in d["origins"] if o["growth_heldout"] < o["growth_before"]]
    assert [f"{o['start']:.1f}" for o in slowed] == [where]
    before, after = quoted(text, r"growth rate\s+fell, ([\d.]+) to ([\d.]+) ppm/yr")
    assert_rounds_to(slowed[0]["growth_before"], before, "growth before the slowdown")
    assert_rounds_to(slowed[0]["growth_heldout"], after, "growth after it")


def test_section_2_rolling_log_density_reverses_the_order():
    s, rows, text = log("co2_rolling")["summary"], rolling_rows(), rolling_text()
    h7, q7 = quoted(text, r"hand-set kernel first, (−[\d.]+) against (−[\d.]+) per month")
    q4, h4 = quoted(text, r"round, (−[\d.]+) against (−[\d.]+)\.")
    for arm, over, printed in (("handset", "all", h7), ("rq_quad", "all", q7),
                               ("rq_quad", "disjoint", q4), ("handset", "disjoint", h4)):
        assert_rounds_to(s[arm][over]["mean_lpd"], printed.replace("−", "-"),
                         f"rolling log density {arm} {over}")
    assert max(s, key=lambda a: s[a]["all"]["mean_lpd"]) == "handset"
    assert max(s, key=lambda a: s[a]["disjoint"]["mean_lpd"]) == "rq_quad"
    worst, where = quoted(text, r"quadratic fit scores (−[\d.]+) at ([\d.]+)\.")
    assert_rounds_to(rows[where]["rq_quad"]["lpd"], worst.replace("−", "-"),
                     "rolling worst log density")
    assert where not in list(rows)[::2]                      # "leave 1986.6 out"


def test_section_2_rolling_ml_ii_and_the_evidence():
    rows, text = rolling_rows(), rolling_text()
    n = SPELLED[quoted(text, r"worse than the hand-set kernel at (\w+)\s+origins of seven, for")]
    exceptions = set(quoted(text, r"same for both, ([\d.]+) and ([\d.]+), so"))
    for arm in ("base", "rq"):
        better = {o for o, r in rows.items() if r[arm]["rmse"] < r["handset"]["rmse"]}
        assert better == exceptions and len(rows) - len(better) == n, arm
    arms = ("base", "rq", "base_quad", "rq_quad")
    assert all(max(arms, key=lambda a: r[a]["lml"]) == "rq_quad" for r in rows.values())
    best = [min(arms, key=lambda a: r[a]["rmse"]) for r in rows.values()]
    assert best.count("rq_quad") == SPELLED[
        quoted(text, r"lowest\s+RMSE\s+of\s+the\s+four\s+at\s+(\w+)\.")]


def test_section_2_rolling_coverage():
    d, rows, text = log("co2_rolling"), rolling_rows(), rolling_text()
    s = d["summary"]
    hand, ours, lo, lo_at, hi, hi_at = quoted(
        text, r"hand-set kernel's\s+([\d.]+), and the kernel in the headline "
              r"figure averages ([\d.]+), from ([\d.]+) at ([\d.]+)\s+to "
              r"([\d.]+) at ([\d.]+)\. At")
    assert max(s, key=lambda a: s[a]["all"]["mean_cover"]) == "handset"
    assert_rounds_to(s["handset"]["all"]["mean_cover"], hand, "rolling hand-set coverage")
    assert_rounds_to(s["rq_quad"]["all"]["mean_cover"], ours, "rolling headline coverage")
    cov = {o: r["rq_quad"]["cover"] for o, r in rows.items()}
    assert min(cov, key=cov.get) == lo_at and max(cov, key=cov.get) == hi_at
    assert_rounds_to(cov[lo_at], lo, "rolling lowest coverage")
    assert_rounds_to(cov[hi_at], hi, "rolling highest coverage")
    where, g0, g1, low = quoted(
        text, r"\. At ([\d.]+) growth went from ([\d.]+) to ([\d.]+) ppm/yr and "
              r"every\s+kernel ran at least ([\d.]+) ppm low")
    o = next(o for o in d["origins"] if f"{o['start']:.1f}" == where)
    assert_rounds_to(o["growth_before"], g0, "growth before 1997.9")
    assert_rounds_to(o["growth_heldout"], g1, "growth after 1997.9")
    assert 0 <= min(r["bias"] for r in rows[where].values()) - float(low) < 0.1
    # The step-count note: what the shipped run used, and what it reached.
    where, reached = quoted(text, r"at ([\d.]+) it reads [\d.]+ ppm\s+at step 800 "
                                  r"and ([\d.]+) at\s+2000")
    assert_rounds_to(rows[where]["rq"]["rmse"], reached, "converged RQ RMSE")


def test_rolling_numbers_quoted_outside_its_own_paragraphs():
    s, rows, body = log("co2_rolling")["summary"], rolling_rows(), section("2.")
    assert_rounds_to(s["rq_quad"]["all"]["mean_cover"],
                     quoted(body, r"seven origins its kernel averages ([\d.]+)\s+coverage"),
                     "headline figure rolling coverage")
    assert SPELLED[quoted(body, r"tried further down, (\w+)\s+reproduce it")] == 5
    assert SPELLED[quoted(body, r"side with it\s+(\w+) times")] == 5
    base_loses = sum(r["base"]["rmse"] > r["handset"]["rmse"] for r in rows.values())
    assert base_loses == 5
    # "too narrow more often" than too wide, for both quadratic fits.
    for arm in ("base_quad", "rq_quad"):
        cov = [r[arm]["cover"] for r in rows.values()]
        assert sum(c < 0.95 for c in cov) > sum(c > 0.95 for c in cov)
    lim = README.split("## Limitations / next")[1].split("## References")[0]
    ours, hand, cover = quoted(
        lim, r"lowest mean RMSE, ([\d.]+) ppm against the\s+hand-set ([\d.]+), "
             r"and averages (\d+)% coverage")
    assert_rounds_to(s["rq_quad"]["all"]["mean_rmse"], ours, "Limitations rolling RMSE")
    assert_rounds_to(s["handset"]["all"]["mean_rmse"], hand, "Limitations hand-set RMSE")
    assert_rounds_to(100 * s["rq_quad"]["all"]["mean_cover"], cover, "Limitations coverage")
    bad, good, where = quoted(
        lim, r"growth slowed \(([\d.]+) ppm against ([\d.]+) at ([\d.]+)\)")
    assert_rounds_to(rows[where]["rq_quad"]["rmse"], bad, "Limitations slowdown RMSE")
    assert_rounds_to(rows[where]["handset"]["rmse"], good, "Limitations slowdown hand-set")
    assert s["rq_quad"]["all"]["mean_lpd"] < s["handset"]["all"]["mean_lpd"]


# -- Sec. 2, picking the kernel by past score (experiments/co2_select.py) -----

SELECT_ROWS = (
    ("evidence |", "evidence"),
    ("log density, 11.4 yr, latest", "full_lpd_latest"),
    ("log density, 11.4 yr, all past", "full_lpd_mean"),
    ("RMSE, 11.4 yr, latest", "full_rmse_latest"),
    ("RMSE, 11.4 yr, all past", "full_rmse_mean"),
    ("log density, 5.7 yr, latest", "half_lpd_latest"),
    ("log density, 5.7 yr, all past", "half_lpd_mean"),
    ("RMSE, 5.7 yr, latest", "half_rmse_latest"),
    ("RMSE, 5.7 yr, all past", "half_rmse_mean"),
    ("hand-set kernel, always", "always_handset"),
    ("best log density in hindsight", "hindsight_lpd"),
)
SELECT_RULES = [key for _, key in SELECT_ROWS if key.startswith(("full_", "half_"))]


def select_text() -> str:
    body = section("2.")
    start = body.index("**Choosing the kernel by past forecasts")
    return body[start:body.index("The forecast at the top of this README")]


@pytest.mark.parametrize("label, rule", SELECT_ROWS)
def test_section_2_selection_table_row(label, rule):
    row = cells(select_text(), label)
    for key, cell in zip(("mean_rmse", "mean_lpd", "mean_cover"), row[1:]):
        assert_rounds_to(log("co2_select")["rules"][rule]["five"][key], cell,
                         f"selection {rule} {key}")


def test_section_2_selection_never_looks_ahead():
    """Every pick, recomputed here from windows that closed by its origin."""
    d, rolling = log("co2_select"), log("co2_rolling")["origins"]
    full = [{"handset": o["handset"], **o["arms"]} for o in rolling]
    assert d["starts"] == [o["start"] for o in rolling]
    ends = {"full": [o["end"] for o in rolling],
            "half": [s + d["half_horizon"] for s in d["starts"]]}
    for rule in SELECT_RULES:
        horizon, metric, pool = rule.split("_")
        table = full if horizon == "full" else d["half_scores"]
        for k, pick in enumerate(d["rules"][rule]["picks"]):
            closed = [j for j in range(len(rolling))
                      if ends[horizon][j] <= d["starts"][k] + 1e-6]
            assert closed and min(closed) > k
            if pool == "latest":
                closed = [min(closed)]
            past = {a: np.mean([table[j][a][metric] for j in closed])
                    for a in ROLLING_COLUMNS}
            assert pick == (max if metric == "lpd" else min)(past, key=past.get), (rule, k)
        # And the outcome is what the picked refits scored, from the rolling log.
        got = [full[k][a]["rmse"] for k, a in enumerate(d["rules"][rule]["picks"][:5])]
        assert d["rules"][rule]["five"]["mean_rmse"] == pytest.approx(np.mean(got))


def test_section_2_selection_does_worse_than_the_evidence():
    d, rows, text = log("co2_select")["rules"], rolling_rows(), select_text()
    ev, order = d["evidence"], list(rows)
    assert set(ev["picks"]) == {"rq_quad"}                  # "the same kernel every time"
    assert ev["five"] == d["always_rq_quad"]["five"]
    for key, sign in (("mean_rmse", -1), ("mean_lpd", 1)):
        assert all(sign * d[r]["five"][key] < sign * ev["five"][key] for r in SELECT_RULES)
    best, ours = quoted(text, r"eight averages ([\d.]+) ppm against ([\d.]+) for")
    low = min(d[r]["five"]["mean_rmse"] for r in SELECT_RULES)
    assert_rounds_to(low, best, "best past-score rule")
    assert_rounds_to(ev["five"]["mean_rmse"], ours, "evidence's pick")
    n, wins, by = quoted(text, r"their (\d+) picks, (\w+) has a lower RMSE than the "
                               r"evidence's pick at the same\s+origin, by ([\d.]+) ppm")
    gaps = [rows[order[k]]["rq_quad"]["rmse"] - rows[order[k]][a]["rmse"]
            for r in SELECT_RULES for k, a in enumerate(d[r]["picks"])]
    assert len(gaps) == int(n) and sum(g > 0 for g in gaps) == SPELLED[wins]
    assert_rounds_to(max(gaps), by, "the one better pick's margin")
    # The worked example.
    at, seen, hand, q1, q2 = quoted(
        text, r"At ([\d.]+), for instance, the latest closed 11\.4-year window is\s+the "
              r"one from ([\d.]+), where [^.]+\. It\s+then missed by ([\d.]+) ppm where "
              r"the curvature fits missed by ([\d.]+) and ([\d.]+)\.")
    assert order.index(seen) == order.index(at) + 2
    assert max(rows[seen], key=lambda a: rows[seen][a]["lpd"]) == "handset"
    for arm, printed in (("handset", hand), ("base_quad", q1), ("rq_quad", q2)):
        assert_rounds_to(rows[at][arm]["rmse"], printed, f"{at} {arm}")


def test_section_2_selection_over_six_origins():
    d, text = log("co2_select")["rules"], select_text()
    er, el, br, bl, hr, hl = quoted(
        text, r"origins\s+the evidence averages ([\d.]+) ppm and (−[\d.]+) against "
              r"([\d.]+) and (−[\d.]+) for the\s+best of them, while always using the "
              r"hand-set kernel gives ([\d.]+) ppm and (−[\d.]+),")
    half = [r for r in SELECT_RULES if r.startswith("half_")]
    best = min(half, key=lambda r: d[r]["six"]["mean_rmse"])
    assert best == max(half, key=lambda r: d[r]["six"]["mean_lpd"])
    for rule, r, lpd in (("evidence", er, el), (best, br, bl), ("always_handset", hr, hl)):
        assert_rounds_to(d[rule]["six"]["mean_rmse"], r, f"six origins {rule} RMSE")
        assert_rounds_to(d[rule]["six"]["mean_lpd"], lpd.replace("−", "-"),
                         f"six origins {rule} log density")
    assert max(("evidence", best, "always_handset"),
               key=lambda r: d[r]["six"]["mean_lpd"]) == "always_handset"
    # The windows, and which origins the two averages run over.
    order, half_len = list(rolling_rows()), log("co2_select")["half_horizon"]
    long, short = quoted(text, r"the full ([\d.]+) years or the first ([\d.]+), the")
    assert_rounds_to(2 * half_len, long, "full validation window")
    assert_rounds_to(half_len, short, "half validation window")
    assert quoted(text, r"The ([\d.]+)-year rules can choose there too") == short
    n_full, n_half = (len(d[r]["picks"]) for r in ("full_lpd_mean", "half_lpd_mean"))
    assert (n_full, n_half) == (5, 6)
    assert order[n_full - 1] == quoted(text, r"five origins from ([\d.]+) on")
    assert order[n_half - 1] == quoted(text, r"also leave out ([\d.]+), where")


def test_selection_numbers_quoted_in_limitations():
    d = log("co2_select")["rules"]
    lim = README.split("## Limitations / next")[1].split("## References")[0]
    n, best, ours = quoted(lim, r"(\w+) versions of the rule average ([\d.]+) ppm at best "
                                r"over five origins, where\s+the evidence's pick averages "
                                r"([\d.]+)\.")
    assert SPELLED[n] == len(SELECT_RULES)
    assert_rounds_to(min(d[r]["five"]["mean_rmse"] for r in SELECT_RULES), best, "Limitations")
    assert_rounds_to(d["evidence"]["five"]["mean_rmse"], ours, "Limitations evidence")


# -- Sec. 3: wide networks are GPs (experiments/ntk_experiments.py) --------

def width_headers(text: str) -> list[list[int]]:
    """The `| width $m$ | ...` header of each table in a section, in order."""
    return [
        [int(c) for c in re.split(r"\s*\|\s*", ln.strip().strip("|"))[1:]]
        for ln in text.splitlines() if ln.startswith("| width $m$ |")
    ]


def test_section_3_gaussianity_table():
    d = log("ntk_experiments")["nngp_convergence"]
    body = section("3.")
    assert width_headers(body)[0] == d["widths"]
    kurt = cells(body, r"\|excess kurtosis\|")[1:]
    var = cells(body, r"\|var − NNGP\|/NNGP")[1:]
    assert len(kurt) == len(var) == len(d["widths"])
    for m, k_cell, k in zip(d["widths"], kurt, d["abs_excess_kurtosis"]):
        assert_rounds_to(k, k_cell, f"§3 |excess kurtosis| at m={m}")
    for m, v_cell, v in zip(d["widths"], var, d["rel_var_error"]):
        assert_rounds_to(v, v_cell, f"§3 relative variance error at m={m}")


def test_section_3_variance_is_exact_and_gaussianity_arrives_at_rate_one_over_m():
    """The two claims the table is there to support, stated as numbers.

    "its *variance* matches at any width (to <=0.3% here)": the worst relative
    error across the four widths, against the bound the prose types. "but
    *Gaussianity* only arrives at rate 1/m": for a sum of m i.i.d. per-neuron
    terms the excess kurtosis is exactly kappa/m, so the log-log slope over
    widths 4..256 has to be -1 up to Monte Carlo noise. Measured: -1.006.
    """
    d = log("ntk_experiments")["nngp_convergence"]
    body = section("3.")
    bound = float(quoted(body, r"to \$\\le([\d.]+)\\%\$\s+here")) / 100
    assert max(d["rel_var_error"]) <= bound, (
        f"§3 says the variance matches to <={bound:.1%}; the worst width is "
        f"off by {max(d['rel_var_error']):.2%}"
    )
    slope = np.polyfit(np.log(d["widths"]), np.log(d["abs_excess_kurtosis"]), 1)[0]
    assert abs(slope + 1.0) < 0.1, (
        f"§3 says Gaussianity arrives at rate 1/m; the kurtosis decays with "
        f"log-log slope {slope:.3f}"
    )


def test_section_3_linearization_table_and_its_trend():
    d = log("ntk_experiments")["linearization"]
    body = section("3.")
    assert width_headers(body)[1] == d["widths"]
    gap = cells(body, r"max \|net − linearized\|")[1:]
    assert len(gap) == len(d["widths"])
    for m, cell, per_seed, mean in zip(d["widths"], gap, d["per_seed_max_gap"],
                                       d["mean_max_gap"]):
        # The cell is a mean over seeds, so check it is the mean of the seeds
        # the log holds and not a best or last seed.
        assert len(per_seed) == 5
        assert abs(float(np.mean(per_seed)) - mean) < 1e-12
        assert_rounds_to(mean, cell, f"§3 max|net - linearized| at m={m}")
    # "The max gap ... shrinks with width": at every step, not just end to end.
    means = d["mean_max_gap"]
    assert all(a > b for a, b in zip(means, means[1:])), (
        f"§3 says the gap shrinks with width; the means are {means}"
    )


# -- Sec. 4: parity vs scikit-learn (experiments/sklearn_parity.py) ----------

def test_section_4_parity_residues_are_below_the_claimed_order():
    """The portable half of §4, and the only half worth asserting.

    The residues are the last bits of two different orderings of the same
    O(n^3) arithmetic, so they move with the BLAS the way the section's
    millisecond columns move with the machine. "The from-scratch math is
    correct to ~1e-10" is the claim that survives a rebuild, so that is what is
    checked here, at every size the script runs rather than only the three the
    table shows. The timings are not in the log at all.
    """
    parity = log("sklearn_parity")["parity"]
    assert len(parity) >= 3
    for n, row in parity.items():
        for col in ("mean_maxdiff", "std_maxdiff"):
            assert 0.0 <= row[col] < 1e-9, (
                f"§4 claims agreement to ~1e-10; at n={n} the {col} is "
                f"{row[col]:.2e}"
            )
    claimed = quoted(section("4."), r"correct to ~1e-(\d+)")
    worst = max(r[c] for r in parity.values() for c in ("mean_maxdiff", "std_maxdiff"))
    assert worst < 10 ** -(int(claimed) - 1), (
        f"§4 says ~1e-{claimed}; the worst residue is {worst:.2e}"
    )


def test_section_4_table_cells_match_the_run_that_produced_them():
    """The typed digits, against the log, on the pinned build only.

    This is the check that caught the n=100 std cell reading 1.6e-10 for a
    measured 1.6512e-10. It is meaningful because the log and the README were
    produced by the same pinned environment; a reader on another BLAS should
    expect these to differ, which is why the log is whitelisted in
    reproduce.sh and why the test above is the one that carries the claim.
    """
    parity = log("sklearn_parity")["parity"]
    body = section("4.")
    for n in ("100", "400", "800"):
        _, mean_cell, std_cell, *_ = cells(body, f"{n} |")
        assert_formats_to(parity[n]["mean_maxdiff"], mean_cell,
                          f"§4 n={n} max|dmean|")
        assert_formats_to(parity[n]["std_maxdiff"], std_cell,
                          f"§4 n={n} max|dstd|")


# -- Sec. 5: heteroscedastic noise (experiments/heteroscedastic.py) ----------

@pytest.mark.parametrize("row,arm", [
    ("homoscedastic", "homoscedastic"),
    ("heteroscedastic", "heteroscedastic"),
])
def test_section_5_calibration_table(row, arm):
    d = log("heteroscedastic")[arm]
    body = section("5.")
    _, left, right, nll = cells(body, row + " |")
    # The cells carry a parenthetical ("1.000 (over-covers)"); take the number.
    for cell, key, label in (
        (left, "cover_left", "left coverage"),
        (right, "cover_right", "right coverage"),
        (nll, "nll", "test NLL"),
    ):
        assert_rounds_to(d[key], cell.split()[0], f"§5 {arm} {label}")


def test_section_5_the_two_stage_fit_is_the_better_calibrated_one():
    """The section's actual argument, which no single cell states.

    "The gain is calibration": the homoscedastic fit misses in opposite
    directions on the two halves while the two-stage fit does not, and it wins
    on NLL. Checking the ordering means a rerun that reshuffled the numbers
    could not leave the prose standing.
    """
    d = log("heteroscedastic")
    homo, het = d["homoscedastic"], d["heteroscedastic"]
    assert homo["cover_left"] > 0.95 > homo["cover_right"], (
        "§5 says the single-noise fit over-covers on the clean half and "
        f"under-covers on the noisy one; got {homo['cover_left']:.3f} and "
        f"{homo['cover_right']:.3f}"
    )
    for side in ("cover_left", "cover_right"):
        assert abs(het[side] - 0.95) < 0.05, (
            f"§5 calls the two-stage fit well-calibrated across the domain; "
            f"{side} is {het[side]:.3f}"
        )
    assert het["nll"] < homo["nll"]


def test_section_5_the_log_chi_squared_bias_matches_its_closed_form():
    """E[log chi^2_1] = psi(1/2) + log 2, which is -(gamma + log 2).

    The correction is a hand-typed constant in both the script and the prose,
    and it has a closed form, so nothing has to take it on trust. psi(1/2) =
    -gamma - 2 log 2, so the whole thing collapses to -(gamma + log 2) and
    needs no digamma (this package is NumPy-only).
    """
    d = log("heteroscedastic")
    exact = -(float(np.euler_gamma) + math.log(2.0))
    assert_rounds_to(exact, f"{d['log_chi2_1_bias']:.4f}",
                     "the log-chi^2_1 bias the script applies")
    printed = quoted(section("5."), r"\\log\\chi\^2_1\]=(-[\d.]+)")
    assert_rounds_to(exact, printed, "§5's quoted E[log chi^2_1]")


# -- Sec. 6: ARD (experiments/ard.py) ----------------------------------------

def test_section_6_relevance_table():
    d = log("ard")
    body = section("6.")
    _, l0, l1 = cells(body, r"learned $\ell_d$")
    assert_rounds_to(d["ard"]["l"][0], l0, "§6 relevant-axis lengthscale")
    assert_rounds_to(d["ard"]["l"][1], l1, "§6 noise-axis lengthscale")
    _, r0, r1 = cells(body, "relevance")
    assert_rounds_to(d["ard"]["relevance"][0], r0, "§6 relevant-axis relevance")
    assert_rounds_to(d["ard"]["relevance"][1], r1, "§6 noise-axis relevance")
    # The relevance column has to be the reciprocal of the one above it.
    for l, r in zip(d["ard"]["l"], d["ard"]["relevance"]):
        assert abs(1.0 / l - r) < 1e-12


def test_section_6_suppression_ratio_and_evidence_gain():
    d = log("ard")
    body = section("6.")
    assert_rounds_to(d["lengthscale_ratio"],
                     quoted(body, r"driven \*\*(\d+)× larger"),
                     "§6 lengthscale ratio")
    assert_rounds_to(d["ard"]["lml"], quoted(body, r"likelihood\n\*\*([\d.]+)\*\* vs"),
                     "§6 ARD log evidence")
    assert_rounds_to(d["isotropic"]["lml"],
                     quoted(body, r"isotropic RBF's \*\*([\d.]+)\*\*"),
                     "§6 isotropic log evidence")
    assert d["ard"]["lml"] > d["isotropic"]["lml"], (
        "ARD nests the isotropic kernel, so it cannot score lower"
    )


# -- Sec. 7: a 2D spatial GP (experiments/spatial2d.py) ----------------------

def test_section_7_accuracy_calibration_and_uncertainty_range():
    d = log("spatial2d")
    body = section("7.")
    assert_rounds_to(d["held_out_rmse"],
                     cells(body, "held-out RMSE")[1], "§7 held-out RMSE")
    assert_rounds_to(d["latent_coverage_95"],
                     cells(body, "latent 95% coverage")[1], "§7 latent coverage")
    lo, hi = cells(body, "posterior sd, near data")[1].split("→")
    assert_rounds_to(d["posterior_sd_min"], lo, "§7 posterior sd near data")
    assert_rounds_to(d["posterior_sd_max"], hi, "§7 posterior sd in the gaps")


def test_section_7_the_uncertainty_swells_but_stays_under_the_prior():
    """§7's point (panel c), as an ordering rather than a picture.

    "the standard deviation collapses at each observation and swells in the
    gaps and past the domain edges, relaxing toward the prior" -- so the gap
    value has to sit strictly between the near-data value and the prior sd. It
    does, and not by a little: 0.019 to 0.113 against a prior 0.204, so the
    field is still far from having given up where it is guessing most.
    """
    d = log("spatial2d")
    assert d["posterior_sd_min"] < d["posterior_sd_max"] < d["prior_sd"], (
        f"sd range {d['posterior_sd_min']:.3f}..{d['posterior_sd_max']:.3f} "
        f"against a prior sd of {d['prior_sd']:.3f}"
    )
    # The field's amplitude is ~1 and the RMSE is a few percent of it, which is
    # the "interpolates" half of the section's claim.
    assert d["held_out_rmse"] < 0.05


# -- Sec. 8: the Gibbs kernel (experiments/gibbs_kernel.py) -----------------

def test_section_8_learned_lengthscales_and_evidence():
    d = log("gibbs_kernel")
    body = section("8.")
    assert int(quoted(body, r"ML-II recovers exactly that \(\$n=(\d+)\$\)")) == d["n"]
    _, l_cell, lml_cell = cells(body, "RBF (stationary)")
    assert_rounds_to(d["rbf"]["l"], quoted(l_cell, r"\\ell = ([\d.]+)"),
                     "§8 RBF lengthscale")
    assert_rounds_to(d["rbf"]["lml"], lml_cell, "§8 RBF log evidence")

    _, range_cell, lml_cell = cells(body, "**Gibbs** |")
    g = d["gibbs"]
    lo, hi = re.findall(r"=([\d.]+)", range_cell)
    assert_rounds_to(g["l_at_lo"], lo, "§8 Gibbs l(0)")
    assert_rounds_to(g["l_at_hi"], hi, "§8 Gibbs l(2.2)")
    assert_rounds_to(g["l_at_lo"] / g["l_at_hi"],
                     quoted(range_cell, r"\(([\d.]+)× range\)"), "§8 lengthscale range")
    # l(x) = exp(a + b x), so the endpoints have to come from the logged tilt.
    assert abs(math.exp(g["a"]) - g["l_at_lo"]) < 1e-12
    assert abs(math.exp(g["a"] + 2.2 * g["b"]) - g["l_at_hi"]) < 1e-12
    assert g["b"] < 0, "the chirp gets rougher to the right, so l(x) must fall"

    gibbs_lml, gap = re.findall(r"([+\d.]+)", lml_cell)[:2]
    assert_rounds_to(g["lml"], gibbs_lml, "§8 Gibbs log evidence")
    assert_rounds_to(g["lml"] - d["rbf"]["lml"], gap, "§8 evidence gap")

    # The prose's "(0.18, versus the 1.55 the smooth region wants)".
    rbf_l, smooth_l = re.findall(
        r"\(\$([\d.]+)\$, versus the \$([\d.]+)\$ the smooth", body)[0]
    assert_rounds_to(d["rbf"]["l"], rbf_l, "§8 RBF lengthscale in the prose")
    assert_rounds_to(g["l_at_lo"], smooth_l, "§8 smooth-region lengthscale in the prose")


def test_section_8_density_sweep_table():
    sweep = log("gibbs_kernel")["density_sweep"]
    body = section("8.")
    assert [r["n"] for r in sweep] == [40, 60, 90, 140]
    for r in sweep:
        _, gap, rmse, nll = cells(body, f"{r['n']} |")
        assert_rounds_to(r["lml_gibbs"] - r["lml_rbf"], gap.split()[0],
                         f"§8 n={r['n']} evidence gap")
        g_rmse, b_rmse = (c.strip() for c in rmse.split("/"))
        assert_rounds_to(r["rmse_smooth_gibbs"], g_rmse, f"§8 n={r['n']} Gibbs RMSE")
        assert_rounds_to(r["rmse_smooth_rbf"], b_rmse, f"§8 n={r['n']} RBF RMSE")
        g_nll, b_nll = (c.strip() for c in nll.split("/"))
        assert_rounds_to(r["nll_gibbs"], g_nll, f"§8 n={r['n']} Gibbs NLL")
        assert_rounds_to(r["nll_rbf"], b_nll, f"§8 n={r['n']} RBF NLL")
    # The n=60 row of the sweep is the same fit as the headline table.
    row60 = next(r for r in sweep if r["n"] == 60)
    assert row60["lml_gibbs"] == log("gibbs_kernel")["gibbs"]["lml"]


def test_section_8_the_gap_is_paid_in_data():
    """§8's argument, which the table implies and nothing checked.

    The evidence prefers Gibbs at every n, and the smooth-region advantage is
    largest where the data is thinnest. This file's first run caught the
    sentence under the table claiming the two models were "indistinguishable to
    three decimals" at n=140, where its own table reads 0.110 / 0.112 and
    -0.868 / -0.848. It never was true at any n in the sweep, so the sentence
    now quotes the RMSE gaps, and those are checked here.
    """
    sweep = log("gibbs_kernel")["density_sweep"]
    body = section("8.")
    assert all(r["lml_gibbs"] > r["lml_rbf"] for r in sweep)
    adv = {r["n"]: r["rmse_smooth_rbf"] - r["rmse_smooth_gibbs"] for r in sweep}
    assert max(adv, key=adv.get) == min(adv), (
        f"§8 says the predictive gap opens as data thins; it is largest at "
        f"n={max(adv, key=adv.get)}"
    )
    g90, g140, g40 = re.findall(
        r"At \$n=90\$ and \$n=140\$\s+the two smooth-region RMSEs are ([\d.]+) "
        r"and ([\d.]+) apart; at \$n=40\$ they are ([\d.]+)", body)[0]
    for n, printed in ((90, g90), (140, g140), (40, g40)):
        assert_rounds_to(adv[n], printed, f"§8 smooth-region RMSE gap at n={n}")
    row40 = next(r for r in sweep if r["n"] == 40)
    cut = 1 - row40["rmse_smooth_gibbs"] / row40["rmse_smooth_rbf"]
    assert_rounds_to(100 * cut, quoted(body, r"cuts\s+smooth-region RMSE by ~(\d+)%"),
                     "§8 RMSE cut at n=40")


# -- Sec. 9: ML-II is non-convex (experiments/multistart.py) -----------------

@pytest.mark.parametrize("row,arm", [
    ("signal-mode single start", "signal_single_start"),
    ("noise-mode single start", "noise_single_start"),
    ("**multi-start**", "multistart"),
])
def test_section_9_table_rows(row, arm):
    res = log("multistart")[arm]
    body = section("9.")
    _, l, noise, lml = cells(body, row)
    assert_rounds_to(res["l"], l, f"Sec. 9 {arm} lengthscale")
    assert_rounds_to(res["lml"], lml, f"Sec. 9 {arm} log evidence")
    if noise == "~0":
        assert res["noise_var"] < 1e-3, (
            f"Sec. 9 writes {arm}'s noise as ~0; the fit left it at "
            f"{res['noise_var']:.2e}"
        )
    else:
        assert_rounds_to(res["noise_var"], noise, f"Sec. 9 {arm} noise")


def test_section_9_multistart_gain_over_the_bad_basin():
    d = log("multistart")
    gain = d["multistart"]["lml"] - d["noise_single_start"]["lml"]
    printed = quoted(section("9."), r"\(\+([\d.]+) nats\)")
    assert_rounds_to(gain, printed, "Sec. 9 multi-start gain")
    assert gain > 0, (
        f"§9 quotes a gain of +{printed} nats; multi-start came back worse "
        f"than its own init ({gain:+.3f})"
    )


def test_section_9_the_two_short_lengthscale_rows_are_as_close_as_claimed():
    """The gap the prose quotes between the two fits that share a basin.

    This sentence exists because this file's first run caught the multi-start
    row quoting 1.29, which is the signal-mode fit's lengthscale double-rounded
    off the script's own three-decimal print: the two rows are separate Adam
    runs and land at 1.287 and 1.285. Stating the gap invites the same drift,
    so the gap is checked too.
    """
    d = log("multistart")
    body = section("9.")
    dl = abs(d["multistart"]["l"] - d["signal_single_start"]["l"])
    dlml = abs(d["multistart"]["lml"] - d["signal_single_start"]["lml"])
    assert_rounds_to(dl, quoted(body, r"land ([\d.]+) apart in \$\\ell\$"),
                     "Sec. 9 lengthscale gap between the two short-l fits")
    assert_rounds_to(dlml, quoted(body, r"([\d.]+)\s*\napart in log evidence"),
                     "Sec. 9 log-evidence gap between the two short-l fits")


def test_section_9_dataset_size_and_restart_count():
    body = section("9.")
    d = log("multistart")
    assert int(quoted(body, r"On a (\d+)-point set")) == 12
    # keep_init=True means restart 0 is the model's own parameters, so the
    # wrapper "can never return worse evidence than the single fit it wraps".
    assert d["multistart"]["lml"] >= d["noise_single_start"]["lml"]
    assert d["multistart"]["n_finite"] == d["multistart"]["n_restarts"]


def test_section_9_profile_is_one_sharp_peak_then_a_flat_plateau():
    """The right panel's shape, which §9 describes in words and nothing checked.

    Two numbers carry it: the peak sits at the signal-mode lengthscale (the
    profile grid steps by 1.084x, so half a step is 4.2% and the tolerance has
    to clear that), and the long-lengthscale end is flat -- 0.003 nats across
    l >= 20. The plateau height is also a cross-check on the table: the peak
    stands 8.29 nats above it, which is the same +8.3 the prose quotes for
    escaping the basin.
    """
    d = log("multistart")
    l = np.asarray(d["profile"]["l"])
    prof = np.asarray(d["profile"]["lml"])
    peak_l = l[prof.argmax()]
    signal_l = d["signal_single_start"]["l"]
    assert abs(peak_l / signal_l - 1.0) < 0.10, (
        f"the evidence profile peaks at l={peak_l:.3f}, not at the signal-mode "
        f"fit's l={signal_l:.3f}"
    )
    plateau = prof[l >= 20.0]
    assert plateau.size >= 10
    assert plateau.max() - plateau.min() < 0.05, (
        f"the long-lengthscale plateau spans {plateau.max() - plateau.min():.3f} "
        "nats, so §9's 'long flat plateau' no longer describes it"
    )
    gain = d["multistart"]["lml"] - d["noise_single_start"]["lml"]
    assert abs((prof.max() - plateau.max()) - gain) < 0.1, (
        "the profile's peak-to-plateau height no longer agrees with the "
        "table's multi-start gain, so one of the two is measuring something else"
    )


# -- Sec. 10: random Fourier features (experiments/rff.py) -------------------

def test_section_10_kernel_error_table():
    """The first column of the rate table: kernel approximation error."""
    d = log("rff")
    body = section("10.")
    for D in ("16", "64", "256", "1024", "4096"):
        row = cells(body, f"{D} |")
        assert_rounds_to(d["kernel_error"][D]["median"], row[1],
                         f"§10 kernel error at D={D}")


def test_section_10_posterior_error_table():
    """The posterior columns: mean error (median), worst draw, and sd error."""
    d = log("rff")
    body = section("10.")
    for D in ("16", "64", "256", "1024", "4096"):
        row = cells(body, f"{D} |")
        pe = d["posterior_error"][D]
        # mean error median — strip &nbsp; and italic markup
        mean_raw = re.sub(r"&nbsp;|\*", "", row[2]).split("(")[0].strip()
        assert_rounds_to(pe["mean_err_median"], mean_raw,
                         f"§10 posterior mean error at D={D}")
        # worst draw (only D=16 shows it)
        if "worst draw" in row[2]:
            worst = re.search(r"worst draw ([\d.]+)", row[2]).group(1)
            assert_rounds_to(pe["mean_err_worst"], worst,
                             f"§10 posterior mean error worst draw at D={D}")
        # sd error median
        assert_rounds_to(pe["sd_err_median"], row[3],
                         f"§10 posterior sd error at D={D}")


def test_section_10_kernel_error_ratio():
    d = log("rff")
    body = section("10.")
    ratio = d["kernel_error_ratio_16_to_4096"]
    printed = quoted(body, r"256× the features bought \*\*([\d.]+)×")
    assert_rounds_to(ratio, printed, "§10 kernel error ratio 16->4096")


def test_section_10_signal_amplitude():
    d = log("rff")
    body = section("10.")
    printed = quoted(body, r"posterior mean spanning \$\\pm ([\d.]+)\$")
    assert_rounds_to(d["signal_amplitude"], printed,
                     "§10 signal amplitude in the rate-table caption")


def test_section_10_timing_mean_errors():
    """The mean-error column of the timing table is deterministic and logged.

    Wall-clock seconds and speedup are machine-dependent and not tested.
    The README writes the exponent without a leading zero (2.2e-2, not
    2.2e-02), so the comparison normalises the format.
    """
    d = log("rff")
    body = section("10.")
    for n in ("500", "1000", "2000", "4000", "8000"):
        row = cells(body, f"{n} |")
        cell = row[4].strip()
        mantissa, _, exp = cell.partition("e")
        sig = len(mantissa.split(".")[1]) if "." in mantissa else 0
        formatted = f"{d['timing_mean_error'][n]:.{sig}e}"
        fmt_m, _, fmt_e = formatted.partition("e")
        fmt_norm = f"{fmt_m}e{int(fmt_e)}"
        cell_norm = f"{mantissa}e{int(exp)}"
        assert fmt_norm == cell_norm, (
            f"§10 timing mean error at n={n}: README prints {cell}, log holds "
            f"{d['timing_mean_error'][n]!r}, which formats to {fmt_norm}"
        )


def test_section_10_starvation_table():
    """The variance-starvation table and its surrounding prose."""
    d = log("rff")
    st = d["starvation"]
    body = section("10.")

    # exact sd
    printed_sd = quoted(body, r"gap centre is \*\*([\d.]+)\*\*")
    assert_rounds_to(st["exact_sd"], printed_sd, "§10 exact sd at gap centre")
    exact_row = cells(body, "exact GP |")
    assert_rounds_to(st["exact_sd"], exact_row[1], "§10 exact sd in table")

    # D=2048 row — cells contain &nbsp; between the number and the parenthetical
    d2k = st["D2048"]
    row_2k = cells(body, "$D = 2048$")
    sd_2k_raw = row_2k[1].replace("&nbsp;", " ").split("(")[0].strip()
    assert_rounds_to(d2k["sd_median"], sd_2k_raw, "§10 D=2048 sd median")
    ratio_2k = re.search(r"\(([\d.]+)×\)", row_2k[1]).group(1)
    assert_rounds_to(d2k["sd_median"] / st["exact_sd"], ratio_2k,
                     "§10 D=2048 sd ratio to exact")
    range_2k = re.findall(r"\[([\d.]+),\s*([\d.]+)\]", row_2k[2])
    assert len(range_2k) == 1
    assert_rounds_to(d2k["sd_min"], range_2k[0][0], "§10 D=2048 sd min")
    assert_rounds_to(d2k["sd_max"], range_2k[0][1], "§10 D=2048 sd max")
    assert_rounds_to(d2k["mean_err_gap"], row_2k[3], "§10 D=2048 mean err in gap")
    assert_rounds_to(d2k["mean_err_data"], row_2k[4], "§10 D=2048 mean err on data")

    # D=64 row — same &nbsp; treatment
    d64 = st["D64"]
    row_64 = cells(body, "$D = 64$")
    sd_64_raw = row_64[1].replace("&nbsp;", " ").split("(")[0].strip()
    assert_rounds_to(d64["sd_median"], sd_64_raw, "§10 D=64 sd median")
    ratio_64 = re.search(r"\(([\d.]+)×\)", row_64[1]).group(1)
    assert_rounds_to(d64["sd_median"] / st["exact_sd"], ratio_64,
                     "§10 D=64 sd ratio to exact")
    range_64 = re.findall(r"\[([\d.]+),\s*([\d.]+)\]", row_64[2])
    assert len(range_64) == 1
    assert_rounds_to(d64["sd_min"], range_64[0][0], "§10 D=64 sd min")
    assert_rounds_to(d64["sd_max"], range_64[0][1], "§10 D=64 sd max")
    assert_rounds_to(d64["mean_err_gap"], row_64[3], "§10 D=64 mean err in gap")
    assert_rounds_to(d64["mean_err_data"], row_64[4], "§10 D=64 mean err on data")


def test_section_10_starvation_prose_numbers():
    """Prose claims in the starvation subsection."""
    d = log("rff")
    st = d["starvation"]
    body = section("10.")

    # "even the best draw is 34% below exact"
    best_ratio = st["D64"]["sd_max"] / st["exact_sd"]
    # The text wraps across lines, so match with re.DOTALL-like flexibility.
    pct_below = quoted(body, r"best draw is (\d+)%\s+below exact")
    assert round((1 - best_ratio) * 100) == int(pct_below), (
        f"§10 says best draw is {pct_below}% below exact; measured "
        f"{(1 - best_ratio) * 100:.0f}%"
    )

    # "the spread runs 7x"
    spread = st["D64"]["sd_max"] / st["D64"]["sd_min"]
    printed_spread = quoted(body, r"the spread runs\s+(\d+)×")
    assert round(spread) == int(printed_spread), (
        f"§10 says the D=64 spread is {printed_spread}x; measured {spread:.1f}x"
    )

    # "off by 0.527 in the gap and 0.009 where the data are, a 56x difference"
    gap_err = quoted(body, r"off by \*\*([\d.]+)\*\* in\s+the gap")
    assert_rounds_to(st["D64"]["mean_err_gap"], gap_err,
                     "§10 D=64 gap error in prose")
    data_err = re.findall(r"([\d.]+) where the data are, a (\d+)×", body)
    assert len(data_err) == 1, f"data-error prose matched {len(data_err)} times"
    assert_rounds_to(st["D64"]["mean_err_data"], data_err[0][0],
                     "§10 D=64 data error in prose")
    ratio = st["D64"]["mean_err_gap"] / st["D64"]["mean_err_data"]
    assert round(ratio) == int(data_err[0][1]), (
        f"§10 says gap/data ratio is {data_err[0][1]}x; measured {ratio:.0f}x"
    )

    # "Even D=2048 ... is 22x worse in the gap than on the data"
    ratio_2k = st["D2048"]["mean_err_gap"] / st["D2048"]["mean_err_data"]
    printed_2k = quoted(body, r"(\d+)× worse in the gap than on the data")
    assert round(ratio_2k) == int(printed_2k), (
        f"§10 says D=2048 gap/data ratio is {printed_2k}x; measured {ratio_2k:.0f}x"
    )

    # "posterior mean spanning +-1.5" in the starvation subsection
    sig_starv = quoted(body, r"against a posterior\s+mean spanning \$\\pm([\d.]+)\$")
    assert_rounds_to(d["signal_amplitude"], sig_starv,
                     "§10 signal amplitude in starvation prose")


# -- Sec. 11: sparse GPs (experiments/sparse.py) -----------------------------

def test_section_11_exact_gp_parameters():
    """The exact GP's fitted hyperparameters and log evidence."""
    d = log("sparse")
    body = section("11.")
    ell = quoted(body, r"ML-II fit \(\$\\ell = ([\d.]+)\$")
    assert_rounds_to(d["exact"]["lengthscale"], ell, "§11 exact GP lengthscale")
    sig2 = quoted(body, r"\$\\sigma\^2 = ([\d.]+)\$")
    assert_rounds_to(d["exact"]["noise_var"], sig2, "§11 exact GP noise variance")
    lml = quoted(body, r"log evidence \*\*([\d.]+)\*\*")
    assert_rounds_to(d["exact"]["log_marginal_likelihood"], lml,
                     "§11 exact GP log marginal likelihood")


def test_section_11_sweep_table():
    """All cells of the M-sweep table: gap, mean err, sd err for both arms."""
    d = log("sparse")
    body = section("11.")
    M_list = d["sweep"]["M"]
    opt = d["sweep"]["optimized"]
    frz = d["sweep"]["frozen"]
    table_Ms = [2, 4, 8, 12, 16, 24, 32, 64]
    for M in table_Ms:
        i = M_list.index(M)
        row = cells(body, f"{M} ")
        opt_gap_cell = row[1]
        opt_mean_cell = row[2]
        opt_sd_cell = row[3]
        frz_gap_cell = row[4]
        frz_mean_cell = row[5]
        frz_sd_cell = row[6]
        if "e" in opt_gap_cell.lower() or "−" in opt_gap_cell:
            norm = opt_gap_cell.replace("−", "-")
            assert_formats_to(opt["gap"][i], norm,
                              f"§11 opt gap at M={M}")
        else:
            assert_rounds_to(opt["gap"][i], opt_gap_cell,
                             f"§11 opt gap at M={M}")
        assert_rounds_to(opt["mean_err"][i], opt_mean_cell,
                         f"§11 opt mean err at M={M}")
        assert_rounds_to(opt["sd_err"][i], opt_sd_cell,
                         f"§11 opt sd err at M={M}")
        if "e" in frz_gap_cell.lower() or "−" in frz_gap_cell:
            norm = frz_gap_cell.replace("−", "-")
            assert_formats_to(frz["gap"][i], norm,
                              f"§11 frozen gap at M={M}")
        else:
            assert_rounds_to(frz["gap"][i], frz_gap_cell,
                             f"§11 frozen gap at M={M}")
        assert_rounds_to(frz["mean_err"][i], frz_mean_cell,
                         f"§11 frozen mean err at M={M}")
        assert_rounds_to(frz["sd_err"][i], frz_sd_cell,
                         f"§11 frozen sd err at M={M}")


def test_section_11_gap_is_monotone_and_nonnegative():
    """The bound's defining property: gap >= 0, decreasing in M."""
    d = log("sparse")
    for arm in ("optimized", "frozen"):
        gaps = d["sweep"][arm]["gap"]
        assert all(g >= -1e-6 for g in gaps), (
            f"§11 {arm} arm has a negative gap: the bound is above the ceiling"
        )
        assert all(a >= b for a, b in zip(gaps, gaps[1:])), (
            f"§11 {arm} arm's gap is not monotone in M"
        )


def test_section_11_matching_M():
    """'optimized M=8 matches frozen M=12, optimized 32 matches frozen 48'."""
    d = log("sparse")
    body = section("11.")
    M_list = d["sweep"]["M"]
    opt_gaps = d["sweep"]["optimized"]["gap"]
    frz_gaps = d["sweep"]["frozen"]["gap"]
    pairs = re.findall(r"optimized\s+(?:\$M\{=\})?(\d+)\$?\s+matches\s+frozen\s+(?:\$M\{=\})?(\d+)\$?", body)
    assert len(pairs) >= 2, f"§11 should name at least 2 matching pairs; found {pairs}"
    for opt_s, frz_s in pairs:
        opt_M, frz_M = int(opt_s), int(frz_s)
        opt_gap = opt_gaps[M_list.index(opt_M)]
        frz_gap = frz_gaps[M_list.index(frz_M)]
        assert frz_gap <= opt_gap, (
            f"§11 says optimized M={opt_M} matches frozen M={frz_M}, "
            f"but frozen gap {frz_gap:.4f} > optimized gap {opt_gap:.4f}"
        )
        frz_i = M_list.index(frz_M)
        for j in range(frz_i):
            assert frz_gaps[j] > opt_gap, (
                f"§11 says optimized M={opt_M} matches frozen M={frz_M}, "
                f"but frozen M={M_list[j]} already has gap {frz_gaps[j]:.4f} "
                f"<= optimized gap {opt_gap:.4f}"
            )


def test_section_11_spacing_in_lengthscales():
    """The spacing claim: 'gap collapses at about 0.7 fitted lengthscales'."""
    d = log("sparse")
    body = section("11.")
    M_list = d["sweep"]["M"]
    Zs = d["inducing_points"]
    opt_lengths = d["sweep"]["optimized"]["lengthscale"]
    for M_str, ell_str, gap_str in re.findall(
        r"\$M\{=\}(\d+)\$:\s+([\d.]+)\s+\$\\ell\$,\s+gap\s+([\d.]+)\s+nats",
        body
    ):
        M = int(M_str)
        i = M_list.index(M)
        Z = np.array(Zs[str(M)])
        l = opt_lengths[i]
        slow_Z = Z[Z <= 0]
        slow_spacing = float(np.median(np.diff(slow_Z))) / l
        assert_rounds_to(slow_spacing, ell_str,
                         f"§11 slow spacing in ℓ at M={M}")
        assert_rounds_to(d["sweep"]["optimized"]["gap"][i], gap_str,
                         f"§11 gap at M={M} in spacing prose")


def test_section_11_sd_error_nonmonotonicity():
    """The specific M values where sd error rises are named in the prose."""
    d = log("sparse")
    body = section("11.")
    opt_sd = d["sweep"]["optimized"]["sd_err"]
    frz_sd = d["sweep"]["frozen"]["sd_err"]
    M_list = d["sweep"]["M"]
    opt_rises = [M_list[i + 1] for i in range(len(opt_sd) - 1) if opt_sd[i + 1] > opt_sd[i]]
    frz_rises = [M_list[i + 1] for i in range(len(frz_sd) - 1) if frz_sd[i + 1] > frz_sd[i]]
    m = re.search(r"sd error rises at \$M = (\d+)\$ and again at (\d+)", body)
    assert m, "§11 should name two M values where opt sd rises"
    assert int(m.group(1)) in opt_rises, f"§11 says opt sd rises at M={m.group(1)} but data disagrees"
    assert int(m.group(2)) in opt_rises, f"§11 says opt sd rises at M={m.group(2)} but data disagrees"
    m2 = re.search(r"frozen arm.s at (\d+) and\s+(\d+)", body)
    assert m2, "§11 should name two M values where frozen sd rises"
    assert int(m2.group(1)) in frz_rises, f"§11 says frozen sd rises at M={m2.group(1)} but data disagrees"
    assert int(m2.group(2)) in frz_rises, f"§11 says frozen sd rises at M={m2.group(2)} but data disagrees"


def test_section_11_inducing_point_clustering():
    """M=64 optimum: 36/64 (56%) in the fast half, 1.15x denser."""
    d = log("sparse")
    body = section("11.")
    Z = np.array(d["inducing_points"]["64"])
    n_fast = int((Z > 0).sum())
    printed_n = int(quoted(body, r"puts (\d+) of 64"))
    assert n_fast == printed_n, (
        f"§11 says {printed_n} of 64 in fast half; measured {n_fast}"
    )
    printed_pct = quoted(body, r"puts \d+ of 64 \((\d+)%\)")
    assert round(100 * n_fast / 64) == int(printed_pct), (
        f"§11 says {printed_pct}%; measured {100 * n_fast / 64:.0f}%"
    )
    slow_sp = float(np.median(np.diff(Z[Z <= 0])))
    fast_sp = float(np.median(np.diff(Z[Z > 0])))
    ratio = slow_sp / fast_sp
    printed_ratio = quoted(body, r"spacing ([\d.]+)× denser")
    assert_rounds_to(ratio, printed_ratio,
                     "§11 spacing ratio at M=64")


def test_section_11_control_density():
    """The 3:1 control: exact GP ℓ, count and spacing at M=64."""
    d = log("sparse")
    body = section("11.")
    ell_ctrl = quoted(body, r"still fits \$\\ell = ([\d.]+)\$")
    assert_rounds_to(d["control"]["exact_lengthscale"], ell_ctrl,
                     "§11 control exact GP lengthscale")
    Z_ctrl = np.array(d["control"]["inducing_points"]["64"])
    n_fast_ctrl = int((Z_ctrl > 0).sum())
    printed_ctrl_n = int(quoted(body, r"(\d+) of 64 \(\d+%\) in the fast half,\s+[\d.]+× denser"))
    assert n_fast_ctrl == printed_ctrl_n, (
        f"§11 control says {printed_ctrl_n} of 64 fast; measured {n_fast_ctrl}"
    )
    printed_ctrl_pct = quoted(body, r"\d+ of 64 \((\d+)%\) in the fast half,\s+[\d.]+× denser")
    assert round(100 * n_fast_ctrl / 64) == int(printed_ctrl_pct)
    slow_sp = float(np.median(np.diff(Z_ctrl[Z_ctrl <= 0])))
    fast_sp = float(np.median(np.diff(Z_ctrl[Z_ctrl > 0])))
    ratio_ctrl = fast_sp / slow_sp
    printed_ctrl_ratio = quoted(body, r"([\d.]+)× denser where the \*\*data\*\*")
    assert_rounds_to(ratio_ctrl, printed_ctrl_ratio,
                     "§11 control spacing ratio at M=64")


def test_section_11_force_split():
    """The dF/dZ split: trace 92.37, DTC 419.95, agreement 1.1e-06."""
    d = log("sparse")
    body = section("11.")
    fs = d["force_split_init"]
    printed_trace = quoted(body, r"trace contributes ([\d.]+)")
    assert_rounds_to(fs["trace_norm"], printed_trace,
                     "§11 trace penalty norm")
    printed_dtc = quoted(body, r"DTC term.s ([\d.]+)")
    assert_rounds_to(fs["dtc_norm"], printed_dtc,
                     "§11 DTC data-fit norm")
    printed_agree = quoted(body, r"to ([\d.]+e[−\-]\d+)")
    norm_agree = printed_agree.replace("−", "-")
    assert_formats_to(fs["agreement"], norm_agree,
                      "§11 force split agreement")


# -- Sec. 12: FITC (experiments/fitc.py) --------------------------------------

def _mean(lst):
    return sum(lst) / len(lst)


def _std(lst):
    m = _mean(lst)
    return (sum((x - m) ** 2 for x in lst) / len(lst)) ** 0.5


def _col(data_2d, j):
    """Column j of a seeds×M list-of-lists."""
    return [row[j] for row in data_2d]


def test_section_12_exact_gp_reference():
    """The exact GP's ML-II noise, coverage and NLPD on the clumped design."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    exact_noise_mean = _mean(cl["exact_noise"])
    exact_noise_std = _std(cl["exact_noise"])
    m = re.search(
        r"exact GP.s own ML-II lands\s+at \$([\d.]+)\s*\\pm\s*([\d.]+)\$\s+"
        r"with coverage ([\d.]+) and NLPD ([\d.]+)",
        body,
    )
    assert m, "§12 exact GP reference line not found"
    assert_rounds_to(exact_noise_mean, m.group(1), "§12 exact noise mean")
    assert_rounds_to(exact_noise_std, m.group(2), "§12 exact noise std")
    assert_rounds_to(_mean(cl["exact_cov"]), m.group(3), "§12 exact coverage")
    assert_rounds_to(_mean(cl["exact_nlpd"]), m.group(4), "§12 exact NLPD")


def test_section_12_clumped_table():
    """All cells of the main clumped-design table."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    M_list = cl["M"]
    for j, M in enumerate(M_list):
        for method in ("vfe", "fitc"):
            label = method.upper()
            row = cells(body, f"{M} | {label}")
            noise_mean = _mean(_col(cl[method]["noise"], j))
            noise_std = _std(_col(cl[method]["noise"], j))
            trace_mean = _mean(_col(cl[method]["trace"], j))
            sd_mean = _mean(_col(cl[method]["sd"], j))
            cov_mean = _mean(_col(cl[method]["cov"], j))
            nlpd_mean = _mean(_col(cl[method]["nlpd"], j))

            noise_parts = row[2].split("±")
            assert_rounds_to(noise_mean, noise_parts[0].strip(),
                             f"§12 {label} M={M} noise mean")
            assert_rounds_to(noise_std, noise_parts[1].strip(),
                             f"§12 {label} M={M} noise std")
            assert_rounds_to(trace_mean, row[3],
                             f"§12 {label} M={M} trace")
            assert_rounds_to(sd_mean, row[4],
                             f"§12 {label} M={M} sd/exact")
            assert_rounds_to(cov_mean, row[5],
                             f"§12 {label} M={M} coverage")
            assert_rounds_to(nlpd_mean, row[6],
                             f"§12 {label} M={M} NLPD")


def test_section_12_vfe_recovers_exact():
    """VFE at M=20 recovers the exact GP's ML-II noise to four decimals."""
    d = log("fitc")
    cl = d["clumped"]
    M_list = cl["M"]
    j20 = M_list.index(20)
    vfe_noise_20 = _mean(_col(cl["vfe"]["noise"], j20))
    exact_noise = _mean(cl["exact_noise"])
    assert round(vfe_noise_20, 4) == round(exact_noise, 4), (
        f"§12 VFE M=20 noise {vfe_noise_20:.4f} != exact {exact_noise:.4f}"
    )


def test_section_12_fitc_shortfall_rises():
    """'FITC's shortfall *rises* with M — 8.7, 10.4, still 5.5 at M=40'."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    M_list = cl["M"]
    fitc_traces = [_mean(_col(cl["fitc"]["trace"], j)) for j in range(len(M_list))]
    nums = re.findall(r"shortfall \*rises\*.*?([\d.]+),\s*([\d.]+).*?still ([\d.]+)", body, re.S)
    assert len(nums) == 1, "§12 shortfall rise sentence not found"
    j6, j20, j40 = M_list.index(6), M_list.index(20), M_list.index(40)
    assert_rounds_to(fitc_traces[j6], nums[0][0], "§12 FITC trace M=6")
    assert_rounds_to(fitc_traces[j20], nums[0][1], "§12 FITC trace M=20")
    assert_rounds_to(fitc_traces[j40], nums[0][2], "§12 FITC trace M=40")


def test_section_12_fitc_calibration_at_m20():
    """'at M=20, held-out coverage 0.880 ... NLPD 0.611 ... exact GP's 0.266'."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    j20 = cl["M"].index(20)
    m = re.search(
        r"at \$M = 20\$, held-out coverage ([\d.]+).*?NLPD ([\d.]+) against "
        r"the exact GP.s ([\d.]+)\b",
        body, re.S,
    )
    assert m, "§12 M=20 calibration sentence not found"
    assert_rounds_to(_mean(_col(cl["fitc"]["cov"], j20)), m.group(1),
                     "§12 FITC M=20 coverage")
    assert_rounds_to(_mean(_col(cl["fitc"]["nlpd"], j20)), m.group(2),
                     "§12 FITC M=20 NLPD")
    assert_rounds_to(_mean(cl["exact_nlpd"]), m.group(3),
                     "§12 exact GP NLPD in calibration prose")


def test_section_12_bias_range():
    """'The cell means are a 1.6–3.2× underestimate'."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    true_noise = d["true_noise"]
    fitc_means = [_mean(_col(cl["fitc"]["noise"], j)) for j in range(len(cl["M"]))]
    ratios = [true_noise / n for n in fitc_means]
    m = re.search(r"([\d.]+)[–-]([\d.]+)× underestimate", body)
    assert m, "§12 bias range not found"
    assert_rounds_to(min(ratios), m.group(1), "§12 min bias ratio")
    assert_rounds_to(max(ratios), m.group(2), "§12 max bias ratio")


def test_section_12_tail_collapse():
    """'2 of 20 clumped fits land below a fifth of the truth (worst 0.00129,
    1.4% of σ²), and 0 of 20 on the uniform control'."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    true_noise = d["true_noise"]
    all_fitc = [v for row in cl["fitc"]["noise"] for v in row]
    collapsed = sum(1 for v in all_fitc if v < 0.2 * true_noise)
    worst = min(all_fitc)
    m = re.search(
        r"(\d+)\s+of\s+(\d+)\s+clumped\s+fits\s+land\s+below.*?"
        r"worst\s+\*\*([\d.]+)\*\*.*?"
        r"([\d.]+)%\s+of.*?(\d+)\s+of\s+(\d+)\s+on\s+the\s+uniform",
        body, re.S,
    )
    assert m, "§12 tail collapse sentence not found"
    assert collapsed == int(m.group(1)), (
        f"§12 says {m.group(1)} collapsed; measured {collapsed}"
    )
    assert len(all_fitc) == int(m.group(2)), (
        f"§12 says {m.group(2)} total; have {len(all_fitc)}"
    )
    assert_rounds_to(worst, m.group(3), "§12 worst FITC noise")
    assert_rounds_to(100 * worst / true_noise, m.group(4),
                     "§12 worst as % of truth")
    unif = d["uniform"]
    all_fitc_u = [v for row in unif["fitc"]["noise"] for v in row]
    collapsed_u = sum(1 for v in all_fitc_u if v < 0.2 * true_noise)
    assert collapsed_u == int(m.group(5)), (
        f"§12 says {m.group(5)} uniform collapsed; measured {collapsed_u}"
    )


def test_section_12_sd_flip():
    """'0.956× exact on held-out data and 1.215× exact on a uniform grid'."""
    d = log("fitc")
    body = section("12.")
    cl = d["clumped"]
    j20 = cl["M"].index(20)
    m = re.search(
        r"([\d.]+)× exact on held-out \*data\*.*?([\d.]+)× exact on a uniform grid",
        body, re.S,
    )
    assert m, "§12 sd flip sentence not found"
    assert_rounds_to(_mean(_col(cl["fitc"]["sd"], j20)), m.group(1),
                     "§12 FITC M=20 sd on data")
    assert_rounds_to(_mean(_col(cl["fitc"]["grid_sd"], j20)), m.group(2),
                     "§12 FITC M=20 sd on grid")


def test_section_12_vfe_uniform_bias():
    """VFE on uniform at M=6: σ²=0.174, 1.9× truth, sd 1.37× exact."""
    d = log("fitc")
    body = section("12.")
    unif = d["uniform"]
    j6 = unif["M"].index(6)
    m = re.search(
        r"uniform\s+design\s+at\s+\$M\s*=\s*6\$\s+it\s+fits\s+"
        r"\$\\sigma\^2\s*=\s*([\d.]+)\$.*?"
        r"([\d.]+)×\s+the\s+truth.*?sd\s+([\d.]+)×\s+exact",
        body, re.S,
    )
    assert m, "§12 VFE uniform bias sentence not found"
    assert_rounds_to(_mean(_col(unif["vfe"]["noise"], j6)), m.group(1),
                     "§12 VFE uniform M=6 noise")
    vfe_ratio = _mean(_col(unif["vfe"]["noise"], j6)) / d["true_noise"]
    assert_rounds_to(vfe_ratio, m.group(2),
                     "§12 VFE uniform M=6 noise ratio")
    assert_rounds_to(_mean(_col(unif["vfe"]["sd"], j6)), m.group(3),
                     "§12 VFE uniform M=6 sd ratio")


def test_section_12_trace_trend():
    """'the trace penalty is what buys it back as M grows (0.750 → 0.004)'."""
    d = log("fitc")
    body = section("12.")
    unif = d["uniform"]
    m = re.search(r"trace penalty.*?\(([\d.]+)\s*→\s*([\d.]+)\)", body, re.S)
    assert m, "§12 trace trend not found"
    j6 = unif["M"].index(6)
    j20 = unif["M"].index(20)
    assert_rounds_to(_mean(_col(unif["vfe"]["trace"], j6)), m.group(1),
                     "§12 VFE uniform trace at M=6")
    assert_rounds_to(_mean(_col(unif["vfe"]["trace"], j20)), m.group(2),
                     "§12 VFE uniform trace at M=20")


# -- Sec. 13: RFF vs sparse (experiments/rff_vs_sparse.py) -------------------


def test_section_13_exact_sd():
    """'exact GP: **0.9655**'."""
    d = log("rff_vs_sparse")
    body = section("13.")
    m = re.search(r"exact GP:\s*\*\*([\d.]+)\*\*", body)
    assert m, "§13 exact GP sd not found"
    assert_rounds_to(d["exact_sd"], m.group(1), "§13 exact GP sd")


def test_section_13_sd_table():
    """All cells of the posterior-sd-at-gap-centre table."""
    d = log("rff_vs_sparse")
    body = section("13.")
    sd = d["sd_table"]
    for R_str, entry in sd.items():
        R = int(R_str)
        row = cells(body, str(R))
        # The RFF cell uses &nbsp; between the median and the bracket range.
        rff_text = row[1].replace("&nbsp;", " ").replace("\xa0", " ")
        rff_parts = rff_text.split("[")
        rff_med = rff_parts[0].strip()
        rff_range = rff_parts[1].rstrip("]").split(",")
        rff_min = rff_range[0].strip()
        rff_max = rff_range[1].strip()
        assert_rounds_to(entry["rff_median"], rff_med,
                         f"§13 RFF median sd R={R}")
        assert_rounds_to(entry["rff_min"], rff_min,
                         f"§13 RFF min sd R={R}")
        assert_rounds_to(entry["rff_max"], rff_max,
                         f"§13 RFF max sd R={R}")
        assert_rounds_to(entry["sgpr_quantile"], row[2],
                         f"§13 SGPR quantile sd R={R}")
        assert_rounds_to(entry["sgpr_grid"], row[3],
                         f"§13 SGPR grid sd R={R}")


def test_section_13_cost_to_accuracy_ranks():
    """The rank thresholds in the cost-to-accuracy table."""
    d = log("rff_vs_sparse")
    body = section("13.")
    c2a = d["c2a"]
    rff = c2a["RFF"]
    assert rff["both"] is None, "§13 RFF 'both' should be 'never'"
    assert rff["mean_only"] is None, "§13 RFF 'mean_only' should be 'never'"
    rff_row = cells(body, "RFF")
    assert rff["sd_only"]["rank"] == int(re.search(
        r"R\s*=\s*(\d+)", rff_row[1].replace("$", "")).group(1)), \
        "§13 RFF sd_only rank"
    sgpr = c2a["SGPR (quantile Z)"]
    sgpr_row = cells(body, "SGPR, quantile")
    for idx, crit in ((1, "sd_only"), (2, "mean_only"), (3, "both")):
        cell = sgpr_row[idx].replace("$", "")
        m = re.search(r"R\s*=\s*(\d+)", cell)
        assert m, f"§13 SGPR {crit} rank not found in cell {cell!r}"
        assert sgpr[crit]["rank"] == int(m.group(1)), \
            f"§13 SGPR {crit} rank"


def test_section_13_rff_gap_mean_error():
    """'its in-gap mean error is still 0.201 ... fallen only 3.1x'."""
    d = log("rff_vs_sparse")
    body = section("13.")
    m = re.search(
        r"in-gap mean error is still\s*\n?\s*([\d.]+).*?"
        r"fallen only ([\d.]+)",
        body, re.S)
    assert m, "§13 RFF gap mean error sentence not found"
    assert_rounds_to(d["rff_mean_err_last"], m.group(1),
                     "§13 RFF gap mean error at R=2048")
    ratio = d["rff_mean_err_64"] / d["rff_mean_err_last"]
    assert_rounds_to(ratio, m.group(2), "§13 RFF gap mean error fall ratio")


def test_section_13_rff_outside_gap_error():
    """'its error outside the gap is 0.006'."""
    d = log("rff_vs_sparse")
    body = section("13.")
    m = re.search(r"error outside the gap is (\d+\.\d+)", body)
    assert m, "§13 RFF outside-gap error not found"
    assert_rounds_to(d["rff_data_err_2048"], m.group(1),
                     "§13 RFF data error at R=2048")


def test_section_13_sgpr_r4_prior_return():
    """'at R=4 SGPR reports the gap sd as 1.0000 ... mean is off by 1.35'."""
    d = log("rff_vs_sparse")
    body = section("13.")
    m = re.search(
        r"gap sd\s+as (\d+\.\d+).*?mean is off by (\d+\.\d+)", body, re.S)
    assert m, "§13 SGPR R=4 prior-return sentence not found"
    assert_rounds_to(d["sgpr_sd_r4"], m.group(1), "§13 SGPR R=4 sd")
    assert_rounds_to(d["sgpr_mean_err_gap_r4"], m.group(2),
                     "§13 SGPR R=4 mean error")


def test_section_13_grid_counterweight():
    """'sd **0.371** at M=12 ... 2.6x overconfidence ... deficit of -0.66'."""
    d = log("rff_vs_sparse")
    body = section("13.")
    diag = d["dtc_diagnosis"]
    grid_row = [r for r in diag["rows"] if r["rule"] == "grid"][0]
    m = re.search(
        r"sd \*\*(\d+\.\d+)\*\* at \$M\s*=\s*(\d+)\$.*?"
        r"(\d+\.\d+).{0,5} overconfidence.*?"
        r"deficit of \$(-?\d+\.\d+)\$",
        body, re.S)
    assert m, "§13 grid counterweight sentence not found"
    assert_rounds_to(grid_row["sd"], m.group(1), "§13 grid sd at M=12")
    assert int(m.group(2)) == diag["M"], "§13 grid M mismatch"
    exact = diag["sd_exact"]
    ratio = exact / grid_row["sd"]
    assert_rounds_to(ratio, m.group(3), "§13 grid overconfidence ratio")
    assert_rounds_to(d["grid_deficit_12"], m.group(4),
                     "§13 grid worst deficit")


def test_section_13_dtc_diagnosis_table():
    """The DTC decomposition table at the gap centre."""
    d = log("rff_vs_sparse")
    body = section("13.")
    diag = d["dtc_diagnosis"]
    for row in diag["rows"]:
        rule = row["rule"]
        label = "data quantiles" if rule == "quantile" else "blind uniform grid"
        c = cells(body, label)
        c_clean = [v.replace("$", "") for v in c]
        assert_rounds_to(row["nearest_z"], c_clean[1],
                         f"§13 {rule} nearest z")
        assert_rounds_to(row["margin"], c_clean[2],
                         f"§13 {rule} margin")
        assert_rounds_to(row["u_term"], c_clean[3],
                         f"§13 {rule} u-term")
        assert_rounds_to(row["sd"], c_clean[4],
                         f"§13 {rule} sd")


def test_section_13_rff_worse_than_grid():
    """'RFF is still worse than the blind grid at every matched rank'."""
    d = log("rff_vs_sparse")
    sd = d["sd_table"]
    exact = d["exact_sd"]
    for R_str, entry in sd.items():
        rff_err = abs(entry["rff_median"] - exact)
        grid_err = abs(entry["sgpr_grid"] - exact)
        assert rff_err >= grid_err, (
            f"§13 at R={R_str} RFF err {rff_err:.4f} < grid err {grid_err:.4f}"
        )


# -- Sec. 15: the same questions at d = 2 (experiments/sparse2d.py) ----------

def _sec15_arms() -> dict:
    """§15's five arms, each read-out keyed by M: ``arms["optimized"]["gap"][128]``.

    The log stores an arm as parallel lists over the sweep, the way
    logs/sparse.json does. The three frozen rules and the optimized arm are
    fit to the uniform data; ``control`` is the optimized arm again, on the
    3:1 skew.
    """
    d = log("sparse2d")
    Ms = d["sweep"]["M"]
    arms = dict(d["sweep"]["frozen"], optimized=d["sweep"]["optimized"],
                control=d["control"]["optimized"])
    assert all(len(v) == len(Ms) for arm in arms.values() for v in arm.values())
    return {name: {key: dict(zip(Ms, v)) for key, v in arm.items()}
            for name, arm in arms.items()}


def _sec15_smooth(arm: dict, exact_l: float) -> dict:
    """``sparse2d.py``'s ``[smooth]`` flag for one arm, keyed by M.

    The script calls a cell "in the long-lengthscale basin" when its own fitted
    l is more than twice its exact GP's, and every sentence in §15 about
    escaping the basin is a sentence about that flag. The rule is one
    comparison, so it is repeated here rather than logged as booleans.
    """
    return {M: l > 2.0 * exact_l for M, l in arm["lengthscale"].items()}


def _sec15_basins(exact: dict) -> tuple:
    """One table of ML-II starts, split into (reached the ceiling, did not).

    "Reached" is within a nat. The two optima are hundreds of nats apart and
    starts that share one agree to better than 1e-9, so nothing sits near the
    line.
    """
    top = exact["log_marginal_likelihood"]
    good = [s for s in exact["starts"] if top - s["lml"] < 1.0]
    bad = [s for s in exact["starts"] if top - s["lml"] >= 1.0]
    return good, bad


def _sec15_table_Ms() -> list:
    """The M of each row of §15's gap table (the sweep also ran 4 and 8)."""
    return [int(M) for M in re.findall(r"^\| (\d+) \|", section("15."), flags=re.M)]


def _sec11_shift_under_the_skew() -> float:
    """§11's density shift at M = 64, from §11's own log: skewed minus uniform."""
    one_d = log("sparse")
    uniform = np.array(one_d["inducing_points"]["64"])
    skewed = np.array(one_d["control"]["inducing_points"]["64"])
    return float((skewed > 0).mean() - (uniform > 0).mean())


def test_section_15_setup():
    """The dimension, the sample size, and the counts the arms are built on."""
    d = log("sparse2d")
    c = d["control"]
    body = section("15.")
    assert int(quoted(body, r"So:\s+\$d = (\d+)\$, where the exact GP")) == d["d"]
    # Every later "$d = 2$" is this one. The only other d the section names is
    # the 20 it says nothing here tests.
    assert set(re.findall(r"\$d = (\d+)\$", body)) == {str(d["d"]), "20"}
    assert int(quoted(body, r"structure\. \$n = (\d+)\$\.")) == d["n"]
    assert int(quoted(body, r"seeding and (\d+) restarts")) == d["kmeans_restarts"]
    rules = quoted(body, r"(\w+) frozen rules and one optimized arm")
    assert SPELLED[rules.lower()] == len(d["sweep"]["frozen"])
    # The uniform arm splits its points evenly across x1 = 0, which is what
    # makes 0.500 the null for the share of Z in the fast half. The control
    # keeps n and moves a quarter of it: "the 3:1 skew", "only 400 points".
    assert 2 * d["n_fast"] == d["n"] == c["n_slow"] + c["n_fast"]
    slow, fast = quoted(body, r"the (\d+):(\d+) skew toward the slow half moves")
    assert c["n_slow"] * int(fast) == c["n_fast"] * int(slow), (
        f"§15 calls the skew {slow}:{fast}; the control drew {c['n_slow']} slow "
        f"points and {c['n_fast']} fast"
    )
    # "thinning the hard half 3:1", two paragraphs on, is the same skew.
    assert set(re.findall(r"\b(\d+):(\d+)\b", body)) == {(slow, fast)}
    left = quoted(body, r"The skewed arm leaves only (\d+) points in the fast half")
    assert int(left) == c["n_fast"] < d["n_fast"]


def test_section_15_multistart_table():
    exact = log("sparse2d")["exact"]
    body = section("15.")
    assert len(exact["starts"]) == 4
    for k, s in enumerate(exact["starts"]):
        i = s["init"]
        # Row 0 is §11's own initialization, and the README bolds the
        # lengthscale that makes it so.
        l0 = f"**{i['l']}**" if k == 0 else str(i["l"])
        init, s2, l, noise, lml = cells(body, f"({i['s2']}, {l0}, {i['noise_var']})")
        assert init == (f"({i['s2']}, {i['l']}, {i['noise_var']})"
                        + (", §11's" if k == 0 else ""))
        assert_rounds_to(s["s2"], s2, f"§15 start {k} fitted s2")
        assert_rounds_to(s["l"], l, f"§15 start {k} fitted l")
        assert_rounds_to(s["noise_var"], noise, f"§15 start {k} fitted noise")
        assert_rounds_to(s["lml"], lml, f"§15 start {k} log evidence")


def test_section_15_ml_ii_goes_to_the_wrong_optimum():
    """The paragraph around the table: 1222 nats, and which start pays them.

    "Every gap below is measured against the *best* start" is a statement about
    the script as much as the README, so the logged ceiling is checked to be
    the maximum over the starts rather than taken on trust, and the lengthscale
    the basin flag is scaled by is checked to be that same start's.
    """
    d = log("sparse2d")
    exact = d["exact"]
    body = section("15.")
    good, bad = _sec15_basins(exact)
    assert bad == exact["starts"][:1], "§15 says one start goes wrong, and that it is §11's"
    best = max(exact["starts"], key=lambda s: s["lml"])
    assert exact["log_marginal_likelihood"] == best["lml"]
    assert exact["lengthscale"] == best["l"]
    assert_rounds_to(best["lml"], quoted(body, r"the \*best\* start, (\d+\.\d+)\."),
                     "§15 ceiling")
    # "1222 nats below where every other start lands": one place, not three.
    assert max(s["lml"] for s in good) - min(s["lml"] for s in good) < 1e-6
    assert_rounds_to(best["lml"] - bad[0]["lml"],
                     quoted(body, r"lands the exact fit \*\*(\d+) nats\*\* below"),
                     "§15 basin separation")
    fitted, true = quoted(
        body, r"bad optimum fits \$\\sigma\^2 = ([\d.]+)\$ against a true noise "
              r"variance of\s+\*\*([\d.]+)\*\*")
    assert_rounds_to(bad[0]["noise_var"], fitted, "§15 noise at the bad optimum")
    # The truth is a setting, not a measurement, so it is held to the README
    # exactly (up to the last bit of 0.1 ** 2) and not to three decimals.
    assert math.isclose(d["noise_var_true"], float(true), rel_tol=1e-12), (
        f"§15 quotes a true noise variance of {true}; the run generated data "
        f"with {d['noise_var_true']!r}"
    )


def test_section_15_gap_table():
    arms = _sec15_arms()
    body = section("15.")
    columns = ("subset", "kmeans", "grid", "optimized")
    assert cells(body, "$M$ |")[1:] == [
        "frozen: random subset", "frozen: k-means", "frozen: grid", "optimized $Z$"]
    shown = _sec15_table_Ms()
    assert shown == log("sparse2d")["sweep"]["M"][-len(shown):] and len(shown) == 5
    for M in shown:
        row = cells(body, f"{M} |")[1:]
        assert len(row) == len(columns)
        for name, cell in zip(columns, row):
            assert_rounds_to(arms[name]["gap"][M], cell, f"§15 {name} gap at M={M}")


def test_section_15_kmeans_is_the_best_frozen_rule():
    """The two ratios at M = 256, and the ordering the heading rests on.

    "k-means is the right 2D replacement" is asserted on every row the README
    prints, not only the one it takes ratios at. The sweep's M = 8 row, which
    the table does not show, is the one place it is not true (2923 nats
    against the random subset's 2728), so the claim is held to the table.
    """
    arms = _sec15_arms()
    body = section("15.")
    vs_grid, vs_subset, M = quoted(
        body, r"\*\*: ([\d.]+)× better than a uniform grid and\s+([\d.]+)× better "
              r"than a random data subset at \$M = (\d+)\$")
    kmeans = arms["kmeans"]["gap"]
    assert_rounds_to(arms["grid"]["gap"][int(M)] / kmeans[int(M)], vs_grid,
                     "§15 grid over k-means")
    assert_rounds_to(arms["subset"]["gap"][int(M)] / kmeans[int(M)], vs_subset,
                     "§15 random subset over k-means")
    for M in _sec15_table_Ms():
        assert kmeans[M] < min(arms["subset"]["gap"][M], arms["grid"]["gap"][M]), (
            f"§15 calls k-means the right frozen rule; at M={M} it is not the best"
        )


def test_section_15_the_flat_column_is_the_basin_seen_from_the_sparse_side():
    """"The flat column at ~1222", and the sentence about who leaves it first.

    A sparse model whose own ML-II sits in the smooth basin cannot score above
    that optimum's evidence, so its gap has a floor at the basin separation.
    That floor is the claim, and it is checked on every arm at every M of the
    sweep up to the one the README names. The reason given for it (the fitted
    lengthscale is the long one) is checked on the rows the table prints: at
    M = 4, which it does not, two arms fit l near 1.0 and resolve nothing.

    This file's first run caught the next sentence. It read "all three frozen
    placements are still stuck at 1222" at M = 128, two paragraphs under a
    table whose k-means cell is 1171.38. Two are stuck. k-means has left the
    basin as well (its l is 0.718) and gained 51 nats for it, against the
    optimized arm's 607.
    """
    d = log("sparse2d")
    arms = _sec15_arms()
    body = section("15.")
    exact = d["exact"]
    separation = exact["log_marginal_likelihood"] - _sec15_basins(exact)[1][0]["lml"]
    assert_rounds_to(separation, quoted(body, r"The flat column at ~(\d+) is the same"),
                     "§15 flat column")
    uniform = ("subset", "kmeans", "grid", "optimized")
    smooth = {name: _sec15_smooth(arms[name], exact["lengthscale"]) for name in uniform}
    top = int(quoted(body, r"At\s+\$M \\le (\d+)\$ every arm's gap sits at the basin"))
    for M in (M for M in d["sweep"]["M"] if M <= top):
        for name in uniform:
            assert arms[name]["gap"][M] >= separation, (
                f"§15: {name} at M={M} is {arms[name]['gap'][M]:.2f} nats from the "
                f"ceiling, under the {separation:.2f} that separates the basins"
            )
            if M in _sec15_table_Ms():
                assert smooth[name][M], (
                    f"§15: {name} at M={M} did not take the smooth optimum"
                )
    # "Flat" is the last of those rows: all four arms within 1% of the floor.
    assert all(arms[name]["gap"][top] < 1.01 * separation for name in uniform)

    M, reached = quoted(body, r"at \$M = (\d+)\$ it reaches (\d+)\s+while")
    M = int(M)
    assert_rounds_to(arms["optimized"]["gap"][M], reached, f"§15 optimized gap at M={M}")
    n_stuck, n_frozen, stuck_at = quoted(
        body, r"while (\w+) of the (\w+) frozen placements are still stuck at (\d+)")
    frozen = sorted(d["sweep"]["frozen"])
    stuck = [name for name in frozen if smooth[name][M]]
    assert (len(stuck), len(frozen)) == (SPELLED[n_stuck], SPELLED[n_frozen])
    for name in stuck:
        assert_rounds_to(arms[name]["gap"][M], stuck_at, f"§15 {name} gap at M={M}")
    assert [name for name in frozen if name not in stuck] == ["kmeans"]
    assert_rounds_to(arms["kmeans"]["gap"][M],
                     quoted(body, r"the third,\s+k-means, has only reached (\d+)"),
                     f"§15 k-means gap at M={M}")
    # "Optimizing Z is what escapes first": M = 128 is the first M at which its
    # bound is under the floor, and no frozen rule is as far under it there.
    under = [m for m, gap in arms["optimized"]["gap"].items() if gap < separation]
    assert min(under) == M and not smooth["optimized"][M]
    assert all(arms["optimized"]["gap"][M] < arms[name]["gap"][M] for name in frozen)


def test_section_15_what_optimizing_z_was_worth_in_1d():
    """"In 1D optimizing Z was worth 1.3-2x in inducing points": §11's number.

    Recomputed from §11's log by the rule its own test uses (the smallest
    frozen M whose gap is no larger than the optimized arm's), because §11
    states the range without a check and §15 repeats it.
    """
    one_d = log("sparse")["sweep"]
    body = section("15.")
    lo, hi = quoted(body, r"In 1D optimizing \$Z\$\s+was worth ([\d.]+)–([\d.]+)× "
                          r"in\s+inducing points")
    worth = []
    for M, gap in zip(one_d["M"], one_d["optimized"]["gap"]):
        match = [Mf for Mf, g in zip(one_d["M"], one_d["frozen"]["gap"]) if g <= gap]
        if match:
            worth.append(min(match) / M)
    assert_rounds_to(min(worth), lo, "§15 least a free Z was worth in 1D")
    assert_rounds_to(max(worth), hi, "§15 most a free Z was worth in 1D")
    assert (lo, hi) == quoted(section("11."),
                              r"worth \*\*([\d.]+)–([\d.]+)× in inducing points\*\*")


def test_section_15_density_shift_and_the_1d_shift_it_is_set_against():
    """0.500 to 0.398, a shift of -0.102, "against 1D's -0.172 ... 59% of the size".

    The 1D half of that sentence read -0.150 and 68% until this file existed.
    §11 never measured -0.150: its log holds 36 of 64 inducing points in the
    fast half and 25 of 64 under the skew, which is -0.172. The -0.150 was 56%
    minus 41%, two rounded percentages of which the second comes from a
    docstring older than the run. So the 1D shift is read from logs/sparse.json
    here and not from anything §15's script prints.
    """
    arms = _sec15_arms()
    body = section("15.")
    before, after, M, shift, shift_1d, share = quoted(
        body, r"from\s+([\d.]+) to ([\d.]+) at \$M = (\d+)\$, a shift of "
              r"\*\*−([\d.]+)\*\* against 1D's −([\d.]+), same\s+sign and (\d+)% of "
              r"the size")
    M = int(M)
    assert M == max(arms["optimized"]["fast_share"]), "§15 reads the shift at the top M"
    uniform, skewed = arms["optimized"]["fast_share"][M], arms["control"]["fast_share"][M]
    assert_rounds_to(uniform, before, "§15 fast share on uniform data")
    assert_rounds_to(skewed, after, "§15 fast share under the skew")
    assert_rounds_to(skewed - uniform, "-" + shift, "§15 density shift")
    one_d = _sec11_shift_under_the_skew()
    assert_rounds_to(one_d, "-" + shift_1d, "§15's quote of §11's density shift")
    assert_rounds_to(100 * (skewed - uniform) / one_d, share,
                     "§15 shift as a share of §11's")


def test_section_15_the_skewed_arm_sits_at_its_own_smooth_optimum():
    """l = 1.950, "to four figures, the skewed data's *own* smooth optimum".

    The control's table of starts is the one thing in this section the script
    does not print, so before the log these numbers (0.5435, 1.9495, 768 nats,
    two starts of four) could not be traced to anything. They are right.
    """
    d = log("sparse2d")
    arms = _sec15_arms()
    body = section("15.")
    exact = d["control"]["exact"]
    good, bad = _sec15_basins(exact)
    best = max(exact["starts"], key=lambda s: s["lml"])
    assert exact["log_marginal_likelihood"] == best["lml"]
    assert exact["lengthscale"] == best["l"]

    reading, M_a, M_b, l_exact = quoted(
        body, r"it reads\s+\$\\ell = ([\d.]+)\$ at \$M = (\d+)\$ and again at "
              r"\$M = (\d+)\$, against its own exact GP's\s+\$\\ell = ([\d.]+)\$")
    for M in (int(M_a), int(M_b)):
        assert_rounds_to(arms["control"]["lengthscale"][M], reading,
                         f"§15 skewed-arm lengthscale at M={M}")
    assert_rounds_to(exact["lengthscale"], l_exact, "§15 control exact lengthscale")

    l_bad, l_good, apart, n_bad, n_starts, n_bad_before = quoted(
        body, r"at \$\\ell = ([\d.]+)\$ and \$\\ell = ([\d.]+)\$, (\d+) nats apart, and "
              r"now (\w+) of\s+the (\w+) starts fall into the bad one rather than "
              r"(\w+)\)")
    assert (len(bad), len(exact["starts"])) == (SPELLED[n_bad], SPELLED[n_starts])
    assert len(_sec15_basins(d["exact"])[1]) == SPELLED[n_bad_before]
    # "now ... rather than": the same four starts as the table above.
    assert [s["init"] for s in exact["starts"]] == [s["init"] for s in d["exact"]["starts"]]
    for s in bad:
        assert_rounds_to(s["l"], l_bad, "§15 control smooth-basin lengthscale")
        assert_rounds_to(best["lml"] - s["lml"], apart, "§15 control basin separation")
    for s in good:
        assert_rounds_to(s["l"], l_good, "§15 control short-basin lengthscale")
    # "the same two basins": two optima, each found twice, not four near misses.
    basins = quoted(body, r"exact GP has the same (\w+)\s+basins")
    assert SPELLED[basins] == sum(1 for basin in (good, bad) if basin)
    for basin in (good, bad):
        assert max(s["lml"] for s in basin) - min(s["lml"] for s in basin) < 1e-6

    again, figures = quoted(body, r"That ([\d.]+) is not a coincidence: it is, to "
                                  r"(\w+) figures")
    assert again == reading
    sig = SPELLED[figures]
    for M in (int(M_a), int(M_b)):
        sparse_l = arms["control"]["lengthscale"][M]
        assert f"{sparse_l:.{sig - 1}e}" == f"{bad[0]['l']:.{sig - 1}e}", (
            f"§15 says the skewed arm's l at M={M} is its exact GP's smooth optimum "
            f"to {figures} figures: {sparse_l!r} against {bad[0]['l']!r}"
        )
        # The same statement in the units of the bound. A model sitting on
        # that optimum is as far from the ceiling as the optimum is.
        assert_rounds_to(arms["control"]["gap"][M], apart,
                         f"§15 skewed-arm gap at M={M}, against its basin separation")


def test_section_15_which_arm_leaves_the_basin_and_where():
    """"never escapes ... at any M run here", and the one M the section excepts.

    Two readings of "never escapes", and the section needs both. In the units
    of the bound it has no exception: the skewed arm's gap is never under its
    own basin separation, at any M. By the script's flag there is one, M = 4,
    where four inducing points fit l near 1.0 on both arms (1.02 and 1.01),
    short of twice the exact GP's and resolving nothing. The README sets that
    cell aside itself ("the only M where both arms are out of the basin"), so
    the flag is asserted with that exception and not without it.
    """
    d = log("sparse2d")
    arms = _sec15_arms()
    body = section("15.")
    Ms = d["sweep"]["M"]
    in_basin = _sec15_smooth(arms["optimized"], d["exact"]["lengthscale"])
    in_basin_skewed = _sec15_smooth(arms["control"], d["control"]["exact"]["lengthscale"])

    only, share, adrift = quoted(
        body, r"The only \$M\$ where both arms are out of the basin is \$M = (\d+)\$, "
              r"where\s+both read ([\d.]+) and the bound is (\d+) nats adrift")
    only = int(only)
    assert [M for M in Ms if not (in_basin[M] or in_basin_skewed[M])] == [only]
    for name in ("optimized", "control"):
        assert_rounds_to(arms[name]["fast_share"][only], share,
                         f"§15 {name} fast share at M={only}")
    # Written to the nearest hundred, and it is the uniform arm's bound (the
    # one the table is about). The skewed arm's is 2340 nats adrift.
    assert round(arms["optimized"]["gap"][only], -2) == float(adrift)

    exact = d["control"]["exact"]
    separation = exact["log_marginal_likelihood"] - _sec15_basins(exact)[1][0]["lml"]
    assert all(gap >= separation for gap in arms["control"]["gap"].values()), (
        "§15 says the skewed arm never escapes its long-lengthscale basin"
    )
    assert [M for M in Ms if not in_basin_skewed[M]] == [only]
    assert int(quoted(body, r"at every \$M\$ up to (\d+)")) == max(Ms)

    M_out, l_out = quoted(body, r"The uniform arm escapes\s+at \$M = (\d+)\$ "
                                r"\(\$\\ell = ([\d.]+)\$\)")
    M_out = int(M_out)
    assert [M for M in Ms if not in_basin[M]] == [only] + [M for M in Ms if M >= M_out]
    assert_rounds_to(arms["optimized"]["lengthscale"][M_out], l_out,
                     f"§15 uniform-arm lengthscale at M={M_out}")


def test_section_15_spacing_in_fitted_lengthscales():
    """1.02 and 0.74 (frozen k-means 0.81 and 0.64), against §11's "about 0.7".

    "Does transfer" rests on the M = 256 cell, the only one whose bound is
    worth reading, so that is the cell held to §11's number, at the one decimal
    §11 quotes it to. The smaller rows are "not comparable, because their l is
    the smooth basin's", which is true of every one of them but M = 4: the cell
    the section has already set aside, and the 3.65 end of the range.
    """
    d = log("sparse2d")
    arms = _sec15_arms()
    body = section("15.")
    Ms = d["sweep"]["M"]
    ratio = {name: {M: arms[name]["spacing"][M] / arms[name]["lengthscale"][M]
                    for M in Ms} for name in ("optimized", "kmeans")}
    r_a, M_a, r_b, M_b, k_a, k_b = quoted(
        body, r"the escaped cells read \*\*([\d.]+)\*\* at \$M = (\d+)\$ and "
              r"\*\*([\d.]+)\*\* at \$M = (\d+)\$\s+\(frozen k-means: ([\d.]+) and "
              r"([\d.]+)\)")
    M_a, M_b = int(M_a), int(M_b)
    in_basin = _sec15_smooth(arms["optimized"], d["exact"]["lengthscale"])
    assert [M for M in Ms if M >= M_a] == [M_a, M_b]
    assert not (in_basin[M_a] or in_basin[M_b]), "§15 calls these the escaped cells"
    assert_rounds_to(ratio["optimized"][M_a], r_a, f"§15 spacing over l at M={M_a}")
    assert_rounds_to(ratio["optimized"][M_b], r_b, f"§15 spacing over l at M={M_b}")
    assert_rounds_to(ratio["kmeans"][M_a], k_a, f"§15 frozen k-means spacing at M={M_a}")
    assert_rounds_to(ratio["kmeans"][M_b], k_b, f"§15 frozen k-means spacing at M={M_b}")

    lo, hi = quoted(body, r"The smaller-\$M\$ rows read ([\d.]+)–([\d.]+) and are not\s+"
                          r"comparable")
    smaller = [M for M in Ms if M < M_a]
    assert_rounds_to(min(ratio["optimized"][M] for M in smaller), lo,
                     "§15 smallest spacing over l below the escape")
    assert_rounds_to(max(ratio["optimized"][M] for M in smaller), hi,
                     "§15 largest spacing over l below the escape")
    assert [M for M in smaller if not in_basin[M]] == [min(Ms)]

    portable = quoted(body, r"spacing of about ([\d.]+) fitted lengthscales")
    assert portable == quoted(section("11."), r"about\s+\*\*([\d.]+) fitted lengthscales\*\*")
    assert_rounds_to(ratio["optimized"][M_b], portable,
                     f"§15 spacing over l at M={M_b}, against §11's transferable number")


def test_section_15_the_budget_does_not_transfer():
    """54 nats at M = 256, against the two 1D rows §15 retypes from §11."""
    one_d = log("sparse")
    d = log("sparse2d")
    arms = _sec15_arms()
    body = section("15.")
    gaps_1d = dict(zip(one_d["sweep"]["M"], one_d["sweep"]["optimized"]["gap"]))
    gap_a, M_a, gap_b, M_b = quoted(
        body, r"§11 reached a ([\d.]+)-nat gap at \$M = (\d+)\$\s+and ([\d.]+e−\d+) at "
              r"\$M = (\d+)\$")
    M_a, M_b = int(M_a), int(M_b)
    assert_rounds_to(gaps_1d[M_a], gap_a, f"§15's quote of §11's gap at M={M_a}")
    assert_formats_to(gaps_1d[M_b], gap_b.replace("−", "-"),
                      f"§15's quote of §11's gap at M={M_b}")

    M, reach, looser, M_ref = quoted(
        body, r"needs \$M = (\d+)\$ to reach (\d+) nats, (\d+)× looser than 1D managed "
              r"at \$M = (\d+)\$")
    M = int(M)
    gap = arms["optimized"]["gap"][M]
    assert M == max(d["sweep"]["M"]) and int(M_ref) == M_a
    assert_rounds_to(gap, reach, f"§15 optimized gap at M={M}")
    assert_rounds_to(gap / gaps_1d[M_a], looser, f"§15 gap over §11's at M={M_a}")
    orders, M_row, times = quoted(
        body, r"and\s+(\w+) orders of magnitude looser than 1D's \$M = (\d+)\$ row, at "
              r"(\w+) times the\s+inducing points")
    assert int(M_row) == M_b
    assert math.floor(math.log10(gap / gaps_1d[M_b])) == SPELLED[orders], (
        f"§15 says {orders} orders of magnitude; the ratio is {gap / gaps_1d[M_b]:.2e}"
    )
    assert M == SPELLED[times] * M_b
    # "one more dimension and twice the data": §11's inducing points are a flat
    # list of scalars, and its n is the 800 its own section quotes.
    assert np.ndim(one_d["inducing_points"][str(M_b)]) == 1 and d["d"] == 2
    n_1d = int(quoted(section("11."), r"with \$n = (\d+)\$ split 50/50"))
    assert quoted(body, r"one more dimension and (\w+) the\s+data") == "twice"
    assert d["n"] == 2 * n_1d


def test_section_15_limitations_paragraph():
    """The Limitations bullet carries its own copy of §15's numbers."""
    one_d = log("sparse")
    d = log("sparse2d")
    arms = _sec15_arms()
    para = quoted(README, r"(\*\*The sparse results now reach \$d = 2\$[\s\S]*?)"
                          r"\n(?:- \*\*|## )")
    assert int(quoted(para, r"The sparse results now reach \$d = (\d+)\$")) == d["d"]
    # ... and the d = 10 and d = 20 it names are the ones nothing here tests.
    assert set(re.findall(r"\$d = (\d+)\$", para)) == {str(d["d"]), "10", "20"}

    portable, ratio, M = quoted(
        para, r"spacing ≈ ([\d.]+) fitted\s+lengthscales\" transfers \(([\d.]+) at "
              r"\$M = (\d+)\$\)")
    M = int(M)
    assert portable == quoted(section("11."), r"about\s+\*\*([\d.]+) fitted lengthscales\*\*")
    assert_rounds_to(arms["optimized"]["spacing"][M] / arms["optimized"]["lengthscale"][M],
                     ratio, f"Limitations spacing over l at M={M}")

    # "never escapes the long-lengthscale optimum at any M run": in the units
    # of the bound, where it has no exception (see the test above for M = 4).
    assert re.search(r"never escapes the\s+long-lengthscale optimum at any \$M\$ run", para)
    exact = d["control"]["exact"]
    separation = exact["log_marginal_likelihood"] - _sec15_basins(exact)[1][0]["lml"]
    assert min(arms["control"]["gap"].values()) >= separation
    top = max(d["sweep"]["M"])
    shift = arms["control"]["fast_share"][top] - arms["optimized"]["fast_share"][top]
    assert_rounds_to(shift, "-" + quoted(para, r"the −([\d.]+)\s+shift that looks like"),
                     "Limitations density shift")

    M, gap, gap_1d, M_1d = quoted(
        para, r"\(\$M = (\d+)\$ for a (\d+)-nat gap, where 1D reached ([\d.]+) nats at\s+"
              r"\$M = (\d+)\$\)")
    assert_rounds_to(arms["optimized"]["gap"][int(M)], gap, "Limitations gap at d = 2")
    gaps_1d = dict(zip(one_d["sweep"]["M"], one_d["sweep"]["optimized"]["gap"]))
    assert_rounds_to(gaps_1d[int(M_1d)], gap_1d, "Limitations gap in 1D")


# -- Sec. 16: Laplace (experiments/laplace.py) -------------------------------

def _sec16():
    """§16, cut at the next `##` heading in case it is ever the last `###` one."""
    return section("16.").split("\n## ", 1)[0]


def _sec16_tables():
    """§16's amplitude and size sweeps share row labels, so split them first."""
    body = _sec16()
    amp, rest = body.split("**And $n$ barely moves it", 1)
    return amp, rest


def _sec16_gradient_rows():
    body = _sec16()
    after = body.split("24 points, 15% flipped labels", 1)[1]
    lines = after.lstrip("\n").splitlines()
    rows = []
    for ln in lines[next(k for k, x in enumerate(lines) if x.startswith("|")):]:
        if not ln.startswith("|"):
            break
        rows.append(ln)
    return [[c.strip().replace("**", "").replace("−", "-")
             for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]
            for r in rows if not r.startswith("| kernel") and not r.startswith("|---")]


def test_section_16_gaussian_control_is_exact():
    c = log("laplace")["control"]
    row = cells(_sec16(), "max abs. difference")
    # Rounding residue, so the claim is the bound and not the digits: they moved
    # (mean 1.8e-14 -> 2.6e-14) when an OS update changed the BLAS.
    for key, cell in zip(("mean", "var", "log_ml"), row[1:4]):
        assert cell.startswith("< "), f"Sec. 16 control {key}: {cell!r} is not a bound"
        assert c[key] < float(cell[2:]), f"Sec. 16 control {key} diff {c[key]}"
    assert int(row[4]) == c["n_iter"] == 2
    assert "Two iterations" in _sec16()


def test_section_16_amplitude_table():
    amp_rows = log("laplace")["amplitude"]
    amp, _ = _sec16_tables()
    header = cells(amp, "$s^2$")[1:]
    assert [float(h) for h in header] == [r["s2"] for r in amp_rows]
    for label, key in [
        (r"$\log \hat Z - \log Z$ (nats)", "log_Z_err"),
        ("oracle's own sd", "log_Z_sd"),
        (r"$\max_x \lvert \Delta p \rvert$", "prob_err"),
        ("latent sd, Laplace / exact", "latent_sd_ratio"),
        ("oracle ESS fraction", "ess_frac"),
    ]:
        printed = cells(amp, label)[1:]
        assert len(printed) == len(amp_rows)
        for r, cell in zip(amp_rows, printed):
            assert_rounds_to(r[key], cell, f"Sec. 16 amplitude {label} s2={r['s2']}")


def test_section_16_error_is_one_signed_and_grows_with_the_prior():
    rows = log("laplace")["amplitude"] + log("laplace")["size"]
    assert all(r["log_Z_err"] < 0 for r in rows), "evidence not always under"
    assert all(r["latent_sd_ratio"] < 1 for r in rows), "latent sd not always narrow"
    amp = log("laplace")["amplitude"]
    errs = [-r["log_Z_err"] for r in amp]
    dps = [r["prob_err"] for r in amp]
    assert errs == sorted(errs) and dps == sorted(dps)
    body = _sec16()
    assert_rounds_to(errs[-1] / errs[0],
                     quoted(body, r"evidence error grows (\d+)×"),
                     "Sec. 16 evidence-error growth over s2")
    assert_rounds_to(dps[-1] / dps[0],
                     quoted(body, r"worst\s+probability error (\d+)×"),
                     "Sec. 16 probability-error growth over s2")


def test_section_16_size_table():
    size_rows = log("laplace")["size"]
    _, rest = _sec16_tables()
    header = cells(rest, "$n$")[1:]
    assert [int(h) for h in header] == [r["n"] for r in size_rows]
    for label, key in [
        (r"$\log \hat Z - \log Z$", "log_Z_err"),
        ("oracle's own sd", "log_Z_sd"),
        (r"$\max_x \lvert \Delta p \rvert$", "prob_err"),
        ("oracle ESS fraction", "ess_frac"),
    ]:
        printed = cells(rest, label)[1:]
        assert len(printed) == len(size_rows)
        for r, cell in zip(size_rows, printed):
            assert_rounds_to(r[key], cell, f"Sec. 16 size {label} n={r['n']}")


def test_section_16_size_prose():
    s = log("laplace")["size"]
    first, last = s[0], s[-1]
    body = _sec16()
    growth = last["log_Z_err"] / first["log_Z_err"]
    assert_rounds_to(growth, quoted(body, r"error grows ([\d.]+)× while \$n\$ grows"),
                     "Sec. 16 evidence error growth over n")
    assert int(quoted(body, r"while \$n\$ grows (\d+)×")) == last["n"] // first["n"]
    assert_rounds_to((last["n"] / first["n"]) / growth,
                     quoted(body, r"it falls ([\d.]+)×, which is the concentration"),
                     "Sec. 16 per-observation fall")
    assert_rounds_to(first["ess_frac"] / last["ess_frac"],
                     quoted(body, r"effective sample size falls (\d+)× across"),
                     "Sec. 16 oracle ESS fall")
    assert_rounds_to(last["log_Z_sd"] / first["log_Z_sd"],
                     quoted(body, r"standard error\s+grows (\d+)×"),
                     "Sec. 16 oracle sd growth")
    assert_rounds_to(abs(last["log_Z_err"]) / last["log_Z_sd"],
                     quoted(body, r"measurement is ([\d.]+) standard errors"),
                     "Sec. 16 n=32 significance")


def test_section_16_plugin_shortcut():
    d = log("laplace")["demo"]
    body = _sec16()
    assert_rounds_to(d["plugin_gap"], quoted(body, r"reaches \*\*([\d.]+) in probability"),
                     "Sec. 16 plug-in gap")
    assert_rounds_to(d["laplace_err"],
                     quoted(body, r"against the exact answer is ([\d.]+)\*\*"),
                     "Sec. 16 Laplace probability error on the demo")
    assert_rounds_to(d["plugin_gap"] / d["laplace_err"],
                     quoted(body, r"The shortcut is ([\d.]+)× worse"),
                     "Sec. 16 plug-in over Laplace")


def test_section_16_grid_search_table():
    surf = {s["flip"]: s for s in log("laplace")["surfaces"]}
    body = _sec16()
    for label, flip in [("separable", 0.0), ("15% flipped", 0.15)]:
        row = cells(body, label)
        s = surf[flip]
        assert s["edges"] == [], f"Sec. 16 {label} grid argmax is on an edge"
        assert_rounds_to(s["best"][0], row[1], f"Sec. 16 {label} s2")
        assert_rounds_to(s["best"][1], row[2], f"Sec. 16 {label} l")
        assert_rounds_to(s["best_log_ml"], row[3], f"Sec. 16 {label} log Z")
    assert_rounds_to(surf[0.0]["best"][0],
                     quoted(body, r"finds the real one at \$s\^2 = (\d+)\$"),
                     "Sec. 16 widened-grid optimum")
    assert_rounds_to(surf[0.0]["best"][0] / surf[0.15]["best"][0],
                     quoted(body, r"The amplitude moves \*\*(\d+)×\*\*"),
                     "Sec. 16 amplitude ratio")
    assert surf[0.0]["best"][1] == surf[0.15]["best"][1], "lengthscale moved"


def test_section_16_gradient_vs_grid_table():
    rbf, rq = log("laplace")["gradient"]
    rows = _sec16_gradient_rows()
    assert len(rows) == 4
    rbf_grid, rbf_adam, rq_grid, rq_adam = rows

    assert int(rbf_grid[2]) == rbf["grid"]["fits"]
    s2, l = re.findall(r"= ([\d.]+)\$", rbf_grid[3])
    assert_rounds_to(rbf["grid"]["best"][0], s2, "Sec. 16 RBF grid s2")
    assert_rounds_to(rbf["grid"]["best"][1], l, "Sec. 16 RBF grid l")
    assert_rounds_to(rbf["grid"]["log_ml"], rbf_grid[4], "Sec. 16 RBF grid log Z")

    assert rbf_adam[2] == f"{rbf['ascents'][0]['fits']} each"
    s2, l = re.findall(r"\$([\d.]+)\$", rbf_adam[3])
    for a in rbf["ascents"]:  # "all three"
        assert_rounds_to(a["theta"][0], s2, "Sec. 16 RBF ascent s2")
        assert_rounds_to(a["theta"][1], l, "Sec. 16 RBF ascent l")
        assert_rounds_to(a["log_ml"], rbf_adam[4], "Sec. 16 RBF ascent log Z")

    assert int(rq_grid[2]) == rq["grid"]["fits"]
    assert rq["grid"]["edges"] == [2], "RQ grid argmax should sit on the alpha edge"
    assert_rounds_to(rq["grid"]["best"][2], quoted(rq_grid[3], r"alpha = (\d+)\$"),
                     "Sec. 16 RQ grid alpha")
    assert_rounds_to(rq["grid"]["log_ml"], rq_grid[4], "Sec. 16 RQ grid log Z")

    alphas = re.findall(r"\$?([\d.]+)\$", rq_adam[3])
    assert len(alphas) == 3
    for a, cell in zip(sorted(x["theta"][2] for x in rq["ascents"]), alphas):
        assert_rounds_to(a, cell, "Sec. 16 RQ ascent alpha (listed ascending)")
    lo, hi = [c.strip() for c in rq_adam[4].split("…")]
    lms = [a["log_ml"] for a in rq["ascents"]]
    assert_rounds_to(min(lms), lo, "Sec. 16 RQ ascent worst log Z")
    assert_rounds_to(max(lms), hi, "Sec. 16 RQ ascent best log Z")
    assert all(lm > rq["grid"]["log_ml"] for lm in lms), "ascents should beat the grid"


def test_section_16_gradient_prose():
    rbf, rq = log("laplace")["gradient"]
    body = _sec16()
    assert_rounds_to(100 * rbf["ascents"][0]["fits"] / rbf["grid"]["fits"],
                     quoted(body, r"at (\d+)% of the cost"), "Sec. 16 ascent cost share")
    assert_rounds_to(rq["grid"]["fits"] / rbf["grid"]["fits"],
                     quoted(body, r"The grid spends (\d+)× more fits"),
                     "Sec. 16 RQ grid over RBF grid")
    alphas = [a["theta"][2] for a in rq["ascents"]]
    s2s = [a["theta"][0] for a in rq["ascents"]]
    ls = [a["theta"][1] for a in rq["ascents"]]
    lms = [a["log_ml"] for a in rq["ascents"]]
    spread = lambda v: 100 * (max(v) - min(v)) / np.mean(v)  # noqa: E731
    assert_rounds_to(max(alphas) / min(alphas),
                     quoted(body, r"factor of (\d+) apart while"), "Sec. 16 alpha spread")
    assert_rounds_to(spread(s2s), quoted(body, r"on \$s\^2\$ to ([\d.]+)%"),
                     "Sec. 16 RQ ascent s2 spread")
    assert_rounds_to(spread(ls), quoted(body, r"on \$\\ell\$ to ([\d.]+)%"),
                     "Sec. 16 RQ ascent l spread")
    assert_rounds_to(max(lms) - min(lms),
                     quoted(body, r"evidence to ([\d.]+) nats"), "Sec. 16 evidence spread")


def test_section_16_limitations_paragraph():
    """The Limitations bullet carries its own copy of §16's numbers."""
    L = log("laplace")
    amp, size = L["amplitude"], L["size"]
    rq = L["gradient"][1]
    para = quoted(README, r"(\*\*Non-Gaussian likelihoods reach as far as Laplace[\s\S]*?)\n(?:- \*\*|## )")
    assert_rounds_to(-amp[0]["log_Z_err"], quoted(para, r": ([\d.]+)\s+nats at \$s\^2=0.25\$"),
                     "Limitations evidence error at s2=0.25")
    assert_rounds_to(-amp[-1]["log_Z_err"], quoted(para, r"and ([\d.]+) at \$s\^2=64\$"),
                     "Limitations evidence error at s2=64")
    assert_rounds_to(size[-1]["log_Z_err"] / size[0]["log_Z_err"],
                     quoted(para, r"moves it\s+([\d.]+)×"), "Limitations growth over n")
    assert_rounds_to(size[0]["ess_frac"] / size[-1]["ess_frac"],
                     quoted(para, r"falls (\d+)× between"), "Limitations oracle ESS fall")
    lms = [a["log_ml"] for a in rq["ascents"]]
    assert_rounds_to(max(lms) - min(lms), quoted(para, r"evidence to ([\d.]+) nats"),
                     "Limitations evidence spread")
    alphas = [a["theta"][2] for a in rq["ascents"]]
    assert_rounds_to(max(alphas) / min(alphas), quoted(para, r"a factor of (\d+)\s+apart"),
                     "Limitations alpha spread")


# -- Sec. 17: expectation propagation (experiments/ep.py) --------------------

def _sec17():
    return section("17.").split("\n## ", 1)[0]


def _sec17_tables():
    body = _sec17()
    amp, rest = body.split("**And unlike Laplace's", 1)
    return amp, rest.split(_ML2_MARK, 1)[0]


_ML2_MARK = "**ML-II through each approximation.**"


def _sec17_ml2():
    """The ML-II half of §17, split into its flipped and separable parts."""
    body = _sec17().split(_ML2_MARK, 1)[1].split("**What this does not do.**", 1)[0]
    flipped, sep = body.split("**With separable labels it matters", 1)
    return flipped, sep


def test_section_17_gaussian_control_is_exact():
    c = log("ep")["control"]
    row = cells(_sec17(), "max abs. difference")
    for key, cell in zip(("mean", "var", "log_ml"), row[1:4]):
        assert cell.startswith("< "), f"Sec. 17 control {key}: {cell!r} is not a bound"
        assert c[key] < float(cell[2:]), f"Sec. 17 control {key} diff {c[key]}"
    assert int(row[4]) == c["n_sweeps"] == 2


def test_section_17_laplace_rows_are_section_16s_numbers():
    """Same data, kernels, seeds and samples: the shared columns must agree."""
    for sweep in ("amplitude", "size"):
        for a, b in zip(log("ep")[sweep], log("laplace")[sweep]):
            assert abs(a["laplace_log_ml"] - b["log_ml"]) < 1e-9
            assert abs(a["log_Z"] - b["log_Z"]) < 1e-9
            assert abs(a["laplace_prob_err"] - b["prob_err"]) < 1e-9


def _exact_row(text, label):
    """Cells of the one row whose label is exactly ``label``.

    ``cells`` matches by prefix, and §17 has both "oracle's own sd" and
    "oracle's own sd of $p$".
    """
    hits = [ln for ln in text.splitlines()
            if ln.startswith("|") and ln.strip("| ").split("|")[0].strip() == label]
    assert len(hits) == 1, f"{label!r} labels {len(hits)} rows"
    return [c.strip().replace("−", "-").lstrip("+")
            for c in hits[0].strip().strip("|").split("|")][1:]


def test_section_17_amplitude_table():
    rows = log("ep")["amplitude"]
    amp, _ = _sec17_tables()
    assert [float(h) for h in cells(amp, "$s^2$")[1:]] == [r["s2"] for r in rows]
    for label, get in [
        (r"Laplace $\log \hat Z - \log Z$ (nats)", lambda r: r["laplace_log_Z_err"]),
        (r"EP $\log Z_{EP} - \log Z$ (nats)", lambda r: r["ep_log_Z_err"]),
        ("oracle's own sd", lambda r: r["log_Z_sd"]),
        ("second oracle minus first", lambda r: r["t_log_Z"] - r["log_Z"]),
        (r"Laplace $\max \lvert\Delta p\rvert$", lambda r: r["laplace_prob_err"]),
        (r"EP $\max \lvert\Delta p\rvert$", lambda r: r["ep_prob_err"]),
        ("oracle's own sd of $p$", lambda r: r["prob_sd"]),
        ("Laplace latent sd / exact", lambda r: r["laplace_sd_ratio"]),
        ("EP latent sd / exact", lambda r: r["ep_sd_ratio"]),
    ]:
        printed = _exact_row(amp, label)
        assert len(printed) == len(rows), label
        for r, cell in zip(rows, printed):
            assert_rounds_to(get(r), cell, f"Sec. 17 amplitude {label} s2={r['s2']}")
    assert [int(c) for c in _exact_row(amp, "EP sweeps")] == [r["ep_sweeps"] for r in rows]


def test_section_17_amplitude_prose():
    rows = log("ep")["amplitude"]
    amp, _ = _sec17_tables()
    by = {r["s2"]: r for r in rows}
    # probability error at or below the oracle's sd up to s2=4 ("at or near")
    for s2 in (0.25, 1.0):
        assert by[s2]["ep_prob_err"] < by[s2]["prob_sd"]
    assert by[4.0]["ep_prob_err"] < 1.5 * by[4.0]["prob_sd"]
    for s2, word in ((16.0, "13"), (64.0, "10")):
        assert_rounds_to(by[s2]["laplace_prob_err"] / by[s2]["ep_prob_err"], word,
                         f"Sec. 17 probability ratio at s2={s2}")
    assert "13 and 10\ntimes smaller" in amp
    for s2 in (0.25, 1.0):
        assert abs(by[s2]["ep_log_Z_err"]) < by[s2]["log_Z_sd"]
    for s2, pct in ((4.0, "81"), (64.0, "27")):
        assert_rounds_to(100 * (1 - by[s2]["ep_log_Z_err"] / by[s2]["laplace_log_Z_err"]),
                         pct, f"Sec. 17 evidence error removed at s2={s2}")
    assert_rounds_to(-by[64.0]["ep_log_Z_err"], "0.127", "Sec. 17 EP shortfall at s2=64")
    assert -by[64.0]["ep_log_Z_err"] > 20 * by[64.0]["log_Z_sd"]
    assert_rounds_to(100 * (1 - by[64.0]["ep_sd_ratio"]), "4.9", "EP latent sd shortfall")
    assert_rounds_to(100 * (1 - by[64.0]["laplace_sd_ratio"]), "7.1", "Laplace sd shortfall")
    t_ess = [r["t_ess_frac"] for r in rows]
    p_ess = [r["ess_frac"] for r in rows]
    assert_rounds_to(100 * min(t_ess), "41", "t-oracle ESS min")
    assert_rounds_to(100 * max(t_ess), "61", "t-oracle ESS max")
    assert_rounds_to(100 * min(p_ess), "2.8", "prior-oracle ESS min")
    assert_rounds_to(100 * max(p_ess), "27", "prior-oracle ESS max")
    assert max(abs(r["t_log_Z"] - r["log_Z"]) for r in rows) <= 0.00255
    assert "41% to 61%" in amp and "2.8% to 27%" in amp


def test_section_17_size_table_and_prose():
    rows = log("ep")["size"]
    _, size = _sec17_tables()
    assert [int(h) for h in cells(size, "$n$")[1:]] == [r["n"] for r in rows]
    for label, get in [
        ("Laplace error vs second oracle", lambda r: r["laplace_log_ml"] - r["t_log_Z"]),
        ("EP error vs second oracle", lambda r: r["ep_log_ml"] - r["t_log_Z"]),
        ("second oracle's sd", lambda r: r["t_log_Z_sd"]),
        ("prior oracle's sd", lambda r: r["log_Z_sd"]),
        (r"Laplace $\max", lambda r: r["laplace_prob_err"]),
        (r"EP $\max", lambda r: r["ep_prob_err"]),
    ]:
        printed = cells(size, label)[1:]
        assert len(printed) == len(rows), label
        for r, cell in zip(rows, printed):
            assert_rounds_to(get(r), cell, f"Sec. 17 size {label} n={r['n']}")
    lap = [-(r["laplace_log_ml"] - r["t_log_Z"]) for r in rows]
    ep = [-(r["ep_log_ml"] - r["t_log_Z"]) for r in rows]
    assert_rounds_to(min(lap), "0.086", "Laplace size min")
    assert_rounds_to(max(lap), "0.125", "Laplace size max")
    assert "within 0.086 to 0.125" in size
    assert all(e <= 0.25 * la for e, la in zip(ep[1:], lap[1:])), "not a quarter or less"
    assert abs(ep[0]) < rows[0]["t_log_Z_sd"]                  # "near zero at n = 4"
    assert max(r["t_log_Z_sd"] for r in rows) < 0.00305       # "at or below 0.003"
    assert_rounds_to(rows[-1]["log_Z_sd"], "0.027", "prior oracle sd at n=32")
    for r in rows[-2:]:                                       # n >= 24
        assert r["ep_prob_err"] < r["prob_sd"]
        assert_rounds_to(r["prob_sd"], "0.005", f"prior oracle p sd n={r['n']}")
    # EP's evidence error is the smaller one in every cell of both sweeps
    assert all(abs(r["ep_log_Z_err"]) < abs(r["laplace_log_Z_err"])
               for r in log("ep")["amplitude"] + rows)


def test_section_17_ml2_flipped_table_and_prose():
    f = log("ep")["ml2"]["flipped"]
    text, _ = _sec17_ml2()
    assert f["n"] == 24 and f["flip"] == 0.15 and f["steps"] == 250
    assert f["start"] == [1.0, 1.0]
    assert "$n = 24$" in text and "15%" in text and "250 Adam steps" in text
    for label, arm in (("Laplace's evidence", "laplace"), ("EP's evidence", "ep")):
        row = cells(text, label)
        for key, cell in zip(("s2", "l", "laplace_log_ml", "ep_log_ml", "t_log_Z",
                              "t_log_Z_sd"), row[1:]):
            assert_rounds_to(f[arm][key], cell, f"Sec. 17 ML-II flipped {arm} {key}")
        # "twice the steps moves neither optimum in the fourth digit"
        for a, b in zip((f[arm]["s2"], f[arm]["l"]), f[arm]["theta_2x"]):
            assert abs(a - b) < 5e-4 * abs(a)
        assert f[arm]["grad_norm"] < 1e-5
    lap, ep = f["laplace"], f["ep"]
    # each ascent did land on the higher point of its own surface
    assert lap["laplace_log_ml"] > ep["laplace_log_ml"]
    assert ep["ep_log_ml"] > lap["ep_log_ml"]
    assert_rounds_to(100 * (ep["s2"] / lap["s2"] - 1), "17", "EP amplitude excess")
    assert_rounds_to(100 * (1 - ep["l"] / lap["l"]), "6", "EP lengthscale deficit")
    assert "17% more amplitude and a 6% shorter" in text
    gain = ep["t_log_Z"] - lap["t_log_Z"]
    assert gain == f["oracle_gain_ep_over_laplace"]
    assert_rounds_to(gain, quoted(text, r"is (0\.\d+) nats higher"), "oracle gain")
    sd = math.hypot(ep["t_log_Z_sd"], lap["t_log_Z_sd"])
    assert_rounds_to(gain / sd, quoted(text, r"\n(\d\.\d) times the oracle's sd"),
                     "oracle gain in sds")
    assert_rounds_to(f["max_prob_diff"], quoted(text, r"differ by at most (0\.\d+)"),
                     "max probability difference")


def test_section_17_ml2_separable_table():
    s = log("ep")["ml2"]["separable"]
    _, text = _sec17_ml2()
    # the grid is a geomspace, so 64 is stored as 64.00000000000001
    by = {float(round(r["s2"])): r for r in s["rows"]}
    assert all(abs(r["s2"] - round(r["s2"])) < 1e-9 for r in s["rows"])
    shown = [float(h) for h in cells(text, "$s^2$")[1:]]
    assert shown == [16.0, 64.0, 256.0, 1024.0, 4096.0] and set(shown) <= set(by)
    for label, key in ((r"Laplace $\log \hat Z$", "laplace"),
                       (r"EP $\log Z_{EP}$", "ep"),
                       (r"oracle $\log Z$", "t_log_Z"),
                       ("oracle's sd", "t_log_Z_sd")):
        printed = cells(text, label)[1:]
        assert len(printed) == len(shown), label
        for s2, cell in zip(shown, printed):
            assert_rounds_to(by[s2][key], cell, f"Sec. 17 separable {label} s2={s2}")
    assert s["n"] == 24 and s["l0"] == 0.8 and "$\\ell = 0.8$" in text
    assert s["rows"][0]["s2"] == 1.0 and round(s["rows"][-1]["s2"], 9) == 4096.0
    assert "from $s^2 = 1$ to $4096$" in text


def test_section_17_ml2_separable_prose():
    s = log("ep")["ml2"]["separable"]
    _, text = _sec17_ml2()
    rows = s["rows"]
    assert int(quoted(text, r"any of the (\d+) amplitudes")) == len(rows)
    lap = [r["laplace"] for r in rows]
    ep = [r["ep"] for r in rows]
    orc = [r["t_log_Z"] for r in rows]
    peak = int(np.argmax(lap))
    # Laplace peaks in the interior, at 256, and falls from there
    assert round(rows[peak]["s2"], 9) == 256.0 and 0 < peak < len(rows) - 1
    assert all(b < a for a, b in zip(lap[peak:], lap[peak + 1:]))
    assert_rounds_to(lap[peak] - lap[-1], quoted(text, r"then falls (0\.\d+) nats"),
                     "Laplace fall after its peak")
    # the oracle and EP never fall
    assert all(b > a for a, b in zip(orc, orc[1:]))
    assert all(b > a for a, b in zip(ep, ep[1:]))
    assert_rounds_to(orc[-1] - orc[peak], quoted(text, r"oracle rises (0\.\d+) nats"),
                     "oracle rise over the same stretch")
    # the limit, counted from prior draws
    lim = s["limit"]
    assert lim["l"] == s["l0"] and len(lim["hits"]) == 3
    assert "three\nseeds of four million draws" in text
    assert_rounds_to(lim["log_p"], "-" + quoted(text, r"gives −(7\.\d+) \(sd"),
                     "sign-pattern limit")
    assert_rounds_to(lim["log_p_sd"], quoted(text, r"gives −7\.\d+ \(sd (0\.\d+)"),
                     "sign-pattern limit sd")
    gap = lim["log_p"] - orc[-1]
    assert_rounds_to(gap, quoted(text, r"last point is (0\.\d+) below"), "oracle to limit")
    assert_rounds_to(rows[-1]["t_log_Z_sd"],
                     quoted(text, r"inside its own sd of (0\.\d+)"), "last oracle sd")
    assert 0 < gap < rows[-1]["t_log_Z_sd"]
    # the profiles over l say the same thing
    assert s["l_grid"][2] == 33 and "33-point grid" in text
    lp = [r["laplace_profile"] for r in rows]
    epp = [r["ep_profile"] for r in rows]
    assert int(np.argmax(lp)) == peak
    lo, hi = quoted(text, r"sits (0\.\d+) to (0\.\d+) nats lower")
    drops = [lp[peak] - v for v in lp[peak + 1:]]
    assert_rounds_to(min(drops), lo, "Laplace profile smallest drop")
    assert_rounds_to(max(drops), hi, "Laplace profile largest drop")
    assert all(b > a for a, b in zip(epp, epp[1:]))
    # EP: right shape, wrong level
    e_gap = [r["t_log_Z"] - r["ep"] for r in rows]
    l_gap = [r["t_log_Z"] - r["laplace"] for r in rows]
    a, b, c = quoted(
        text, r"grows from (0\.\d+) nats at \$s\^2 = 1\$ to (0\.\d+) at 4096, "
              r"where Laplace's is (\d\.\d+)")
    assert_rounds_to(e_gap[0], a, "EP shortfall at s2=1")
    assert_rounds_to(e_gap[-1], b, "EP shortfall at s2=4096")
    assert_rounds_to(l_gap[-1], c, "Laplace shortfall at s2=4096")
    assert all(y > x for x, y in zip(e_gap, e_gap[1:]))
    assert_rounds_to(lim["log_p"] - ep[-1],
                     quoted(text, r"flattens out (0\.\d+) nats under"), "EP under the limit")
    # "What this does not do": every EP fit up to 4096 converged quickly
    tail = _sec17().split("**What this does not do.**", 1)[1]
    worst = max(max(r["ep_sweeps"], r["ep_profile_max_sweeps"]) for r in rows)
    assert int(quoted(tail, r"converges in (\d+) sweeps or fewer")) == worst
    assert max(r["ep_rel_residual"] for r in rows) < 1e-4
    # §16 points here for the claim that the turn is Laplace's
    assert "finds it still rising at $s^2 = 4096$" in section("16.")


# -- Limitations: SVGP's full loop (experiments/svgp.py) ----------------------

def test_limitations_svgp_loop_against_full_batch_sgpr():
    """Every number in the SVGP part of the collapsed-bound bullet."""
    L = log("svgp")
    ref = L["reference"]
    para = quoted(README, r"(`SVGP\.train` uses it:[\s\S]*?)Deep or learned kernels")
    passes = lambda t: int(t) * L["batch"] // L["n"]
    last = str(max(L["read_at"]))
    assert int(quoted(para, r"at\s+\$n = (\d+)\$, \$M")) == L["n"]
    assert int(quoted(para, r"\$M = (\d+)\$")) == L["M"]
    assert int(quoted(para, r"\(batch (\d+),")) == L["batch"]
    assert_rounds_to(L["rho"], quoted(para, r"\\rho = (0\.\d+)\$, Adam"), "rho")
    # the control, printed in scientific notation to two figures
    printed = quoted(para, r"ends (\d\.\de-\d+) from it after")
    assert float(f'{L["control_frozen_Z_max_param_diff"]:.1e}') == float(printed)
    assert int(quoted(para, r"from it after (\d+) steps")) == ref["steps"]
    assert_rounds_to(ref["F_4x_steps"] - ref["F"],
                     quoted(para, r"within ([\d.]+) nats of converged"), "SGPR convergence")
    assert int(quoted(para, r"converged after (\d+) passes")) == ref["steps"]
    assert int(quoted(para, r"after (\d+) passes over three")) == passes(last)
    assert len(L["seeds"]) == 3

    def spread(arm, key, t=last):
        vals = [L["arms"][arm][s][t][key] for s in map(str, L["seeds"])]
        return min(vals), max(vals)

    def short(arm, t=last):
        vals = [ref["F"] - L["arms"][arm][s][t]["F"] for s in map(str, L["seeds"])]
        return min(vals), max(vals)

    lo, hi = quoted(para, r"ends ([\d.]+) to ([\d.]+) nats short")
    assert_rounds_to(short("lr_0.01")[0], lo, "recipe shortfall, best seed")
    assert_rounds_to(short("lr_0.01")[1], hi, "recipe shortfall, worst seed")
    lo, hi, sg = quoted(para, r"\(([\d.]+) to ([\d.]+) against SGPR's ([\d.]+)\)")
    assert_rounds_to(spread("lr_0.01", "s2")[0], lo, "recipe s2 low")
    assert_rounds_to(spread("lr_0.01", "s2")[1], hi, "recipe s2 high")
    assert_rounds_to(ref["s2"], sg, "SGPR s2")
    lo, hi = quoted(para, r"another (\d+) to\s+(\d+) nats below")
    assert_rounds_to(-spread("lr_0.01", "q_gap")[1], lo, "q gap smallest")
    assert_rounds_to(-spread("lr_0.01", "q_gap")[0], hi, "q gap largest")
    lo, hi = quoted(para, r"faster: ([\d.]+) to\s+([\d.]+) nats short")
    assert_rounds_to(short("lr_0.05")[0], lo, "lr 0.05 shortfall, best seed")
    assert_rounds_to(short("lr_0.05")[1], hi, "lr 0.05 shortfall, worst seed")
    worst_any = max(ref["F"] - r["F"] for arm in L["arms"]["lr_0.05"].values()
                    for r in arm.values())
    assert_rounds_to(worst_any, quoted(para, r"passes, (\d+) at one earlier"),
                     "lr 0.05 worst read-out")
    lo, hi, sl = quoted(para, r"wandering to ([\d.]+) to ([\d.]+) against (\d\.\d+)")
    assert_rounds_to(spread("lr_0.05", "l")[0], lo, "lr 0.05 l low")
    assert_rounds_to(spread("lr_0.05", "l")[1], hi, "lr 0.05 l high")
    assert_rounds_to(ref["l"], sl, "SGPR l")
    # "worse rather than faster" and "still climbing" are claims about order
    assert short("lr_0.05")[0] > short("lr_0.01")[1]
    for s in map(str, L["seeds"]):
        s2s = [L["arms"]["lr_0.01"][s][str(t)]["s2"] for t in L["read_at"]]
        assert all(b > a for a, b in zip(s2s, s2s[1:]))


def test_limitations_svgp_at_large_n():
    """Every number in the n = 200,000 part of the same bullet."""
    L = log("svgp_large_n")
    ref = L["reference"]
    final = str(L["reference_steps"])
    F_ref = ref[final]["F"]
    para = quoted(README, r"(\*\*At \$n = 200\{,\}000\$[\s\S]*?)Deep or learned kernels")
    assert int("".join(quoted(para, r"\$n = (\d+)\{,\}(\d+)\$"))) == L["n"]
    assert int(quoted(para, r"batch (\d+),")) == L["batch"]
    assert int(quoted(para, r"so (\d+) minibatch steps")) == L["steps_per_pass"]
    assert int(quoted(para, r"ascent after (\d+)\s+passes")) == L["reference_steps"]
    assert len(L["seeds"]) == 3

    def gap(F):
        return F_ref - F

    def ref_short(passes):
        return gap(ref[str(passes)]["F"])

    def recipe(p, key=None, arm="lr_0.01"):
        rows = [L["arms"][arm][s][p] for s in map(str, L["seeds"])]
        vals = [gap(r["F"]) if key is None else r[key] for r in rows]
        return min(vals), max(vals)

    def commas(s):
        return float(s.replace(",", ""))

    lo, hi, sg = quoted(para, r"one pass the recipe is (\d+) to (\d+) nats short where "
                              r"SGPR is\s+([\d,]+) short")
    assert_rounds_to(recipe("1")[0], lo, "1 pass best seed")
    assert_rounds_to(recipe("1")[1], hi, "1 pass worst seed")
    assert round(ref_short(1)) == commas(sg)
    lo, hi, sg = quoted(para, r"after 10 passes (\d+) to (\d+) short where SGPR is ([\d,]+)")
    assert_rounds_to(recipe("10")[0], lo, "10 passes best seed")
    assert_rounds_to(recipe("10")[1], hi, "10 passes worst seed")
    assert round(ref_short(10)) == commas(sg)
    s50, s100 = quoted(para, r"SGPR is ([\d,]+) short at 50 passes and ([\d.]+) at 100")
    assert round(ref_short(50)) == commas(s50)
    assert_rounds_to(ref_short(100), s100, "SGPR at 100 passes")
    # "already closer than any read-out of the recipe"
    best_recipe = min(gap(r["F"]) for arm in L["arms"].values()
                      for runs in arm.values() for r in runs.values())
    assert ref_short(100) < best_recipe
    assert_rounds_to(ref_short(600), quoted(para, r"within ([\d.]+) nats at 600"),
                     "SGPR at 600 passes")
    # "closest read-out is at 10 passes", for every seed
    closest = quoted(para, r"closest read-out is at (\d+) passes")
    for s in map(str, L["seeds"]):
        runs = L["arms"]["lr_0.01"][s]
        assert min(runs, key=lambda p: gap(runs[p]["F"])) == closest
    lo, hi = quoted(para, r"at 20 it is (\d+) to (\d+) nats short again")
    assert_rounds_to(recipe("20")[0], lo, "20 passes best seed")
    assert_rounds_to(recipe("20")[1], hi, "20 passes worst seed")
    sl, lo, hi = quoted(para, r"past SGPR's ([\d.]+) at ([\d.]+) to ([\d.]+)")
    assert_rounds_to(ref[final]["l"], sl, "SGPR l")
    assert_rounds_to(recipe("20", "l")[0], lo, "recipe l low at 20")
    assert_rounds_to(recipe("20", "l")[1], hi, "recipe l high at 20")
    assert recipe("20", "l")[1] < ref[final]["l"]
    lo, hi, sg = quoted(para, r"variance at ([\d.]+) to ([\d.]+) against (\d\.\d+)")
    assert_rounds_to(recipe("20", "s2")[0], lo, "recipe s2 low at 20")
    assert_rounds_to(recipe("20", "s2")[1], hi, "recipe s2 high at 20")
    assert_rounds_to(ref[final]["s2"], sg, "SGPR s2")
    fast = "lr_" + quoted(para, r"Adam at (0\.\d+) is never")
    best_fast = min(gap(r["F"]) for runs in L["arms"][fast].values()
                    for r in runs.values())
    assert_rounds_to(best_fast, quoted(para, r"never closer than\s+(\d+) nats"),
                     "lr 0.05 closest read-out")


def test_limitations_what_stops_the_svgp_drift():
    """Every number in the paragraph on the decaying schedules."""
    L, big = log("svgp_drift"), log("svgp_large_n")
    F_ref = big["reference"][str(big["reference_steps"])]["F"]
    para = quoted(README, r"(\*\*What stops the drift is[\s\S]*?)Deep or learned kernels")
    seeds = [str(s) for s in L["seeds"]]
    reads = sorted(map(int, L["arms"]["constant"]["0"]))
    last = reads[-1]

    # The constant arm is svgp_large_n.py's recipe continued: same numbers.
    for s in seeds:
        old = big["arms"]["lr_0.01"][s]
        for p in set(old) & set(L["arms"]["constant"][s]):
            for key, value in old[p].items():
                assert L["arms"]["constant"][s][p][key] == pytest.approx(value, rel=1e-6)

    def short(arm, p=last):
        vals = [F_ref - L["arms"][arm][s][str(p)]["F"] for s in seeds]
        return min(vals), max(vals)

    def check(pattern, measured, what):
        for value, printed in zip(measured, quoted(para, pattern)):
            assert_rounds_to(value, printed, what)

    assert int(quoted(para, r"continues the recipe to (\d+) passes")) == last
    check(r"Left constant, it is (\d+) to (\d+) nats short at 50", short("constant"), "constant")
    check(r"and (\d+) to (\d+)\s+short at 50; it pays", short("lr_decay"), "lr decay")
    check(r"at (\d+) to (\d+) short after 10 passes", short("lr_decay", 10), "lr decay at 10")
    check(r"decayed instead it is (\d+) to (\d+) short at 50", short("rho_decay"), "rho decay")
    s2 = [L["arms"]["rho_decay"][s][str(last)]["s2"] for s in seeds]
    check(r"wrong way, to ([\d.]+) to ([\d.]+)\.", (min(s2), max(s2)), "rho decay s2")
    check(r"rate alone \((\d+) to (\d+)\)", short("both_decay"), "both")
    check(r"batch of 1000 is (\d+) to\s+(\d+) short", short("batch_1000"), "batch 1000")
    check(r"constant run is at 5 passes \((\d+) to (\d+)\)", short("constant", 5), "constant at 5")

    # The claims in words.
    def path(arm, s, key="F"):
        return [L["arms"][arm][s][str(p)][key] for p in reads]

    for s in seeds:
        assert path("lr_decay", s) == sorted(path("lr_decay", s))       # closer every time
        assert path("batch_1000", s) == sorted(path("batch_1000", s))   # still improving
        down = path("rho_decay", s, "s2")                # away from SGPR's, every time
        assert down == sorted(down, reverse=True)
        assert down[0] < big["reference"][str(big["reference_steps"])]["s2"]
    assert short("lr_decay", 10)[0] > short("constant", 10)[1]          # pays for it early
    assert short("both_decay")[0] > short("lr_decay")[1]
    assert short("lr_decay")[1] < short("constant", 5)[0]
    closest = min(F_ref - r["F"] for arm in L["arms"].values()
                  for runs in arm.values() for r in runs.values())
    at = quoted(para, r"SGPR after (\d+) passes is still closer")
    assert F_ref - big["reference"][at]["F"] < closest
    assert min(int(p) for p, r in big["reference"].items()
               if F_ref - r["F"] < closest) == int(at)
    assert int(quoted(para, r"improving, but (\d+) of its passes")) == last
    assert int(quoted(para, r"turn later than (\d+) passes")) == last

    n, b = big["n"], L["batch"]
    steps = last * n // b["batch_1000"]
    assert int(quoted(para, r"only ([\d,]+) steps").replace(",", "")) == steps
    assert int(quoted(para, r"recipe takes in (\d+),")) == steps * b["constant"] // n
    spp = n // b["lr_decay"]
    summed = sum(min(1.0, spp / t) for t in range(1, last * spp + 1)) / spp
    assert_rounds_to(summed, quoted(para, r"add up to about ([\d.]+) passes"), "summed rate")


# -- the instrument's own coverage -------------------------------------------

def test_every_committed_log_is_checked_by_this_file():
    on_disk = {p.stem for p in LOGS.glob("*.json")} if LOGS.exists() else set()
    unchecked = on_disk - set(INSTRUMENTED) - LIMITATIONS_ONLY - set(SECOND_LOGS)
    assert not unchecked, (
        f"logs/{sorted(unchecked)} are committed but no test here reads them, "
        "so writing them bought nothing"
    )


def test_every_result_section_is_either_instrumented_or_listed():
    headings = re.findall(r"^### (\d+)\. ", README, flags=re.M)
    numbered = [n + "." for n in headings]
    accounted = set(INSTRUMENTED.values()) | set(NOT_YET)
    assert set(numbered) == accounted, (
        "the README's result sections and this file's own bookkeeping "
        f"disagree: {sorted(set(numbered) ^ accounted)}. A new section needs "
        "either a log and a check above, or a line in NOT_YET."
    )
    assert not set(INSTRUMENTED.values()) & set(NOT_YET)
    assert len(numbered) == len(set(numbered)), "a section number is repeated"


def test_the_coverage_this_file_claims_is_the_coverage_it_has():
    """"Fifteen of the sixteen sections are covered so far", in two places.

    The README's copy of that sentence read "Six" while this file covered
    fourteen. It is a count about the instrument, typed by hand into the
    document the instrument checks, so it is held to the two lists above like
    any other number, and so is the copy in this file's own docstring.
    """
    headings = re.findall(r"^### (\d+)\. ", README, flags=re.M)
    for text, pattern in (
        (README, r"(\w+) of the (\w+) sections are covered so far"),
        (__doc__, r"It covers (\w+) of the (\w+) sections so far"),
    ):
        covered, total = quoted(text, pattern)
        assert SPELLED[total.lower()] == len(headings), (
            f"'{covered} of the {total} sections': the README has {len(headings)}"
        )
        assert SPELLED[covered.lower()] == len(INSTRUMENTED), (
            f"'{covered} of the {total} sections': INSTRUMENTED lists "
            f"{len(INSTRUMENTED)}"
        )
    named = quoted(README, r"the test names the\s+other one \(§(\d+)\)")
    assert NOT_YET == [named + "."], (
        f"the README says §{named} is the one section left; NOT_YET says {NOT_YET}"
    )


def test_the_instrumented_sections_name_the_scripts_that_write_their_logs():
    for stem, number in {**INSTRUMENTED, **SECOND_LOGS}.items():
        assert f"experiments/{stem}.py" in section(number), (
            f"§{number} no longer names experiments/{stem}.py, but "
            f"logs/{stem}.json is checked against it"
        )


# -- Sec. 2, averaging the kernels' forecasts (experiments/co2_average.py) -----

def test_averaged_forecast_summary_is_the_one_the_readme_quotes():
    summary = log("co2_average")["summary"]
    for rule in ("equal", "evidence"):
        for key in ("all", "disjoint"):
            r = summary[rule][key]
            for value in (r["mean_rmse"], r["mean_lpd"]):
                cell = f"{value:.2f}".replace("-", "\u2212")
                assert cell in README, f"{rule}/{key}: {cell} is not in the README"
