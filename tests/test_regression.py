"""Regression, boundary, validation, reproducibility, and identifiability tests."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from revlearn import MODELS, TaskConfig, make_schedule, schedule_from_best  # noqa: E402
from revlearn.analysis import behavior_stats, mid_p  # noqa: E402
from revlearn.fitting import (  # noqa: E402
    cross_validate,
    fit,
    mcmc_diagnostics,
    sample_posterior,
    sample_posterior_chains,
)
from revlearn.io import SubjectData, load_csv  # noqa: E402
from revlearn.models import BayesianObserver, BayesianObserverFixedP, _log_sigmoid, _sigmoid  # noqa: E402
from revlearn.workers import parameter_recovery_task, subject_task  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Boundary log_prior
# ---------------------------------------------------------------------------
def test_log_prior_at_boundaries_is_finite():
    """h=0.4 and other bound endpoints must not raise ValueError."""
    for theta in [(0.4, 0.8, 5.0), (0.001, 0.55, 0.01), (0.4, 0.99, 20.0)]:
        val = MODELS["Bayes"].log_prior(theta)
        assert isinstance(val, float)
        assert np.isfinite(val)

    for theta in [(0.4, 5.0), (0.001, 0.01), (0.4, 40.0)]:
        val = MODELS["Bayes-fixedP"].log_prior(theta)
        assert isinstance(val, float)
        assert np.isfinite(val)

    for theta in [(0.001, 0.01), (0.999, 20.0)]:
        val = MODELS["RW"].log_prior(theta)
        assert isinstance(val, float)
        assert np.isfinite(val)


# ---------------------------------------------------------------------------
# 2. Large-negative z numerical stability in simulate
# ---------------------------------------------------------------------------
def test_simulate_extreme_beta_no_overflow():
    """Large beta (producing z << -709) must not raise OverflowError."""
    sched = make_schedule(TaskConfig(n_trials=80, block_min=10, block_max=15), np.random.default_rng(11))
    rng = np.random.default_rng(12)

    configs = [
        ("RW", np.array([0.9, 1000.0])),
        ("Bayes", np.array([0.05, 0.95, 1000.0])),
        ("Bayes-fixedP", np.array([0.05, 1000.0])),
    ]
    for name, theta in configs:
        c, r, p_chosen = MODELS[name].simulate(theta, sched, rng)
        assert c.shape == (80,) and r.shape == (80,)
        assert set(np.unique(c)) <= {0, 1}
        assert set(np.unique(r)) <= {0, 1}
        assert np.all(np.isfinite(p_chosen))
        assert np.all((p_chosen >= 0.0) & (p_chosen <= 1.0))

    assert _sigmoid(-1000.0) == 0.0
    assert _sigmoid(1000.0) == 1.0


# ---------------------------------------------------------------------------
# 3. sample_posterior stability near bounds + multi-chain diagnostics
# ---------------------------------------------------------------------------
def test_sample_posterior_near_bounds_and_multichain_diagnostics():
    rng = np.random.default_rng(21)
    sched = make_schedule(TaskConfig(n_trials=120, block_min=20, block_max=30), rng)

    for name, theta_true, theta_edge in [
        ("Bayes", np.array([0.05, 0.8, 6.0]), np.array([0.3999, 0.9899, 19.99])),
        ("Bayes-fixedP", np.array([0.05, 6.0]), np.array([0.3999, 39.99])),
    ]:
        m = MODELS[name]
        c, r, _ = m.simulate(theta_true, sched, rng)
        samples, acc = sample_posterior(m, c, r, theta_edge, n_warmup=120, n_samples=150, rng=rng)
        lo = np.array([b[0] for b in m.bounds])
        hi = np.array([b[1] for b in m.bounds])
        assert samples.shape == (150, m.n_params)
        assert np.all(np.isfinite(samples))
        assert np.all(samples >= lo) and np.all(samples <= hi)
        assert 0.0 <= acc <= 1.0

    # Multi-chain diagnostics
    m_fix = MODELS["Bayes-fixedP"]
    c, r, _ = m_fix.simulate(np.array([0.05, 6.0]), sched, rng)
    res = fit(m_fix, c, r, n_starts=4, rng=rng)
    out = sample_posterior_chains(m_fix, c, r, res.params, n_chains=3, n_warmup=150, n_samples=200, rng=rng)
    diag = out["diagnostics"]
    assert out["chains"].shape == (3, 200, 2)
    assert len(out["accept_rates"]) == 3
    assert np.isfinite(diag["max_split_rhat"]) and diag["max_split_rhat"] > 0.0
    assert np.isfinite(diag["max_bulk_split_rhat"]) and diag["max_bulk_split_rhat"] > 0.0
    assert np.isfinite(diag["min_ess"]) and diag["min_ess"] > 0.0
    assert np.isfinite(diag["min_bulk_ess"]) and diag["min_bulk_ess"] > 0.0

    # Direct mcmc_diagnostics validation on bad shapes
    with pytest.raises(ValueError):
        mcmc_diagnostics(np.zeros((1, 10, 2)))
    with pytest.raises(ValueError):
        mcmc_diagnostics(np.zeros((2, 3, 2)))


# ---------------------------------------------------------------------------
# 4. Short-sequence behavior_stats and mid_p NaN / empty guards
# ---------------------------------------------------------------------------
def test_behavior_stats_short_blocks_and_mid_p_edge_cases():
    best = np.array([0] * 8 + [1] * 8, dtype=int)  # every block has length 8 (< 15)
    sched = schedule_from_best(best, 0.8)
    choices = best.copy()
    rewards = np.array([1, 0] * 8, dtype=int)

    st = behavior_stats(choices, rewards, sched)
    assert st["acc"] == pytest.approx(1.0)
    assert np.isnan(st["late_acc"])
    assert np.isfinite(st["early_acc"])
    assert np.isfinite(st["win_stay"])
    assert np.isfinite(st["lose_shift"])
    assert np.isfinite(st["switch_rate"])

    assert np.isnan(mid_p(np.array([]), 0.5))
    assert np.isnan(mid_p(np.array([np.nan, np.nan]), 0.5))
    assert np.isnan(mid_p(np.array([0.2, 0.5, 0.8]), np.nan))
    assert mid_p(np.array([0.2, 0.5, 0.8, np.nan]), 0.5) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 5. Input validation & --p-high propagation
# ---------------------------------------------------------------------------
def test_load_csv_and_fitting_validation(tmp_path):
    base = pd.DataFrame(
        {
            "subject": ["s1"] * 10,
            "trial": np.arange(10),
            "choice": [0, 1] * 5,
            "reward": [1, 0] * 5,
            "best_option": [0] * 5 + [1] * 5,
        }
    )

    for col, bad_val in [("choice", 2), ("reward", np.nan), ("best_option", -1)]:
        df_bad = base.copy()
        df_bad.loc[3, col] = bad_val
        p = tmp_path / f"bad_{col}.csv"
        df_bad.to_csv(p, index=False)
        with pytest.raises(ValueError):
            load_csv(str(p))

    p_missing = tmp_path / "missing_col.csv"
    base.drop(columns=["reward"]).to_csv(p_missing, index=False)
    with pytest.raises(ValueError):
        load_csv(str(p_missing))

    c = np.array([0, 1] * 10, dtype=int)
    r = np.array([1, 0] * 10, dtype=int)
    with pytest.raises(ValueError):
        fit(MODELS["RW"], c, r, n_starts=0)
    with pytest.raises(ValueError):
        cross_validate(MODELS["RW"], c, r, k_folds=1)
    with pytest.raises(ValueError):
        cross_validate(MODELS["RW"], c, r, k_folds=len(c) + 1)


def test_p_high_affects_bayes_fixed_p_in_subject_task():
    rng = np.random.default_rng(31)
    sched = make_schedule(TaskConfig(n_trials=120, p_high=0.65), rng)
    c, r, _ = BayesianObserverFixedP(0.65).simulate(np.array([0.06, 8.0]), sched, rng)
    subj = SubjectData("s_phigh", c, r, sched, "Bayes")

    out_65 = subject_task((subj, ["Bayes-fixedP"], 123, 4, 3, 20, 30, 0, 0.65))
    out_95 = subject_task((subj, ["Bayes-fixedP"], 123, 4, 3, 20, 30, 0, 0.95))
    assert not np.allclose(out_65["models"]["Bayes-fixedP"]["params"],
                           out_95["models"]["Bayes-fixedP"]["params"])
    assert out_65["models"]["Bayes-fixedP"]["ll"] != pytest.approx(out_95["models"]["Bayes-fixedP"]["ll"])


# ---------------------------------------------------------------------------
# 6. Script 03 --quick --out isolation
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stage3_quick_custom_out_does_not_modify_repo_data(tmp_path):
    cohort_csv = ROOT / "data" / "simulated_cohort.csv"
    truth_csv = ROOT / "data" / "simulated_cohort_true_params.csv"
    had_cohort = cohort_csv.exists()
    had_truth = truth_csv.exists()
    pre_cohort = (_sha256(cohort_csv), cohort_csv.stat().st_mtime_ns) if had_cohort else None
    pre_truth = (_sha256(truth_csv), truth_csv.stat().st_mtime_ns) if had_truth else None

    out_dir = tmp_path / "stage3_quick"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "03_fit_compare_ppc.py"),
            "--quick",
            "--seed",
            "999",
            "--p-high",
            "0.75",
            "--out",
            str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    if had_cohort:
        assert (_sha256(cohort_csv), cohort_csv.stat().st_mtime_ns) == pre_cohort
    else:
        assert not cohort_csv.exists()
    if had_truth:
        assert (_sha256(truth_csv), truth_csv.stat().st_mtime_ns) == pre_truth
    else:
        assert not truth_csv.exists()

    tab_dir = out_dir / "tables"
    gen_cohort = tab_dir / "simulated_cohort.csv"
    gen_truth = tab_dir / "simulated_cohort_true_params.csv"
    out_truth = tab_dir / "cohort_true_params.csv"
    assert gen_cohort.exists() and gen_truth.exists() and out_truth.exists()

    df_gen_truth = pd.read_csv(gen_truth)
    df_out_truth = pd.read_csv(out_truth)
    pd.testing.assert_frame_equal(df_gen_truth, df_out_truth)
    assert len(df_out_truth) == 8  # 4 RW + 4 Bayes in --quick mode


# ---------------------------------------------------------------------------
# 7. Seed reproducibility
# ---------------------------------------------------------------------------
def test_seed_reproducibility_fit_and_recovery():
    cfg = TaskConfig(n_trials=200)
    r1 = parameter_recovery_task(("Bayes", 42, cfg, 5))
    r2 = parameter_recovery_task(("Bayes", 42, cfg, 5))
    np.testing.assert_array_equal(r1["true"], r2["true"])
    np.testing.assert_array_equal(r1["est"], r2["est"])
    assert r1["ll_fit"] == r2["ll_fit"]
    assert r1["ll_true"] == r2["ll_true"]

    sched = make_schedule(cfg, np.random.default_rng(7))
    c, r, _ = MODELS["RW"].simulate(np.array([0.35, 5.0]), sched, np.random.default_rng(8))
    f1 = fit(MODELS["RW"], c, r, n_starts=5, rng=np.random.default_rng(77))
    f2 = fit(MODELS["RW"], c, r, n_starts=5, rng=np.random.default_rng(77))
    np.testing.assert_array_equal(f1.params, f2.params)
    assert f1.loglik == f2.loglik
    assert f1.log_post == f2.log_post


# ---------------------------------------------------------------------------
# 8. Identifiability diagnostics & k = beta*(2p-1) invariance
# ---------------------------------------------------------------------------
def test_bayes_choice_rule_k_invariance_and_tradeoff_diagnostics():
    # Exact multiplicative invariance of the choice mapping z = beta*(2p-1)*(2b-1)
    k_target = 3.0
    pairs = [(0.65, k_target / (2 * 0.65 - 1)), (0.75, k_target / (2 * 0.75 - 1)), (0.90, k_target / (2 * 0.90 - 1))]
    beliefs = np.linspace(0.05, 0.95, 19)
    probs = [np.array([_sigmoid(b_val * (2 * p_val - 1) * (2 * b - 1)) for b in beliefs]) for p_val, b_val in pairs]
    for arr in probs[1:]:
        np.testing.assert_allclose(arr, probs[0], atol=1e-12)

    # In trial_loglik, after trial 0 (b0=0.5 -> b1 = p*(1-h) + (1-p)*h after c0=1, r0=1),
    # trial 1's log-likelihood is strictly _log_sigmoid(k * (2*b1 - 1)) with k = beta*(2p-1).
    m_b = BayesianObserver()
    h_val, p_val, b_val = 0.05, 0.75, 6.0
    k_val = b_val * (2 * p_val - 1)
    ll = m_b.trial_loglik([h_val, p_val, b_val], np.array([1, 1]), np.array([1, 1]))
    b1 = p_val * (1.0 - h_val) + (1.0 - p_val) * h_val
    assert ll[0] == pytest.approx(np.log(0.5))
    assert ll[1] == pytest.approx(_log_sigmoid(k_val * (2.0 * b1 - 1.0)))

    # Confirm the posterior/profile trade-off on a simulated Bayes agent:
    # 4-chain MCMC posterior correlation corr(p, beta) < 0 and finite diagnostics
    rng = np.random.default_rng(101)
    sched = make_schedule(TaskConfig(n_trials=400), rng)
    c, r, _ = MODELS["Bayes"].simulate(np.array([0.04, 0.80, 8.0]), sched, rng)
    res_b = fit(MODELS["Bayes"], c, r, n_starts=6, rng=rng)
    mc = sample_posterior_chains(MODELS["Bayes"], c, r, res_b.params, n_chains=2, n_warmup=200, n_samples=300, rng=rng)
    pts = mc["chains"].reshape(-1, 3)
    post_corr = float(np.corrcoef(pts[:, 1], pts[:, 2])[0, 1])
    assert post_corr < -0.3

    # Verify Stage 1 summary table (when present) reflects negative (err_p, err_beta) trade-off
    summary_path = ROOT / "results" / "tables" / "stage1_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        ec = summary["Bayes"]["error_correlations"]
        assert ec["corr_err_p_err_beta"] < -0.5
        assert ec["corr_err_h_err_p"] < -0.5
        assert summary["Bayes"]["params"]["k=beta*(2p-1)"]["pearson_r"] > summary["Bayes"]["params"]["beta"]["pearson_r"]


# ---------------------------------------------------------------------------
# 9. Audit regression tests: late_acc block-0 exclusion, adaptation p_high,
#    MAP fit, CSV roundtrip & validation
# ---------------------------------------------------------------------------
def test_late_acc_excludes_initial_block_zero():
    from revlearn.analysis import is_extreme

    # Single reversal-free block of 30 trials: both early_acc and late_acc are post-reversal metrics -> NaN
    sched = schedule_from_best(np.zeros(30, dtype=int), p_high=0.8)
    st = behavior_stats(np.zeros(30, dtype=int), np.ones(30, dtype=int), sched)
    assert np.isnan(st["early_acc"])
    assert np.isnan(st["late_acc"])

    # Two blocks of 30 trials: wrong throughout block 0, right throughout block 1 -> late_acc == 1.0
    best = np.concatenate([np.zeros(30, dtype=int), np.ones(30, dtype=int)])
    choices = np.ones(60, dtype=int)
    sched2 = schedule_from_best(best, p_high=0.8)
    st2 = behavior_stats(choices, np.ones(60, dtype=int), sched2)
    assert st2["late_acc"] == pytest.approx(1.0)
    assert not is_extreme(float("nan"))


def test_adaptation_uses_cfg_p_high_and_map_fit_works(tmp_path):
    from revlearn.adaptation import best_beta_frontier, evaluate, sweep
    from revlearn.io import SubjectData, to_dataframe

    cfg_75 = TaskConfig(n_trials=120, p_high=0.75, block_min=20, block_max=30)
    out = evaluate("Bayes-fixedP", 0.04, 10.0, cfg_75, n_sessions=3, seed=5)
    assert 0.0 <= out["acc"] <= 1.0

    df = sweep(cfg_75, n_sessions=2, seed=5, alphas=(0.3,), hazards=(0.04,), betas=(4, 10))
    front = best_beta_frontier(df)
    assert set(front["model"]) == {"RW", "Bayes-fixedP"}

    # MAP fitting returns valid parameters inside bounds
    rng = np.random.default_rng(12)
    sched = make_schedule(TaskConfig(n_trials=150), rng)
    c, r, _ = MODELS["RW"].simulate([0.4, 6.0], sched, rng)
    res_map = fit(MODELS["RW"], c, r, method="map", n_starts=4, rng=rng)
    assert np.isfinite(res_map.log_post) and np.isfinite(res_map.loglik)
    assert 0.001 <= res_map.params[0] <= 0.999

    # Config / model / CSV validation
    with pytest.raises(ValueError):
        TaskConfig(p_high=0.5)
    with pytest.raises(ValueError):
        BayesianObserverFixedP(p_fixed=1.0)

    # Roundtrip to_dataframe -> load_csv + duplicate trial rejection
    sub = [SubjectData("S0", c, r, sched, "RW")]
    csv_path = tmp_path / "cohort.csv"
    df_out = to_dataframe(sub)
    df_out.to_csv(csv_path, index=False)
    loaded = load_csv(str(csv_path), p_high=0.8)
    assert len(loaded) == 1 and np.array_equal(loaded[0].choices, c)

    pd.concat([df_out, df_out.iloc[:1]], ignore_index=True).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_csv(str(csv_path), p_high=0.8)
