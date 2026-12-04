"""Stage 1 -- parameter recovery, identifiability diagnostics, and MCMC convergence.

Simulate agents with known parameters, fit them with MLE, and ask: do the recovered
parameters match the generating ones?  A model whose parameters cannot be recovered
cannot be interpreted, however well it fits.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

from _common import base_parser, out_dirs, save_json
from revlearn import MODELS, TaskConfig, make_schedule
from revlearn import plotting
from revlearn.fitting import fit, sample_posterior_chains
from revlearn.workers import parameter_recovery_task, pmap, spawn_seeds

def main():
    ap = base_parser(__doc__)
    ap.add_argument("--n-agents", type=int, default=100, help="simulated agents per model")
    ap.add_argument("--n-starts", type=int, default=8, help="optimiser restarts per fit")
    args = ap.parse_args()
    n = 12 if args.quick else args.n_agents
    fig_dir, tab_dir = out_dirs(args.out)
    cfg = TaskConfig()
    names = list(MODELS)

    seeds = spawn_seeds(args.seed, len(names) * n)
    tasks = [(m, seeds[i * n + j], cfg, args.n_starts) for i, m in enumerate(names) for j in range(n)]
    res = pmap(parameter_recovery_task, tasks, args.n_jobs)

    rows, summary = [], {}
    for m in names:
        model = MODELS[m]
        R = [r for r in res if r["model"] == m]
        true, est = np.array([r["true"] for r in R]), np.array([r["est"] for r in R])
        plotting.parameter_recovery(model, true, est, fig_dir / f"parameter_recovery_{m}.png")
        summary[m] = {"n_agents": len(R), "params": {},
                      "optimiser_ok_frac": float(np.mean([r["ll_fit"] >= r["ll_true"] - 1e-6 for r in R]))}
        for j, pn in enumerate(model.param_names):
            lo, hi = model.bounds[j]
            at_bound = np.mean((est[:, j] <= lo * 1.02 + 1e-9) | (est[:, j] >= hi * 0.99))
            summary[m]["params"][pn] = {
                "pearson_r": float(np.corrcoef(true[:, j], est[:, j])[0, 1]),
                "spearman_rho": float(spearmanr(true[:, j], est[:, j])[0]),
                "bias": float(np.mean(est[:, j] - true[:, j])),
                "rmse": float(np.sqrt(np.mean((est[:, j] - true[:, j]) ** 2))),
                "frac_at_bound": float(at_bound),
            }
            for t, e in zip(true[:, j], est[:, j]):
                rows.append({"model": m, "param": pn, "true": t, "recovered": e})
        if m == "Bayes":      # identifiable composite: effective inverse temperature k = beta * (2p - 1)
            kt, ke = true[:, 2] * (2 * true[:, 1] - 1), est[:, 2] * (2 * est[:, 1] - 1)
            summary[m]["params"]["k=beta*(2p-1)"] = {"pearson_r": float(np.corrcoef(kt, ke)[0, 1]),
                                                     "spearman_rho": float(spearmanr(kt, ke)[0])}
            err = est - true
            summary[m]["error_correlations"] = {
                "corr_err_p_err_beta": float(np.corrcoef(err[:, 1], err[:, 2])[0, 1]),
                "corr_err_h_err_p": float(np.corrcoef(err[:, 0], err[:, 1])[0, 1]),
                "corr_err_h_err_beta": float(np.corrcoef(err[:, 0], err[:, 2])[0, 1]),
                "corr_est_p_est_beta": float(np.corrcoef(est[:, 1], est[:, 2])[0, 1]),
            }

    # ------------------------------------------------------------------ Identifiability ridge & multi-chain MCMC
    rng_rep = np.random.default_rng(args.seed + 101)
    sched_rep = make_schedule(cfg, rng_rep)
    theta_rep = np.array([0.04, 0.80, 8.0])
    c_rep, r_rep, _ = MODELS["Bayes"].simulate(theta_rep, sched_rep, rng_rep)

    res_bayes_rep = fit(MODELS["Bayes"], c_rep, r_rep, method="mle", n_starts=args.n_starts, rng=rng_rep)
    res_fix_rep = fit(MODELS["Bayes-fixedP"], c_rep, r_rep, method="mle", n_starts=args.n_starts, rng=rng_rep)

    n_mc_warmup = 200 if args.quick else 600
    n_mc_samples = 300 if args.quick else 1000
    mc_bayes = sample_posterior_chains(MODELS["Bayes"], c_rep, r_rep, res_bayes_rep.params,
                                       n_chains=4, n_warmup=n_mc_warmup, n_samples=n_mc_samples, rng=rng_rep)
    mc_fix = sample_posterior_chains(MODELS["Bayes-fixedP"], c_rep, r_rep, res_fix_rep.params,
                                     n_chains=4, n_warmup=n_mc_warmup, n_samples=n_mc_samples, rng=rng_rep)

    bayes_pts = mc_bayes["chains"].reshape(-1, 3)
    post_corr_pb = float(np.corrcoef(bayes_pts[:, 1], bayes_pts[:, 2])[0, 1])

    n_grid = 25 if args.quick else 45
    p_grid = np.linspace(0.55, 0.99, n_grid)
    beta_grid = np.linspace(0.5, 20.0, n_grid)
    ll_grid = np.empty((n_grid, n_grid))
    bayes_model = MODELS["Bayes"]
    for ip, pv in enumerate(p_grid):
        for ib, bv in enumerate(beta_grid):
            opt = minimize_scalar(
                lambda hv: -float(bayes_model.trial_loglik((hv, pv, bv), c_rep, r_rep).sum()),
                bounds=(0.001, 0.4),
                method="bounded",
            )
            ll_grid[ip, ib] = -float(opt.fun)

    plotting.identifiability_tradeoff(
        p_grid, beta_grid, ll_grid, theta_rep, res_bayes_rep.params,
        mc_bayes["chains"], mc_bayes["diagnostics"],
        fig_dir / "identifiability_tradeoff_Bayes.png",
    )

    summary["mcmc_diagnostics"] = {
        "representative_true_theta": theta_rep.tolist(),
        "Bayes": {
            "mle_params": res_bayes_rep.params.tolist(),
            "accept_rates": mc_bayes["accept_rates"],
            "posterior_corr_p_beta": post_corr_pb,
            **mc_bayes["diagnostics"],
        },
        "Bayes-fixedP": {
            "mle_params": res_fix_rep.params.tolist(),
            "accept_rates": mc_fix["accept_rates"],
            **mc_fix["diagnostics"],
        },
    }

    # ------------------------------------------------------------------ Configuration sensitivity check (Bayes)
    n_sens = 6 if args.quick else 30
    sens_seeds = spawn_seeds(args.seed + 500, n_sens)
    sens_configs = {
        "beta20_T400": (TaskConfig(n_trials=400), MODELS["Bayes"].bounds),
        "beta40_T400": (TaskConfig(n_trials=400), ((0.001, 0.4), (0.55, 0.99), (0.01, 40.0))),
        "beta20_T1600": (TaskConfig(n_trials=1600), MODELS["Bayes"].bounds),
    }
    sens_summary = {}
    for label, (scfg, sbounds) in sens_configs.items():
        stasks = [("Bayes", s, scfg, args.n_starts, sbounds) for s in sens_seeds]
        sres = pmap(parameter_recovery_task, stasks, args.n_jobs)
        strue = np.array([r["true"] for r in sres])
        sest = np.array([r["est"] for r in sres])
        serr = sest - strue
        kt = strue[:, 2] * (2.0 * strue[:, 1] - 1.0)
        ke = sest[:, 2] * (2.0 * sest[:, 1] - 1.0)
        p_lo, p_hi = sbounds[1]
        b_lo, b_hi = sbounds[2]
        sens_summary[label] = {
            "n_agents": n_sens,
            "T": scfg.n_trials,
            "beta_upper": b_hi,
            "r_h": float(np.corrcoef(strue[:, 0], sest[:, 0])[0, 1]),
            "r_p": float(np.corrcoef(strue[:, 1], sest[:, 1])[0, 1]),
            "r_beta": float(np.corrcoef(strue[:, 2], sest[:, 2])[0, 1]),
            "r_k": float(np.corrcoef(kt, ke)[0, 1]),
            "frac_p_at_bound": float(np.mean((sest[:, 1] <= p_lo * 1.02 + 1e-9) | (sest[:, 1] >= p_hi * 0.99))),
            "frac_beta_at_bound": float(np.mean((sest[:, 2] <= b_lo * 1.02 + 1e-9) | (sest[:, 2] >= b_hi * 0.99))),
            "corr_err_p_err_beta": float(np.corrcoef(serr[:, 1], serr[:, 2])[0, 1]),
            "corr_err_h_err_p": float(np.corrcoef(serr[:, 0], serr[:, 1])[0, 1]),
            "optimiser_ok_frac": float(np.mean([r["ll_fit"] >= r["ll_true"] - 1e-6 for r in sres])),
        }
    summary["sensitivity_check"] = sens_summary

    pd.DataFrame(rows).to_csv(tab_dir / "parameter_recovery.csv", index=False)
    save_json(summary, tab_dir / "stage1_summary.json")

    # example agents (schematic)
    rng = np.random.default_rng(args.seed)
    sched = make_schedule(cfg, rng)
    ex = {"RW": [0.35, 6.0], "Bayes": [0.04, 0.8, 8.0], "Bayes-fixedP": [0.04, 8.0]}
    plotting.task_schematic(sched, {m: MODELS[m].simulate(np.array(th), sched, rng)[0][:] for m, th in ex.items()},
                            fig_dir / "task_schematic.png")

    print(f"{'model':14s}{'param':16s}{'r':>7s}{'rho':>7s}{'bias':>8s}{'rmse':>8s}{'@bound':>8s}")
    for m in names:
        s = summary[m]
        for pn, d in s["params"].items():
            print(f"{m:14s}{pn:16s}{d['pearson_r']:7.2f}{d['spearman_rho']:7.2f}{d.get('bias', float('nan')):8.2f}"
                  f"{d.get('rmse', float('nan')):8.2f}{d.get('frac_at_bound', float('nan')):8.2f}")
        print(f"   optimiser reached >= true-parameter likelihood in {s['optimiser_ok_frac']:.0%} of fits")

    ec = summary["Bayes"]["error_correlations"]
    print(f"\nBayes error correlations: corr(err_p, err_beta)={ec['corr_err_p_err_beta']:.3f}, "
          f"corr(err_h, err_p)={ec['corr_err_h_err_p']:.3f}, corr(err_h, err_beta)={ec['corr_err_h_err_beta']:.3f}")
    print("Representative 4-chain MCMC diagnostics:")
    for m in ("Bayes", "Bayes-fixedP"):
        md = summary["mcmc_diagnostics"][m]
        extra = f", post_corr(p,beta)={md['posterior_corr_p_beta']:.3f}" if m == "Bayes" else ""
        print(f"  {m:13s} max_split_Rhat={md['max_split_rhat']:.3f}, min_bulk_ESS={md['min_bulk_ess']:.0f}{extra}")
    print("\nBayes configuration sensitivity check (n={} agents each):".format(n_sens))
    for lbl, sd in sens_summary.items():
        print(f"  {lbl:14s} r_h={sd['r_h']:.2f}, r_p={sd['r_p']:.2f}, r_beta={sd['r_beta']:.2f}, "
              f"r_k={sd['r_k']:.2f}, beta@bound={sd['frac_beta_at_bound']:.0%}, p@bound={sd['frac_p_at_bound']:.0%}, "
              f"corr(err_p,err_beta)={sd['corr_err_p_err_beta']:.2f}")


if __name__ == "__main__":
    main()
