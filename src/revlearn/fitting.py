"""Parameter estimation: multi-start MLE / MAP, block cross-validation, and MCMC.

* ``fit``            -- maximum-likelihood (default) or MAP estimate via L-BFGS-B with
                        multiple random starts (likelihood surfaces are multimodal
                        near the parameter bounds).
* ``cross_validate`` -- K-fold CV over *contiguous trial blocks*. Parameters are fit on
                        the training trials only; the held-out log-likelihood is the
                        one-step-ahead predictive log-probability of the test-block
                        choices (the learner's latent state is filtered through all
                        earlier trials, exactly as a real agent's would be).
* ``sample_posterior``-- adaptive random-walk Metropolis in a logit-transformed
                        parameter space, used for posterior-predictive checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata


@dataclass
class FitResult:
    model: str
    params: np.ndarray
    loglik: float          # log-likelihood of ALL trials at ``params``
    log_post: float        # objective value that was maximised (train mask only)
    n_trials: int
    k: int
    success: bool
    param_names: tuple = field(default_factory=tuple)

    @property
    def aic(self) -> float:
        return 2 * self.k - 2 * self.loglik

    @property
    def bic(self) -> float:
        return self.k * np.log(self.n_trials) - 2 * self.loglik


def _objective(theta, model, choices, rewards, mask, use_prior):
    ll = model.trial_loglik(theta, choices, rewards)
    total = ll.sum() if mask is None else ll[mask].sum()
    if use_prior:
        total += model.log_prior(theta)
    return -total


def fit(model, choices, rewards, method: str = "mle", n_starts: int = 8,
        rng: np.random.Generator | None = None, mask: np.ndarray | None = None) -> FitResult:
    """Fit ``model`` to one agent's data.

    method : "mle" or "map".  ``mask`` (bool, length T) restricts the objective to the
    training trials (used by cross-validation); ``loglik`` in the result is always the
    full-sequence log-likelihood at the fitted parameters.
    """
    if method not in ("mle", "map"):
        raise ValueError("method must be 'mle' or 'map'")
    if n_starts < 1:
        raise ValueError(f"n_starts must be >= 1, got {n_starts}")
    rng = np.random.default_rng() if rng is None else rng
    choices, rewards = np.asarray(choices, int), np.asarray(rewards, int)
    best_x, best_f, ok = None, np.inf, False
    for _ in range(n_starts):
        x0 = np.array([rng.uniform(lo, hi) for lo, hi in model.start_box])
        res = minimize(_objective, x0, args=(model, choices, rewards, mask, method == "map"),
                       method="L-BFGS-B", bounds=model.bounds)
        if np.isfinite(res.fun) and res.fun < best_f:
            best_x, best_f, ok = res.x, float(res.fun), bool(res.success)
    if best_x is None:
        raise RuntimeError("All optimisation starts produced non-finite objective values")
    ll_all = float(model.trial_loglik(best_x, choices, rewards).sum())
    return FitResult(model.name, best_x, ll_all, -best_f, len(choices), model.n_params, ok,
                     tuple(model.param_names))


def contiguous_folds(n_trials: int, k: int):
    return np.array_split(np.arange(n_trials), k)


def cross_validate(model, choices, rewards, k_folds: int = 5, method: str = "mle",
                   n_starts: int = 5, rng: np.random.Generator | None = None) -> float:
    """Mean held-out log-likelihood per trial under contiguous K-fold CV."""
    rng = np.random.default_rng() if rng is None else rng
    T = len(choices)
    if not (2 <= k_folds <= T):
        raise ValueError(f"k_folds must satisfy 2 <= k_folds <= len(choices) ({T}), got {k_folds}")
    total = 0.0
    for test_idx in contiguous_folds(T, k_folds):
        train = np.ones(T, bool)
        train[test_idx] = False
        res = fit(model, choices, rewards, method=method, n_starts=n_starts, rng=rng, mask=train)
        ll = model.trial_loglik(res.params, choices, rewards)
        total += ll[test_idx].sum()
    return total / T


def _logit_log_jac(u: np.ndarray) -> float:
    """Log |det dx/du| (up to constant log(hi - lo)) computed directly in u-space."""
    total = 0.0
    for ui in u:
        val = float(ui)
        if val >= 0.0:
            total += -val - 2.0 * math.log1p(math.exp(-val))
        else:
            total += val - 2.0 * math.log1p(math.exp(val))
    return total


def sample_posterior(model, choices, rewards, theta0, n_warmup: int = 600, n_samples: int = 1000,
                     rng: np.random.Generator | None = None):
    """Adaptive random-walk Metropolis over the bounded parameter box.

    Parameters are mapped to R with a scaled logit; the posterior density in that space
    includes the Jacobian computed directly in u-space.  Proposals outside |u| <= 30
    are rejected before mapping back to parameter bounds.  The proposal covariance is
    re-estimated from the chain at 1/3, 2/3 and the end of warm-up.
    Returns (samples [n_samples, k], accept_rate).
    """
    rng = np.random.default_rng() if rng is None else rng
    choices, rewards = np.asarray(choices, int), np.asarray(rewards, int)
    lo = np.array([b[0] for b in model.bounds], dtype=float)
    hi = np.array([b[1] for b in model.bounds], dtype=float)
    d = len(lo)

    def to_u(x):
        s = np.clip((x - lo) / (hi - lo), 1e-4, 1.0 - 1e-4)
        return np.log(s / (1.0 - s))

    def to_x(u):
        return lo + (hi - lo) * expit(u)

    def log_post(u):
        if not np.all(np.isfinite(u)) or any(abs(float(ui)) > 30.0 for ui in u):
            return -math.inf
        x = to_x(u)
        ll = float(model.trial_loglik(x, choices, rewards).sum())
        lp_prior = float(model.log_prior(x))
        val = ll + lp_prior + _logit_log_jac(u)
        return val if math.isfinite(val) else -math.inf

    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1; got {n_samples}")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0; got {n_warmup}")
    u = to_u(np.asarray(theta0, float))
    lp = log_post(u)
    cov = np.eye(d) * 0.1
    scale = 2.38 ** 2 / d
    chain = np.empty((n_warmup + n_samples, d))
    adapt_at = {n_warmup // 3, 2 * n_warmup // 3, n_warmup}
    L = np.linalg.cholesky(scale * cov)
    acc_after_warmup = 0
    for i in range(n_warmup + n_samples):
        prop = u + L @ rng.standard_normal(d)
        lp_prop = log_post(prop)
        if math.isfinite(lp_prop) and math.log(max(rng.random(), 1e-300)) < lp_prop - lp:
            u, lp = prop, lp_prop
            if i >= n_warmup:
                acc_after_warmup += 1
        chain[i] = u
        if (i + 1) in adapt_at:
            seg = chain[max(0, (i + 1) // 2): i + 1]
            if len(seg) > 20:
                cov = np.cov(seg.T).reshape(d, d) + 1e-6 * np.eye(d)
                L = np.linalg.cholesky(scale * cov)
    samples = to_x(chain[n_warmup:])
    return samples, acc_after_warmup / max(n_samples, 1)


def _split_rhat_and_ess_1d(chains_2d: np.ndarray) -> tuple[float, float]:
    """Compute split-Rhat and Geyer IPS effective sample size for (n_chains, n_samples)."""
    c, N = chains_2d.shape
    n = N // 2
    if c < 2 or n < 2:
        raise ValueError("Need at least 2 chains and 4 samples per chain for split-Rhat and ESS")
    split = np.vstack([chains_2d[:, :n], chains_2d[:, n: 2 * n]])
    m = split.shape[0]
    chain_means = split.mean(axis=1)
    B = n * float(np.var(chain_means, ddof=1))
    W = float(np.mean(np.var(split, axis=1, ddof=1)))
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    if W <= 0.0:
        rhat = 1.0 if B == 0.0 else float("nan")
        ess = float(m * n) if B == 0.0 else 0.0
        return rhat, ess
    rhat = float(math.sqrt(var_hat / W))

    nfft = 1 << (2 * n - 1).bit_length()
    centered = split - chain_means[:, None]
    fft_vals = np.fft.rfft(centered, n=nfft, axis=1)
    acov = np.fft.irfft(fft_vals * np.conjugate(fft_vals), n=nfft, axis=1)[:, :n] / n
    mean_acov = acov.mean(axis=0)
    rho = 1.0 - (W - mean_acov) / var_hat
    rho[0] = 1.0

    tau = -1.0
    p_prev = math.inf
    for k in range(n // 2):
        pk = float(rho[2 * k] + rho[2 * k + 1])
        if pk <= 0.0:
            break
        if k > 0:
            pk = min(pk, p_prev)
        tau += 2.0 * pk
        p_prev = pk
    tau = max(1.0, tau)
    ess = float((m * n) / tau)
    return rhat, ess


def mcmc_diagnostics(chains: np.ndarray, param_names: tuple[str, ...] | None = None) -> dict:
    """Compute split-Rhat, standard ESS, and rank-normalized bulk ESS across chains.

    Parameters
    ----------
    chains : ndarray of shape (n_chains, n_samples, n_params) or (n_chains, n_samples).
    """
    arr = np.asarray(chains, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D chains array, got shape {arr.shape}")
    c, n, d = arr.shape
    if c < 2 or n < 4:
        raise ValueError("mcmc_diagnostics requires >= 2 chains and >= 4 samples per chain")
    names = param_names if param_names is not None else tuple(f"param_{j}" for j in range(d))

    split_rhat, ess, bulk_rhat, bulk_ess = {}, {}, {}, {}
    for j, name in enumerate(names):
        sub = arr[:, :, j]
        r_j, e_j = _split_rhat_and_ess_1d(sub)
        ranks = rankdata(sub.ravel(), method="average")
        z = norm.ppf((ranks - 0.375) / (ranks.size + 0.25)).reshape(c, n)
        br_j, be_j = _split_rhat_and_ess_1d(z)
        split_rhat[name] = r_j
        ess[name] = e_j
        bulk_rhat[name] = br_j
        bulk_ess[name] = be_j

    return {
        "n_chains": c,
        "n_samples_per_chain": n,
        "split_rhat": split_rhat,
        "ess": ess,
        "bulk_split_rhat": bulk_rhat,
        "bulk_ess": bulk_ess,
        "max_split_rhat": float(np.nanmax(list(split_rhat.values()))),
        "max_bulk_split_rhat": float(np.nanmax(list(bulk_rhat.values()))),
        "min_ess": float(np.nanmin(list(ess.values()))),
        "min_bulk_ess": float(np.nanmin(list(bulk_ess.values()))),
    }


def sample_posterior_chains(model, choices, rewards, theta0, n_chains: int = 4,
                            n_warmup: int = 600, n_samples: int = 1000,
                            rng: np.random.Generator | None = None) -> dict:
    """Run multiple independent MCMC chains from dispersed initial points and return diagnostics."""
    if n_chains < 2:
        raise ValueError(f"n_chains must be >= 2, got {n_chains}")
    rng = np.random.default_rng() if rng is None else rng
    lo = np.array([b[0] for b in model.bounds], dtype=float)
    hi = np.array([b[1] for b in model.bounds], dtype=float)
    theta_base = np.asarray(theta0, dtype=float)
    s0 = np.clip((theta_base - lo) / (hi - lo), 1e-3, 1.0 - 1e-3)
    u0 = np.log(s0 / (1.0 - s0))

    child_rngs = [np.random.default_rng(int(s.generate_state(1)[0]))
                  for s in np.random.SeedSequence(int(rng.integers(0, 2**31 - 1))).spawn(n_chains)]
    chains = np.empty((n_chains, n_samples, model.n_params))
    accept_rates = []
    for idx in range(n_chains):
        if idx == 0:
            th_init = theta_base
        else:
            u_init = np.clip(u0 + child_rngs[idx].normal(0.0, 0.5, size=model.n_params), -10.0, 10.0)
            th_init = lo + (hi - lo) * expit(u_init)
        samp, acc = sample_posterior(model, choices, rewards, th_init,
                                     n_warmup=n_warmup, n_samples=n_samples, rng=child_rngs[idx])
        chains[idx] = samp
        accept_rates.append(float(acc))

    diag = mcmc_diagnostics(chains, param_names=tuple(model.param_names))
    return {"chains": chains, "accept_rates": accept_rates, "diagnostics": diag}
