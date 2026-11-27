"""Validation experiments for FFT numerical accuracy, algorithmic ablation,
Markov-basis MCMC diagnostics, matched Legendre-basis GLMM/GLM comparison,
and timestamp discretization sensitivity.

Outputs are written to results/validation/:
  1. fft_accuracy.csv              (hybrid FFT vs direct & 50-digit mpmath convolution)
  2. ablation_benchmark.csv        (sequential, dedup, dedup+squaring, full chebwin + peak memory)
  3. mcmc_diagnostics.csv          (6-move connectivity up to S<=12, mixing, two budgets)
  4. glmm_matched_validation.csv   (Legendre-basis glmmTMB + matched-layout GLM vs chebwin)
  5. discretization_sensitivity.csv (d=3, d=4 Chebyshev-Lobatto rounded to finite sampling grids)
  6. validation_meta.json          (hardware and software versions)
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from collections import deque
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.polynomial import legendre
from scipy.signal import fftconvolve
import scipy.special as spspec

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from chebwin import chebyshev_nodes, equal_nodes, kernel
from chebwin.comparators import pooled_glm_test
from chebwin.inference import analyze, fiber_pmf, _unique_rows
from higher_rank_and_runtime import analyze_2d_k5, analyze_1d_naive, MOVES_K5

OUT = ROOT / 'results' / 'validation'
SHARED = np.array([0.0, 0.4, -0.3])
SIGMA = np.array([0.0, 0.5, 0.5])


def _direct_convolve_unit(X, w):
    """Exact float64 direct (non-FFT) deduplicated repeated-squaring convolution."""
    u, _, counts = _unique_rows(X)
    dist = np.array([1.0], dtype=np.float64)
    lo_total = 0
    n_inf = 0
    for row, c in zip(u, counts):
        lo, p = fiber_pmf(row, w)
        if len(p) < 2:
            continue
        n_inf += int(c)
        lo_total += int(c) * lo
        res = np.array([1.0], dtype=np.float64)
        base = p.copy()
        k = int(c)
        while k:
            if k & 1:
                res = np.convolve(res, base)
            k >>= 1
            if k:
                base = np.convolve(base, base)
        dist = np.convolve(dist, res)
        dist /= dist.sum()
    if n_inf == 0:
        return 1.0, len(dist)
    idx = -lo_total
    p_val = float(min(1.0, 2.0 * min(dist[:idx + 1].sum(), dist[idx:].sum())))
    return p_val, len(dist)


def _mpmath_convolve_unit(X, w, dps=50):
    """Arbitrary-precision exact convolution reference via mpmath."""
    mp.mp.dps = dps
    u, _, counts = _unique_rows(X)
    dist = [mp.mpf(1)]
    lo_total = 0
    n_inf = 0

    def mp_conv(a, b):
        out = [mp.mpf(0)] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai == 0:
                continue
            for j, bj in enumerate(b):
                out[i + j] += ai * bj
        return out

    def mp_pow(p, k):
        res = [mp.mpf(1)]
        base = list(p)
        while k:
            if k & 1:
                res = mp_conv(res, base)
            k >>= 1
            if k:
                base = mp_conv(base, base)
        return res

    for row, c in zip(u, counts):
        lo, p = fiber_pmf(row, w)
        if len(p) < 2:
            continue
        t_vals = np.arange(lo, lo + len(p), dtype=np.int64)
        ws = []
        for t in t_vals:
            y = row + t * w
            val = mp.mpf(1)
            for yi in y:
                val /= mp.factorial(int(yi))
            ws.append(val)
        s = mp.fsum(ws)
        pmp = [v / s for v in ws]
        n_inf += int(c)
        lo_total += int(c) * lo
        dist = mp_conv(dist, mp_pow(pmp, int(c)))
    if n_inf == 0:
        return mp.mpf(1)
    idx = -lo_total
    lo_tail = mp.fsum(dist[:idx + 1])
    hi_tail = mp.fsum(dist[idx:])
    return min(mp.mpf(1), 2 * min(lo_tail, hi_tail))


def _forced_fft_unit(X, w):
    """Force fftconvolve on every nontrivial convolution step to evaluate FFT-path accuracy."""
    u, _, counts = _unique_rows(X)
    dist = np.array([1.0], dtype=np.float64)
    lo_total = 0
    n_inf = 0
    fft_calls = 0
    neg_events = 0

    def fconv(a, b):
        nonlocal fft_calls, neg_events
        if len(a) == 1 or len(b) == 1:
            return np.convolve(a, b)
        fft_calls += 1
        raw = fftconvolve(a, b)
        if np.any(raw < 0):
            neg_events += 1
        out = np.maximum(raw, 0.0)
        s = out.sum()
        return out / s if s > 0 else out

    for row, c in zip(u, counts):
        lo, p = fiber_pmf(row, w)
        if len(p) < 2:
            continue
        n_inf += int(c)
        lo_total += int(c) * lo
        res = np.array([1.0], dtype=np.float64)
        base = p.copy()
        k = int(c)
        while k:
            if k & 1:
                res = fconv(res, base)
            k >>= 1
            if k:
                base = fconv(base, base)
        dist = fconv(dist, res)
    if n_inf == 0:
        return 1.0, 0, 0
    idx = -lo_total
    p_val = float(min(1.0, 2.0 * min(dist[:idx + 1].sum(), dist[idx:].sum())))
    return p_val, fft_calls, neg_events


def run_fft_accuracy():
    """Validate production chebwin convolution (exact switching rule min(len(a), len(b)) >= 64)
    against direct float64, 50-digit mpmath, and an explicit forced-FFT path, plus an
    analytical 500-trial identical-fiber extreme-tail stress test (exact p = 2^-499).
    """
    import chebwin.inference as ci

    OUT.mkdir(parents=True, exist_ok=True)
    u_ch = chebyshev_nodes(2)
    w_ch = kernel(u_ch)
    V = legendre.legvander(2 * u_ch - 1, 2)

    orig_conv = ci._convolve
    prod_fft_counter = [0]

    def instrumented_conv(a, b, method='direct'):
        if method == 'direct':
            out = np.convolve(a, b)
        elif method == 'fft':
            if min(len(a), len(b)) < 64:
                out = np.convolve(a, b)
            else:
                prod_fft_counter[0] += 1
                out = fftconvolve(a, b)
                out[out < 0] = 0
        else:
            raise ValueError(f'Unknown method: {method}')
        s = out.sum()
        return out / s if s > 0 else out

    ci._convolve = instrumented_conv
    try:
        settings = [
            (100, 2.0, 1.0, 20, True),
            (500, 2.0, 1.0, 20, True),
            (500, 2.0, 1.5, 20, True),
            (500, 2.0, 2.2, 20, True),
            (500, 10.0, 1.0, 15, False),
            (500, 10.0, 1.3, 15, False),
            (2000, 2.0, 1.0, 15, False),
            (2000, 2.0, 1.4, 15, False),
            (2000, 10.0, 1.0, 10, False),
            (2000, 10.0, 1.15, 10, False),
        ]
        rows = []
        for si, (n, lam, R, n_reps, do_mp) in enumerate(settings):
            rng = np.random.default_rng(11000 + si)
            for rep in range(n_reps):
                beta = SHARED[None, :] + rng.normal(size=(n, 3)) * SIGMA[None, :]
                mu = lam * np.exp(beta @ V.T)
                mu[:, -1] *= R
                X = rng.poisson(mu)
                prod_fft_counter[0] = 0
                p_prod = analyze(X, w_ch, method='fft')['p_exact']
                prod_ffts = prod_fft_counter[0]
                p_dir, supp_len = _direct_convolve_unit(X, w_ch)
                p_ff, fc, fn = _forced_fft_unit(X, w_ch)
                p_mp_val = np.nan
                abs_err_mp = np.nan
                rel_err_mp = np.nan
                if do_mp and rep < 5:
                    p_mp = _mpmath_convolve_unit(X, w_ch, dps=50)
                    p_mp_val = float(p_mp)
                    abs_err_mp = float(abs(mp.mpf(p_prod) - p_mp))
                    rel_err_mp = float(abs(mp.mpf(p_prod) - p_mp) / p_mp) if p_mp > 0 else 0.0
                rows.append(dict(
                    n=n, rate=lam, R=R, rep=rep, support_len=supp_len,
                    p_direct=p_dir, p_prod=p_prod, prod_fft_calls=prod_ffts,
                    p_mpmath=p_mp_val,
                    abs_err_prod_dir=abs(p_prod - p_dir),
                    rel_err_prod_dir=abs(p_prod - p_dir) / p_dir if p_dir > 0 else 0.0,
                    abs_err_prod_mp=abs_err_mp,
                    rel_err_prod_mp=rel_err_mp,
                    p_forced_fft=p_ff, forced_fft_calls=fc, forced_fft_neg_events=fn,
                    abs_err_fft_dir=abs(p_ff - p_dir),
                    rel_err_fft_dir=abs(p_ff - p_dir) / p_dir if p_dir > 0 else 0.0,
                    agree_05_prod=(p_prod <= 0.05) == (p_dir <= 0.05),
                    agree_bonf_prod=(p_prod <= 5e-5) == (p_dir <= 5e-5),
                    agree_05_fft=(p_ff <= 0.05) == (p_dir <= 0.05),
                    agree_bonf_fft=(p_ff <= 5e-5) == (p_dir <= 5e-5),
                ))
    finally:
        ci._convolve = orig_conv

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'fft_accuracy_raw.csv', index=False)

    def _summ(sub, label):
        return dict(
            stratum=label,
            n_units=len(sub),
            min_p_ref=float(sub['p_direct'].min()),
            max_support=int(sub['support_len'].max()),
            prod_fft_calls=int(sub['prod_fft_calls'].sum()),
            prod_max_abs_err=float(sub['abs_err_prod_dir'].max()),
            prod_mp_max_rel=float(sub['rel_err_prod_mp'].max()) if sub['rel_err_prod_mp'].notna().any() else np.nan,
            fft_max_abs_err=float(sub['abs_err_fft_dir'].max()),
            fft_max_rel_err=float(sub['rel_err_fft_dir'].max()),
            fft_agree_05_pct=100.0 * float(sub['agree_05_fft'].mean()),
            fft_agree_bonf_pct=100.0 * float(sub['agree_bonf_fft'].mean()),
        )

    summary = pd.DataFrame([
        _summ(df[df['p_direct'] > 1e-2], 'Ordinary (p > 1e-2)'),
        _summ(df[(df['p_direct'] <= 1e-2) & (df['p_direct'] > 1e-6)], 'Moderate tail (1e-6 < p <= 1e-2)'),
        _summ(df[(df['p_direct'] <= 1e-6) & (df['p_direct'] > 1e-12)], 'Deep tail (1e-12 < p <= 1e-6)'),
        _summ(df[df['p_direct'] <= 1e-12], 'Extreme tail (p <= 1e-12)'),
        _summ(df, 'All 160 units'),
    ])
    summary.to_csv(OUT / 'fft_accuracy.csv', index=False)

    # Analytical 500-trial identical-fiber extreme-tail stress test (exact p = 2^-499)
    X_stress = np.tile(np.array([0, 2, 0, 1], dtype=np.int64), (500, 1))
    p_stress_exact = 2.0 ** -499
    p_stress_direct = analyze(X_stress, w_ch, method='direct')['p_exact']
    p_stress_fft = analyze(X_stress, w_ch, method='fft')['p_exact']
    p_stress_forced, _, _ = _forced_fft_unit(X_stress, w_ch)

    stress_rows = [
        dict(mode='analytical_reference', p_value=p_stress_exact, abs_err=0.0, rel_err=0.0),
        dict(mode='direct_default', p_value=p_stress_direct,
             abs_err=abs(p_stress_direct - p_stress_exact),
             rel_err=abs(p_stress_direct - p_stress_exact) / p_stress_exact),
        dict(mode='optional_fft_threshold64', p_value=p_stress_fft,
             abs_err=abs(p_stress_fft - p_stress_exact),
             rel_err=abs(p_stress_fft - p_stress_exact) / p_stress_exact),
        dict(mode='forced_fft_all_steps', p_value=p_stress_forced,
             abs_err=abs(p_stress_forced - p_stress_exact),
             rel_err=abs(p_stress_forced - p_stress_exact) / p_stress_exact),
    ]
    pd.DataFrame(stress_rows).to_csv(OUT / 'fft_stress_test.csv', index=False)
    return summary


def _analyze_dedup_direct(X, w):
    u, _, counts = _unique_rows(X)
    dist = np.array([1.0], dtype=np.float64)
    lo_total = 0
    n_inf = 0
    for row, c in zip(u, counts):
        lo, p = fiber_pmf(row, w)
        if len(p) < 2:
            continue
        n_inf += int(c)
        lo_total += int(c) * lo
        for _ in range(int(c)):
            dist = np.convolve(dist, p)
        s = dist.sum()
        if s > 0:
            dist /= s
    if n_inf == 0:
        return 1.0
    idx = -lo_total
    return float(min(1.0, 2.0 * min(dist[:idx + 1].sum(), dist[idx:].sum())))


def run_ablation_and_memory():
    """Ablate deduplication, repeated squaring, and FFT convolution with peak memory."""
    OUT.mkdir(parents=True, exist_ok=True)
    u_ch = chebyshev_nodes(2)
    w_ch = kernel(u_ch)
    V = legendre.legvander(2 * u_ch - 1, 2)
    configs = [
        (100, 0.5), (100, 2.0), (100, 10.0),
        (500, 0.5), (500, 2.0), (500, 10.0),
        (2000, 0.5), (2000, 2.0), (2000, 10.0),
    ]
    n_reps = 15
    rows = []
    for ci, (n, lam) in enumerate(configs):
        rng = np.random.default_rng(90_000 + ci)
        t_seq, t_ded, t_sq, t_full, mem_full = [], [], [], [], []
        for rep in range(n_reps):
            beta = SHARED[None, :] + rng.normal(size=(n, 3)) * SIGMA[None, :]
            X = rng.poisson(lam * np.exp(beta @ V.T))
            t0 = time.perf_counter(); analyze_1d_naive(X, w_ch); t_seq.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); _analyze_dedup_direct(X, w_ch); t_ded.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); _direct_convolve_unit(X, w_ch); t_sq.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                tracemalloc.start()
                t0 = time.perf_counter()
                analyze(X, w_ch)
                dt = (time.perf_counter() - t0) * 1000.0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                t_full.append(dt)
                mem_full.append(peak / 1024.0)
            else:
                t0 = time.perf_counter(); analyze(X, w_ch); t_full.append((time.perf_counter() - t0) * 1000.0)
        rows.append(dict(
            n_trials=n, rate=lam,
            seq_direct_ms=float(np.median(t_seq)),
            dedup_direct_ms=float(np.median(t_ded)),
            squaring_direct_ms=float(np.median(t_sq)),
            full_chebwin_ms=float(np.median(t_full)),
            full_peak_kib=float(mem_full[0]),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'ablation_benchmark.csv', index=False)
    return df


def run_mcmc_connectivity_and_mixing():
    """Verify six-move connectivity for S <= 12 and evaluate MCMC mixing across two budgets."""
    OUT.mkdir(parents=True, exist_ok=True)
    fibers = {}
    for S in range(13):
        for x0 in range(S + 1):
            for x1 in range(S - x0 + 1):
                for x2 in range(S - x0 - x1 + 1):
                    for x3 in range(S - x0 - x1 - x2 + 1):
                        x4 = S - x0 - x1 - x2 - x3
                        m1 = x1 + 2 * x2 + 3 * x3 + 4 * x4
                        m2 = x1 + 4 * x2 + 9 * x3 + 16 * x4
                        fibers.setdefault((S, m1, m2), []).append((x0, x1, x2, x3, x4))

    n_nontrivial = 0
    n_disconnected = 0
    moves_list = [tuple(int(v) for v in mv) for mv in MOVES_K5]
    for pts in fibers.values():
        if len(pts) <= 1:
            continue
        n_nontrivial += 1
        pset = set(pts)
        visited = {pts[0]}
        q = deque([pts[0]])
        while q:
            cur = q.popleft()
            for mv in moves_list:
                nxt = (cur[0]+mv[0], cur[1]+mv[1], cur[2]+mv[2], cur[3]+mv[3], cur[4]+mv[4])
                if nxt in pset and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if len(visited) != len(pset):
            n_disconnected += 1

    u_k5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    V_k5 = legendre.legvander(2 * u_k5 - 1, 2)
    budgets = [('standard', 500, 2000, 2), ('extended', 2000, 8000, 2)]
    rows = []
    for lam_i, lam in enumerate([0.5, 2.0, 10.0]):
        rng = np.random.default_rng(33000 + lam_i)
        datasets = []
        for _ in range(5):
            beta = SHARED[None, :] + rng.normal(size=(500, 3)) * SIGMA[None, :]
            X = rng.poisson(lam * np.exp(beta @ V_k5.T))
            datasets.append((X, analyze_2d_k5(X)['p_exact']))

        for bname, n_burn, n_draws, thin in budgets:
            errs, times, acc_rates, lag1s = [], [], [], []
            for rep, (X, p_ex) in enumerate(datasets):
                t0 = time.perf_counter()
                rng_mc = np.random.default_rng(44000 + 100 * lam_i + rep)
                u, _, counts = _unique_rows(X)
                obs_sum = int(X[:, -1].sum())
                total_draws = np.zeros(n_draws, dtype=np.int64)
                n_steps = n_burn + n_draws * thin
                max_c = int(X.sum(axis=1).max()) + 5
                lfact = spspec.gammaln(np.arange(max_c + 1) + 1.0)
                n_acc_tot = 0
                n_prop_tot = 0
                for row, c in zip(u, counts):
                    if not any(np.all(row + mv >= 0) for mv in MOVES_K5):
                        total_draws += int(row[-1]) * int(c)
                        continue
                    y = row.copy()
                    cur_lp = -lfact[y].sum()
                    move_idx = rng_mc.integers(0, len(MOVES_K5), size=n_steps)
                    unif = np.log(rng_mc.random(size=n_steps))
                    samples = np.empty(n_draws, dtype=np.int64)
                    out_i = 0
                    for step in range(n_steps):
                        n_prop_tot += 1
                        cand = y + MOVES_K5[move_idx[step]]
                        if cand[0] >= 0 and cand[1] >= 0 and cand[2] >= 0 and cand[3] >= 0 and cand[4] >= 0:
                            cand_lp = -lfact[cand].sum()
                            if cand_lp >= cur_lp or unif[step] < (cand_lp - cur_lp):
                                y = cand
                                cur_lp = cand_lp
                                n_acc_tot += 1
                        if step >= n_burn and (step - n_burn) % thin == 0:
                            samples[out_i] = y[4]
                            out_i += 1
                    if c == 1:
                        total_draws += samples
                    else:
                        idx = rng_mc.integers(0, n_draws, size=(int(c), n_draws))
                        total_draws += samples[idx].sum(axis=0)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                p_ge = (np.sum(total_draws >= obs_sum) + 1.0) / (n_draws + 1.0)
                p_le = (np.sum(total_draws <= obs_sum) + 1.0) / (n_draws + 1.0)
                p_mc = float(min(1.0, 2.0 * min(p_ge, p_le)))
                errs.append(abs(p_mc - p_ex))
                times.append(dt_ms)
                acc_rates.append(n_acc_tot / max(1, n_prop_tot))
                td = total_draws.astype(float)
                if td.std() > 0:
                    lag1s.append(float(np.corrcoef(td[:-1], td[1:])[0, 1]))
            rows.append(dict(
                rate=lam, budget=bname, n_burn=n_burn, n_draws=n_draws, thin=thin,
                median_ms=float(np.median(times)),
                median_abs_err=float(np.median(errs)),
                rmse=float(np.sqrt(np.mean(np.square(errs)))),
                max_abs_err=float(np.max(errs)),
                mean_accept_rate=float(np.mean(acc_rates)),
                mean_lag1_acf=float(np.mean(lag1s)) if lag1s else 0.0,
                connected_fibers_S12=n_nontrivial,
                disconnected_S12=n_disconnected,
            ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'mcmc_diagnostics.csv', index=False)
    return df


def run_glmm_matched_validation():
    """Compare chebwin, pooled GLM, and correctly specified Legendre-basis glmmTMB
    on both Chebyshev-Lobatto and equally spaced four-window layouts.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    rscript = os.environ.get('RSCRIPT') or shutil.which('Rscript')
    if not rscript or not Path(rscript).exists():
        print('Rscript not found; skipping glmmTMB validation.')
        return None
    u_ch = chebyshev_nodes(2)
    u_eq = equal_nodes(2)
    w_ch = kernel(u_ch)
    w_eq = kernel(u_eq)
    V_ch = legendre.legvander(2 * u_ch - 1, 2)
    V_eq = legendre.legvander(2 * u_eq - 1, 2)

    cells = [(2.0, 1.0, 1.0), (2.0, 1.0, 1.5), (2.0, 0.5, 1.0), (2.0, 0.5, 1.5)]
    n_reps = 100
    n_trials = 500
    py_rows = []
    glmm_exports = []
    for ci, (rate, q, R) in enumerate(cells):
        for rep in range(n_reps):
            rng = np.random.default_rng([88000 + ci, rep])
            beta = SHARED[None, :] + rng.normal(size=(n_trials, 3)) * SIGMA[None, :]
            mu_ch = rate * q * np.exp(beta @ V_ch.T); mu_ch[:, -1] *= R
            mu_eq = rate * q * np.exp(beta @ V_eq.T); mu_eq[:, -1] *= R
            X_ch = rng.poisson(mu_ch)
            X_eq = rng.poisson(mu_eq)
            a_ch = analyze(X_ch, w_ch)
            a_eq = analyze(X_eq, w_eq)
            g_ch = pooled_glm_test(X_ch, u_ch)
            g_eq = pooled_glm_test(X_eq, u_eq)
            py_rows.append(dict(
                cell_id=ci, rate=rate, q=q, R=R, rep=rep,
                cheb_exact=a_ch['p_exact'], cheb_robust=a_ch['p_robust'],
                eq_exact=a_eq['p_exact'], eq_robust=a_eq['p_robust'],
                glm_cheb=g_ch['p'], glm_eq=g_eq['p'],
            ))
            glmm_exports.append((ci, 'cheb', rep, X_ch, V_ch))
            glmm_exports.append((ci, 'eq', rep, X_eq, V_eq))

    r_code = r"""
if (nzchar(Sys.getenv('R_LIB'))) .libPaths(c(Sys.getenv('R_LIB'), .libPaths()))
suppressPackageStartupMessages({library(glmmTMB); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
d <- fread(args[1])
res <- list()
for (s in split(d, by = 'job_id')) {
  t0 <- proc.time()[['elapsed']]
  p <- NA_real_; status <- 'ok'
  fit <- tryCatch(suppressWarnings(glmmTMB(y ~ P1 + P2 + resp + diag(1 + P1 + P2 | trial),
                                          family = poisson, data = s)),
                  error = function(e) NULL)
  if (is.null(fit)) {
    p <- 1; status <- 'fit_error'
  } else {
    co <- tryCatch(summary(fit)$coefficients$cond, error = function(e) NULL)
    if (is.null(co) || !('resp' %in% rownames(co)) || !is.finite(co['resp', 4])) {
      p <- 1; status <- 'nonconvergence'
    } else {
      p <- co['resp', 4]
      if (!isTRUE(fit$sdr$pdHess)) status <- 'non_pd_hessian'
    }
  }
  dt <- (proc.time()[['elapsed']] - t0) * 1000.0
  res[[length(res) + 1]] <- data.table(job_id = s$job_id[1], p = p, status = status, elapsed_ms = dt)
}
fwrite(rbindlist(res), args[2])
"""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        r_file = td / 'fit_leg_glmm.R'
        r_file.write_text(r_code, encoding='utf-8')
        n_workers = 8
        chunks = [glmm_exports[i::n_workers] for i in range(n_workers)]

        def _run_chunk(chunk_idx, chunk):
            recs = []
            meta_map = {}
            for local_id, (ci, layout, rep, X, V) in enumerate(chunk):
                job_id = chunk_idx * 10000 + local_id
                meta_map[job_id] = (ci, layout, rep)
                t_idx = np.repeat(np.arange(n_trials), 4)
                p1 = np.tile(V[:, 1], n_trials)
                p2 = np.tile(V[:, 2], n_trials)
                resp = np.tile([0, 0, 0, 1], n_trials)
                recs.append(pd.DataFrame(dict(job_id=job_id, trial=t_idx, P1=p1, P2=p2, resp=resp, y=X.reshape(-1))))
            inp = td / f'in_{chunk_idx}.csv'
            out = td / f'out_{chunk_idx}.csv'
            pd.concat(recs, ignore_index=True).to_csv(inp, index=False)
            subprocess.run([rscript, str(r_file), str(inp), str(out)], check=True)
            odf = pd.read_csv(out)
            odf['cell_id'] = [meta_map[j][0] for j in odf['job_id']]
            odf['layout'] = [meta_map[j][1] for j in odf['job_id']]
            odf['rep'] = [meta_map[j][2] for j in odf['job_id']]
            return odf

        gdf = pd.concat(Parallel(n_jobs=n_workers)(delayed(_run_chunk)(i, c) for i, c in enumerate(chunks)), ignore_index=True)

    pdf = pd.DataFrame(py_rows)
    g_cheb = gdf[gdf['layout'] == 'cheb'].rename(columns={'p': 'glmm_cheb', 'status': 'status_cheb', 'elapsed_ms': 'ms_cheb'})
    g_eq = gdf[gdf['layout'] == 'eq'].rename(columns={'p': 'glmm_eq', 'status': 'status_eq', 'elapsed_ms': 'ms_eq'})
    merged = pdf.merge(g_cheb[['cell_id', 'rep', 'glmm_cheb', 'status_cheb', 'ms_cheb']], on=['cell_id', 'rep'])
    merged = merged.merge(g_eq[['cell_id', 'rep', 'glmm_eq', 'status_eq', 'ms_eq']], on=['cell_id', 'rep'])

    summary = merged.groupby(['rate', 'q', 'R']).agg(
        n_reps=('rep', 'size'),
        cheb_exact=('cheb_exact', lambda p: 100.0 * (p <= 0.05).mean()),
        cheb_robust=('cheb_robust', lambda p: 100.0 * (p <= 0.05).mean()),
        eq_robust=('eq_robust', lambda p: 100.0 * (p <= 0.05).mean()),
        glm_cheb=('glm_cheb', lambda p: 100.0 * (p <= 0.05).mean()),
        glm_eq=('glm_eq', lambda p: 100.0 * (p <= 0.05).mean()),
        glmm_cheb=('glmm_cheb', lambda p: 100.0 * (p <= 0.05).mean()),
        glmm_eq=('glmm_eq', lambda p: 100.0 * (p <= 0.05).mean()),
        glmm_cheb_ok_pct=('status_cheb', lambda s: 100.0 * (s == 'ok').mean()),
        glmm_eq_ok_pct=('status_eq', lambda s: 100.0 * (s == 'ok').mean()),
        glmm_cheb_med_ms=('ms_cheb', 'median'),
        glmm_eq_med_ms=('ms_eq', 'median'),
    ).reset_index()
    summary.to_csv(OUT / 'glmm_matched_validation.csv', index=False)
    return summary


def _disc_cell(d, fs_hz, span_s, n_reps, seed):
    u_nom = chebyshev_nodes(d)
    w = kernel(u_nom)
    if fs_hz is None:
        u_act = u_nom.copy()
        label = 'Exact (continuous)'
    else:
        dt = 1.0 / fs_hz
        u_act = (np.round((u_nom * span_s) / dt) * dt) / span_s
        label = f'{fs_hz:g} Hz ({1000.0/fs_hz:g} ms)'
    leakage = max(abs(float(np.sum(w * (u_act ** p)))) for p in range(1, d + 1))
    V_act = legendre.legvander(2 * u_act - 1, d)
    if d == 3:
        shared = np.array([0.0, 0.4, -0.3, 0.25])
        sigma = np.array([0.0, 0.5, 0.5, 0.35])
    else:
        shared = np.array([0.0, 0.4, -0.3, 0.25, -0.2])
        sigma = np.array([0.0, 0.5, 0.5, 0.35, 0.25])
    rng = np.random.default_rng(seed)
    p_ex, p_rob, mean_z = [], [], []
    for _ in range(n_reps):
        beta = shared[None, :] + rng.normal(size=(500, d + 1)) * sigma[None, :]
        X = rng.poisson(2.0 * np.exp(beta @ V_act.T))
        a = analyze(X, w)
        p_ex.append(a['p_exact'])
        p_rob.append(a['p_robust'])
        mean_z.append(a['z'])
    return dict(
        degree=d, grid=label, fs_hz=fs_hz if fs_hz is not None else np.inf,
        max_center_shift_ms=float(np.max(np.abs(u_act - u_nom)) * span_s * 1000.0),
        max_moment_leakage=leakage,
        mean_score_z=float(np.mean(mean_z)),
        exact_rej_pct=100.0 * float(np.mean(np.array(p_ex) <= 0.05)),
        robust_rej_pct=100.0 * float(np.mean(np.array(p_rob) <= 0.05)),
    )


def run_discretization_sensitivity():
    """Evaluate rounding sensitivity for d = 3 and d = 4 Chebyshev-Lobatto centers."""
    OUT.mkdir(parents=True, exist_ok=True)
    grids = [None, 30000.0, 1000.0, 100.0, 20.0, 10.0]
    jobs = [(d, fs, 1.4, 1000, 66000 + i) for i, (d, fs) in enumerate((d, fs) for d in [3, 4] for fs in grids)]
    df = pd.DataFrame(Parallel(n_jobs=12)(delayed(_disc_cell)(*j) for j in jobs))
    df.to_csv(OUT / 'discretization_sensitivity.csv', index=False)
    return df


def run_corpus_direct_verification():
    """Verify exact p-values, alpha=0.05 rejections, and 5% BH discoveries across all
    real-data count arrays under method='direct' vs. optional method='fft'.
    """
    import chebwin.inference as ci
    from scipy.stats import false_discovery_control

    OUT.mkdir(parents=True, exist_ok=True)
    w_map = {
        'equal_d2': kernel(equal_nodes(2)),
        'chebyshev_d2': kernel(chebyshev_nodes(2)),
    }

    def check_session(f, layout, dname):
        key = f'{layout}__{dname}'
        z = np.load(f)
        if key not in z.files:
            return None
        X_all = z[key]
        w = w_map[dname]
        p_dir = np.empty(X_all.shape[0])
        p_fft = np.empty(X_all.shape[0])
        fft_units = 0
        fft_calls = 0
        orig = ci._convolve
        for i in range(X_all.shape[0]):
            X = X_all[i]
            p_dir[i] = ci.exact_test(X, w, method='direct')['p']
            calls = [0]

            def spy(a, b, method='direct'):
                if method == 'fft' and min(len(a), len(b)) >= 64:
                    calls[0] += 1
                return orig(a, b, method=method)

            ci._convolve = spy
            try:
                p_fft[i] = ci.exact_test(X, w, method='fft')['p']
            finally:
                ci._convolve = orig
            if calls[0] > 0:
                fft_units += 1
                fft_calls += calls[0]
        return p_dir, p_fft, fft_units, fft_calls

    jobs = [
        ('allen', 'placebo', 'chebyshev_d2'),
        ('allen', 'stimulus', 'chebyshev_d2'),
        ('allen', 'stimulus', 'equal_d2'),
        ('mouse', 'placebo', 'chebyshev_d2'),
        ('mouse', 'stimulus', 'chebyshev_d2'),
        ('mouse', 'stimulus', 'equal_d2'),
        ('organoid_well', 'placebo', 'chebyshev_d2'),
        ('organoid', 'placebo', 'chebyshev_d2'),
    ]
    rows = []
    for ds, layout, dname in jobs:
        files = sorted((ROOT / 'results' / ds).glob('*/counts.npz'))
        if not files:
            continue
        res = Parallel(n_jobs=12)(delayed(check_session)(f, layout, dname) for f in files)
        res = [r for r in res if r is not None]
        p_dir = np.concatenate([r[0] for r in res])
        p_fft = np.concatenate([r[1] for r in res])
        rows.append(dict(
            dataset=ds, layout=layout, design=dname, n_units=len(p_dir),
            fft_units=sum(r[2] for r in res),
            fft_calls=sum(r[3] for r in res),
            max_abs_diff=float(np.max(np.abs(p_dir - p_fft))),
            rej05_dir_pct=round(100.0 * float(np.mean(p_dir <= 0.05)), 4),
            rej05_fft_pct=round(100.0 * float(np.mean(p_fft <= 0.05)), 4),
            dec_diff_05=int(np.sum((p_dir <= 0.05) != (p_fft <= 0.05))),
            bh05_dir_pct=round(100.0 * float(np.mean(false_discovery_control(p_dir) <= 0.05)), 4),
            bh05_fft_pct=round(100.0 * float(np.mean(false_discovery_control(p_fft) <= 0.05)), 4),
            dec_diff_bh=int(np.sum((false_discovery_control(p_dir) <= 0.05) != (false_discovery_control(p_fft) <= 0.05))),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'corpus_direct_verification.csv', index=False)
    return df


if __name__ == '__main__':
    run_fft_accuracy()
    run_corpus_direct_verification()
    run_ablation_and_memory()
    run_mcmc_connectivity_and_mixing()
    run_glmm_matched_validation()
    run_discretization_sensitivity()
