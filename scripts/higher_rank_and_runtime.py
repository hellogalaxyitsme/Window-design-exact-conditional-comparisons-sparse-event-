"""Higher-rank window designs, interior response windows, and runtime scalability benchmarks.

Implements three fixed-seed analyses:
  1. Comparison of minimal-window Chebyshev-Lobatto placement (k = 4, rank 1),
     equally spaced placement (k = 4, rank 1), five-window midpoint-augmented
     equal spacing (k = 5, rank 2, exact 2D fiber enumeration), and interior
     Chebyshev-Lobatto response placement (u = 0.75):
       - exact fiber cardinality and conditional Fisher information vs. rate;
       - quadratic-drift simulation study (1,000 replicates of 500 trials);
       - mouse cortical stimulation recordings (3,046 units across 10 sessions,
         when spike times from extract_mouse.py are present).
  2. Single-core per-unit runtime benchmark comparing chebwin deduplicated
     repeated-squaring hybrid direct/FFT convolution, sequential 1D direct
     convolution, exact 2D rank-2 enumeration, Markov-basis Metropolis-Hastings
     MCMC (k = 5, with exact p-value accuracy), pooled Poisson GLM, and
     Poisson GLMM (glmmTMB in R), plus full-corpus single-core timing on the
     Allen Neuropixels and mouse cortex window-count arrays.

Outputs are written to results/computation/.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.polynomial import legendre
import scipy.special as spspec
import scipy.stats as spstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from chebwin import chebyshev_nodes, equal_nodes, kernel
from chebwin.comparators import pooled_glm_test
from chebwin.inference import analyze, fiber_pmf, _convolve, _power_conv, _unique_rows
from common import count_windows, perturb

OUT = ROOT / 'results' / 'computation'

SHARED = np.array([0.0, 0.4, -0.3])
SIGMA = np.array([0.0, 0.5, 0.5])
N_TRIALS_SIM = 500
N_REPS_SIM = 1000

MOVES_K5 = np.array([
    [1, -3, 3, -1, 0],
    [-1, 3, -3, 1, 0],
    [0, 1, -3, 3, -1],
    [0, -1, 3, -3, 1],
    [1, -2, 0, 2, -1],
    [-1, 2, 0, -2, 1],
], dtype=np.int64)


def fiber_2d_k5(x, log_response=0.0):
    """Exact 2D conditional law of t = y4 - x4 for k = 5 midpoint-augmented windows
    u = (0, 1/4, 1/2, 3/4, 1) under quadratic drift (d = 2).

    Integer lattice basis of ker(A):
      b1 = (1, -3, 3, -1, 0),  b2 = (0, 1, -3, 3, -1).
    Parameterized by y(a, b) = x + a*b1 + b*b2 with y4 = x4 - b and t = -b.
    Returns (lo_t, pmf_over_t, n_fiber_points).
    """
    x0, x1, x2, x3, x4 = (int(v) for v in x)
    b_min = max(-((x0 + x3) // 3), -3 * x0 - x1, -((3 * x3 + x2) // 6))
    b_max = min(x4, (x1 + x2) // 2)

    if b_min > b_max:
        return 0, np.array([1.0]), 1

    x2_div3 = x2 // 3
    b_vals = []
    log_weights = []
    total_pts = 0
    for b in range(b_min, b_max + 1):
        a_lo = max(-x0, b - x2_div3)
        a_hi = min((x1 + b) // 3, x3 + 3 * b)
        if a_lo > a_hi:
            continue
        a = np.arange(a_lo, a_hi + 1, dtype=np.int64)
        y0 = x0 + a
        y1 = x1 - 3 * a + b
        y2 = x2 + 3 * a - 3 * b
        y3 = x3 - a + 3 * b
        y4 = x4 - b
        lp = -(
            spspec.gammaln(y0 + 1)
            + spspec.gammaln(y1 + 1)
            + spspec.gammaln(y2 + 1)
            + spspec.gammaln(y3 + 1)
            + spspec.gammaln(y4 + 1)
        )
        lw = float(spspec.logsumexp(lp)) + log_response * (-b)
        b_vals.append(b)
        log_weights.append(lw)
        total_pts += len(a)

    if not b_vals:
        return 0, np.array([1.0]), 1

    t_vals = np.array([-b for b in b_vals[::-1]], dtype=np.int64)
    lw_arr = np.array(log_weights[::-1], dtype=np.float64)
    lo_t = int(t_vals[0])
    hi_t = int(t_vals[-1])
    log_dense = np.full(hi_t - lo_t + 1, -np.inf)
    log_dense[t_vals - lo_t] = lw_arr
    p = np.exp(log_dense - spspec.logsumexp(log_dense))
    return lo_t, p, int(total_pts)


def verify_2d_fiber_bruteforce():
    """Verify fiber_2d_k5 against exhaustive integer enumeration on 300 random trials."""
    rng = np.random.default_rng(20261126)
    u = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    A = np.vstack([u ** 0, u ** 1, u ** 2])
    for _ in range(300):
        x = rng.poisson(1.5, size=5).astype(np.int64)
        s = A @ x
        total = int(s[0])
        bf_by_y4 = {}
        bf_pts = 0
        for y0 in range(total + 1):
            for y1 in range(total - y0 + 1):
                for y2 in range(total - y0 - y1 + 1):
                    for y3 in range(total - y0 - y1 - y2 + 1):
                        y4 = total - y0 - y1 - y2 - y3
                        if (
                            y1 + 2 * y2 + 3 * y3 + 4 * y4 == s[1]
                            and y1 + 4 * y2 + 9 * y3 + 16 * y4 == s[2]
                        ):
                            bf_pts += 1
                            w = -float(
                                spspec.gammaln(y0 + 1)
                                + spspec.gammaln(y1 + 1)
                                + spspec.gammaln(y2 + 1)
                                + spspec.gammaln(y3 + 1)
                                + spspec.gammaln(y4 + 1)
                            )
                            bf_by_y4.setdefault(y4, []).append(w)
        lo_t, p, n_pts = fiber_2d_k5(x)
        assert n_pts == bf_pts
        y4_min, y4_max = min(bf_by_y4), max(bf_by_y4)
        assert lo_t == y4_min - x[4] and lo_t + len(p) - 1 == y4_max - x[4]
        bf_log = np.full(y4_max - y4_min + 1, -np.inf)
        for y4, ws in bf_by_y4.items():
            bf_log[y4 - y4_min] = spspec.logsumexp(ws)
        bf_p = np.exp(bf_log - spspec.logsumexp(bf_log))
        assert np.allclose(p, bf_p, atol=1e-12)


def analyze_2d_k5(X):
    """Exact conditional test and sandwich-variance conditional score test for k = 5
    midpoint-augmented windows (rank-2 fibers).
    """
    X = np.asarray(X, dtype=np.int64)
    u, inverse, counts = _unique_rows(X)
    dist = np.array([1.0])
    lo_total = 0
    mean = 0.0
    var = 0.0
    score = np.zeros(len(u))
    v = np.zeros(len(u))
    n_inf = 0
    fiber_sizes = np.ones(len(u), dtype=np.int64)
    for i, (row, c) in enumerate(zip(u, counts)):
        lo, p, n_pts = fiber_2d_k5(row)
        fiber_sizes[i] = n_pts
        t = np.arange(lo, lo + len(p))
        m = float(p @ t)
        s2 = float(p @ (t - m) ** 2)
        if s2 <= 1e-15:
            continue
        mean += c * m
        var += c * s2
        n_inf += int(c)
        score[i] = -m
        v[i] = s2
        dist = _convolve(dist, _power_conv(p, int(c)))
        lo_total += int(c) * lo

    out = dict(
        informative=n_inf,
        information=float(var),
        mean_fiber_size=float(fiber_sizes[inverse].mean()),
        max_fiber_size=int(fiber_sizes.max()),
    )
    if n_inf == 0:
        out.update(p_exact=1.0, z=0.0, p_robust=1.0, z_robust=0.0)
        return out
    idx = -lo_total
    out['p_exact'] = float(min(1.0, 2.0 * min(dist[:idx + 1].sum(), dist[idx:].sum())))
    out['z'] = float(-mean / np.sqrt(var)) if var > 0 else 0.0
    U = score[inverse]
    active = v[inverse] > 0
    ss = float((U[active] ** 2).sum())
    if n_inf < 2 or ss <= 0:
        out.update(p_robust=1.0, z_robust=0.0)
    else:
        z = U[active].sum() / np.sqrt(ss * n_inf / (n_inf - 1))
        out.update(p_robust=float(min(1.0, 2.0 * spstats.t.sf(abs(z), n_inf - 1))), z_robust=float(z))
    return out


def analyze_1d_naive(X, w):
    """Sequential per-trial 1D direct convolution without deduplication, repeated squaring, or FFT."""
    X = np.asarray(X, dtype=np.int64)
    dist = np.array([1.0])
    lo_total = 0
    n_inf = 0
    for row in X:
        lo, p = fiber_pmf(row, w)
        if len(p) < 2:
            continue
        n_inf += 1
        dist = np.convolve(dist, p)
        s = dist.sum()
        if s > 0:
            dist /= s
        lo_total += lo
    if n_inf == 0:
        return dict(p_exact=1.0, informative=0)
    idx = -lo_total
    p_val = float(min(1.0, 2.0 * min(dist[:idx + 1].sum(), dist[idx:].sum())))
    return dict(p_exact=p_val, informative=n_inf)


def analyze_mcmc_k5(X, n_burn=500, n_draws=2000, thin=2, seed=42):
    """Per-fiber Markov-basis Metropolis-Hastings sampler on k = 5 rank-2 fibers."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.int64)
    u, _, counts = _unique_rows(X)
    obs_sum = int(X[:, -1].sum())
    total_draws = np.zeros(n_draws, dtype=np.int64)
    n_steps = n_burn + n_draws * thin

    max_c = int(X.sum(axis=1).max()) + 5
    lfact = spspec.gammaln(np.arange(max_c + 1) + 1.0)

    n_inf = 0
    for row, c in zip(u, counts):
        can_move = any(np.all(row + mv >= 0) for mv in MOVES_K5)
        if not can_move:
            total_draws += int(row[-1]) * int(c)
            continue
        n_inf += int(c)
        y = row.copy()
        cur_lp = -lfact[y].sum()
        move_idx = rng.integers(0, len(MOVES_K5), size=n_steps)
        unif = np.log(rng.random(size=n_steps))
        samples = np.empty(n_draws, dtype=np.int64)
        out_i = 0
        for step in range(n_steps):
            cand = y + MOVES_K5[move_idx[step]]
            if cand[0] >= 0 and cand[1] >= 0 and cand[2] >= 0 and cand[3] >= 0 and cand[4] >= 0:
                cand_lp = -lfact[cand].sum()
                if cand_lp >= cur_lp or unif[step] < (cand_lp - cur_lp):
                    y = cand
                    cur_lp = cand_lp
            if step >= n_burn and (step - n_burn) % thin == 0:
                samples[out_i] = y[4]
                out_i += 1
        if c == 1:
            total_draws += samples
        else:
            idx = rng.integers(0, n_draws, size=(int(c), n_draws))
            total_draws += samples[idx].sum(axis=0)

    p_ge = (np.sum(total_draws >= obs_sum) + 1.0) / (n_draws + 1.0)
    p_le = (np.sum(total_draws <= obs_sum) + 1.0) / (n_draws + 1.0)
    p_val = float(min(1.0, 2.0 * min(p_ge, p_le)))
    return dict(p_mcmc=p_val, informative_checked=n_inf)


def run_fiber_scaling():
    """Exact fiber cardinality and conditional Fisher information across Poisson rates."""
    OUT.mkdir(parents=True, exist_ok=True)
    rates = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    w_eq = kernel(equal_nodes(2))
    w_ch = kernel(chebyshev_nodes(2))
    w_c4 = kernel(chebyshev_nodes(4))
    n_trials = 20_000
    rows = []
    for ri, lam in enumerate(rates):
        rng = np.random.default_rng(5000 + ri)
        X_eq = rng.poisson(lam, size=(n_trials, 4))
        X_ch = rng.poisson(lam, size=(n_trials, 4))
        X_k5 = rng.poisson(lam, size=(n_trials, 5))
        X_c4 = rng.poisson(lam, size=(n_trials, 6))

        def stats_1d(X, w):
            u, inv, _ = _unique_rows(X)
            sz = np.zeros(len(u))
            vr = np.zeros(len(u))
            for i, r in enumerate(u):
                lo, p = fiber_pmf(r, w)
                sz[i] = len(p)
                if len(p) > 1:
                    t = np.arange(lo, lo + len(p))
                    m = p @ t
                    vr[i] = (p @ (t - m) ** 2) * w[-1] ** 2
            return float(sz[inv].mean()), int(sz.max()), float((vr[inv] > 0).mean()), float(vr[inv].mean())

        def stats_2d(X):
            u, inv, _ = _unique_rows(X)
            sz = np.zeros(len(u))
            vr = np.zeros(len(u))
            for i, r in enumerate(u):
                lo, p, npts = fiber_2d_k5(r)
                sz[i] = npts
                if len(p) > 1:
                    t = np.arange(lo, lo + len(p))
                    m = p @ t
                    vr[i] = float(p @ (t - m) ** 2)
            return float(sz[inv].mean()), int(sz.max()), float((vr[inv] > 1e-15).mean()), float(vr[inv].mean())

        for name, res in [
            ('equal_d2', stats_1d(X_eq, w_eq)),
            ('chebyshev_d2', stats_1d(X_ch, w_ch)),
            ('contig_k5_d2', stats_2d(X_k5)),
            ('chebyshev_d4', stats_1d(X_c4, w_c4)),
        ]:
            rows.append(dict(
                rate=lam,
                design=name,
                mean_fiber_size=res[0],
                max_fiber_size=res[1],
                informative_frac=res[2],
                expected_info=res[3],
            ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'fiber_scaling.csv', index=False)
    return df


def _sim_cell(rate, q, R, cell_seed):
    u_eq = equal_nodes(2)
    u_ch = chebyshev_nodes(2)
    u_k5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    w_eq = kernel(u_eq)
    w_ch = kernel(u_ch)
    w_int = np.array([1, -2, -1, 2], dtype=np.int64)

    V_eq = legendre.legvander(2 * u_eq - 1, 2)
    V_ch = legendre.legvander(2 * u_ch - 1, 2)
    V_k5 = legendre.legvander(2 * u_k5 - 1, 2)

    rows = []
    for rep in range(N_REPS_SIM):
        rng = np.random.default_rng([cell_seed, rep])
        beta = SHARED[None, :] + rng.normal(size=(N_TRIALS_SIM, 3)) * SIGMA[None, :]

        mu_k5 = rate * q * np.exp(beta @ V_k5.T)
        mu_k5_end = mu_k5.copy()
        mu_k5_end[:, -1] *= R
        X_k5 = rng.poisson(mu_k5_end)
        X_ch = X_k5[:, [0, 1, 3, 4]]

        mu_eq = rate * q * np.exp(beta @ V_eq.T)
        mu_eq[:, -1] *= R
        X_eq = rng.poisson(mu_eq)

        mu_int = rate * q * np.exp(beta @ V_ch.T)
        mu_int[:, 2] *= R
        X_int_raw = rng.poisson(mu_int)
        X_int = X_int_raw[:, [0, 1, 3, 2]]

        a_eq = analyze(X_eq, w_eq)
        a_ch = analyze(X_ch, w_ch)
        a_k5 = analyze_2d_k5(X_k5)
        a_int = analyze(X_int, w_int)
        rows.append(dict(
            rate=rate, q=q, R=R, rep=rep,
            eq_exact=a_eq['p_exact'], eq_robust=a_eq['p_robust'], eq_info=a_eq['information'], eq_inf=a_eq['informative'],
            ch_exact=a_ch['p_exact'], ch_robust=a_ch['p_robust'], ch_info=a_ch['information'], ch_inf=a_ch['informative'],
            k5_exact=a_k5['p_exact'], k5_robust=a_k5['p_robust'], k5_info=a_k5['information'], k5_inf=a_k5['informative'],
            int_exact=a_int['p_exact'], int_robust=a_int['p_robust'], int_info=a_int['information'], int_inf=a_int['informative'],
        ))
    return rows


def run_k5_and_interior_simulation(n_jobs=24):
    """Quadratic-drift simulation comparing k = 4 equal, k = 4 Chebyshev-Lobatto,
    k = 5 midpoint-augmented, and k = 4 interior Chebyshev-Lobatto designs.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    cells = []
    for ri, rate in enumerate([0.5, 2.0]):
        for qi, q in enumerate([1.0, 0.5, 0.2]):
            for Ri, R in enumerate([1.0, 1.25, 1.5, 2.0]):
                cells.append((rate, q, R, 70_000 + 100 * ri + 10 * qi + Ri))
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_sim_cell)(*c) for c in cells)
    df = pd.DataFrame([r for block in res for r in block])

    pcols = ['eq_exact', 'eq_robust', 'ch_exact', 'ch_robust', 'k5_exact', 'k5_robust', 'int_exact', 'int_robust']
    icols = ['eq_info', 'ch_info', 'k5_info', 'int_info', 'eq_inf', 'ch_inf', 'k5_inf', 'int_inf']
    rej = df.groupby(['rate', 'q', 'R'])[pcols].agg(lambda p: (p <= 0.05).mean()).reset_index()
    inf = df.groupby(['rate', 'q', 'R'])[icols].mean().reset_index()
    summary = rej.merge(inf, on=['rate', 'q', 'R'])
    summary.to_csv(OUT / 'k5_interior_sim_summary.csv', index=False)
    return summary


def _mouse_session_k5(spk_path):
    z = np.load(spk_path)
    anchors = z['anchors']
    unit_keys = sorted([k for k in z.files if k.startswith('unit')], key=lambda s: int(s.replace('unit', '')))
    spike_lists = [z[k] for k in unit_keys]
    span, rc, width = 1.4, -0.15, 0.1
    u_k5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    u_eq = equal_nodes(2)
    c_k5 = rc - span * (1.0 - u_k5)
    e_k5 = np.c_[c_k5 - width / 2, c_k5 + width / 2]
    c_eq = rc - span * (1.0 - u_eq)
    e_eq = np.c_[c_eq - width / 2, c_eq + width / 2]

    w_ch = kernel(chebyshev_nodes(2))
    w_eq = kernel(u_eq)
    sess = spk_path.parent.name

    rows = []
    for uid, spk in enumerate(spike_lists):
        X_k5_base = count_windows(spk, anchors, e_k5)
        X_eq_base = count_windows(spk, anchors, e_eq)
        for R, q in [(1.0, 1.0), (1.5, 1.0), (1.5, 0.5)]:
            seed = [zlib.crc32(sess.encode()), int(uid), int(R * 100), int(q * 100)]
            X_k5 = perturb(X_k5_base, R, q, np.random.default_rng(seed))
            X_ch = X_k5[:, [0, 1, 3, 4]]
            X_eq = perturb(X_eq_base, R, q, np.random.default_rng(seed))

            t0 = time.perf_counter()
            a_ch = analyze(X_ch, w_ch)
            dt_ch = time.perf_counter() - t0

            t0 = time.perf_counter()
            a_k5 = analyze_2d_k5(X_k5)
            dt_k5 = time.perf_counter() - t0

            a_eq = analyze(X_eq, w_eq)
            rows.append(dict(
                session=sess, unit=uid, R=R, q=q, n_trials=len(anchors),
                eq_exact=a_eq['p_exact'], eq_robust=a_eq['p_robust'], eq_inf=a_eq['informative'], eq_info=a_eq['information'],
                ch_exact=a_ch['p_exact'], ch_robust=a_ch['p_robust'], ch_inf=a_ch['informative'], ch_info=a_ch['information'], dt_ch=dt_ch,
                k5_exact=a_k5['p_exact'], k5_robust=a_k5['p_robust'], k5_inf=a_k5['informative'], k5_info=a_k5['information'],
                k5_fiber_mean=a_k5['mean_fiber_size'], k5_fiber_max=a_k5['max_fiber_size'], dt_k5=dt_k5,
            ))
    return rows


def run_mouse_k5_comparison(n_jobs=10):
    """Compare k = 4 equal, k = 4 Chebyshev-Lobatto, and k = 5 midpoint-augmented designs
    across all mouse cortex sessions when spike-time arrays from extract_mouse.py exist.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    spk_files = sorted((ROOT / 'results' / 'mouse').glob('*/spikes.npz'))
    if not spk_files:
        print('Skipping mouse k=5 re-extraction: spikes.npz files require extract_mouse.py (--from-raw).')
        return None
    res = Parallel(n_jobs=n_jobs)(delayed(_mouse_session_k5)(p) for p in spk_files)
    df = pd.DataFrame([r for block in res for r in block])
    df.to_parquet(OUT / 'mouse_k5_comparison.parquet', index=False)
    summary = df.groupby(['R', 'q']).agg(
        units=('unit', 'size'),
        eq_robust=('eq_robust', lambda p: (p <= 0.05).mean()),
        ch_robust=('ch_robust', lambda p: (p <= 0.05).mean()),
        k5_robust=('k5_robust', lambda p: (p <= 0.05).mean()),
        eq_exact=('eq_exact', lambda p: (p <= 0.05).mean()),
        ch_exact=('ch_exact', lambda p: (p <= 0.05).mean()),
        k5_exact=('k5_exact', lambda p: (p <= 0.05).mean()),
        eq_inf=('eq_inf', 'mean'),
        ch_inf=('ch_inf', 'mean'),
        k5_inf=('k5_inf', 'mean'),
        ch_info=('ch_info', 'mean'),
        k5_info=('k5_info', 'mean'),
        k5_fiber_mean=('k5_fiber_mean', 'mean'),
        k5_fiber_max=('k5_fiber_max', 'max'),
        total_cpu_s_ch=('dt_ch', 'sum'),
        total_cpu_s_k5=('dt_k5', 'sum'),
    ).reset_index()
    summary.to_csv(OUT / 'mouse_k5_summary.csv', index=False)
    return summary


def _time_glmm_r(datasets_list):
    """Time glmmTMB in R on a list of (n, rate, rep, X_eq) count matrices."""
    rscript = os.environ.get('RSCRIPT') or shutil.which('Rscript')
    if not rscript or not Path(rscript).exists():
        print('Rscript not found; skipping glmmTMB timing.')
        return {}
    u_eq = equal_nodes(2)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        records = []
        for idx, (n, _, _, X) in enumerate(datasets_list):
            t_idx = np.repeat(np.arange(n), 4)
            u_col = np.tile(u_eq, n)
            resp_col = np.tile([0, 0, 0, 1], n)
            records.append(pd.DataFrame(dict(id=idx, trial=t_idx, u=u_col, resp=resp_col, y=X.reshape(-1))))
        inp = td / 'glmm_bench.csv'
        out = td / 'glmm_times.csv'
        pd.concat(records, ignore_index=True).to_csv(inp, index=False)

        r_code = r"""
if (nzchar(Sys.getenv('R_LIB'))) .libPaths(c(Sys.getenv('R_LIB'), .libPaths()))
suppressPackageStartupMessages({library(glmmTMB); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
d <- fread(args[1])
d[, u2 := u^2]
res <- list()
for (s in split(d, by = 'id')) {
  t0 <- proc.time()[['elapsed']]
  status <- 'ok'
  fit <- tryCatch(suppressWarnings(glmmTMB(y ~ u + u2 + resp + diag(1 + u + u2 | trial),
                                          family = poisson, data = s)),
                  error = function(e) NULL)
  if (is.null(fit)) { status <- 'fit_error' } else if (!isTRUE(fit$sdr$pdHess)) { status <- 'non_pd_hessian' }
  dt <- proc.time()[['elapsed']] - t0
  res[[length(res) + 1]] <- data.table(id = s$id[1], elapsed_s = dt, status = status)
}
fwrite(rbindlist(res), args[2])
"""
        r_file = td / 'bench_glmm.R'
        r_file.write_text(r_code, encoding='utf-8')
        subprocess.run([rscript, str(r_file), str(inp), str(out)], check=True)
        tdf = pd.read_csv(out)
        times = {}
        for idx, (n, lam, _, _) in enumerate(datasets_list):
            row = tdf[tdf.id == idx].iloc[0]
            times.setdefault((n, lam), []).append((float(row.elapsed_s) * 1000.0, str(row.status)))
        return times


def run_runtime_benchmark():
    """Single-core per-unit runtime benchmark and full-corpus timing."""
    OUT.mkdir(parents=True, exist_ok=True)
    w_c2 = kernel(chebyshev_nodes(2))
    w_c4 = kernel(chebyshev_nodes(4))
    u_eq = equal_nodes(2)
    u_k5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    u_c4 = chebyshev_nodes(4)
    V_k5 = legendre.legvander(2 * u_k5 - 1, 2)
    V_eq = legendre.legvander(2 * u_eq - 1, 2)
    V_c4 = legendre.legvander(2 * u_c4 - 1, 2)

    configs = [
        (100, 0.5), (100, 2.0), (100, 10.0),
        (500, 0.5), (500, 2.0), (500, 10.0),
        (2000, 0.5), (2000, 2.0), (2000, 10.0),
    ]
    n_reps_py = 15
    n_reps_mcmc = 5
    n_reps_glmm = 3

    glmm_jobs = []
    bench_rows = []
    mcmc_acc_rows = []

    for ci, (n, lam) in enumerate(configs):
        rng = np.random.default_rng(90_000 + ci)
        t_c2, t_c4, t_naive, t_k5, t_glm, t_mcmc = [], [], [], [], [], []
        for rep in range(n_reps_py):
            beta = SHARED[None, :] + rng.normal(size=(n, 3)) * SIGMA[None, :]
            X_k5 = rng.poisson(lam * np.exp(beta @ V_k5.T))
            X_c2 = X_k5[:, [0, 1, 3, 4]]
            X_eq = rng.poisson(lam * np.exp(beta @ V_eq.T))
            X_c4 = rng.poisson(lam * np.exp(beta @ V_c4.T))

            if rep < n_reps_glmm:
                glmm_jobs.append((n, lam, rep, X_eq))

            t0 = time.perf_counter(); analyze(X_c2, w_c2); t_c2.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); analyze(X_c4, w_c4); t_c4.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); analyze_1d_naive(X_c2, w_c2); t_naive.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); r_k5 = analyze_2d_k5(X_k5); t_k5.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); pooled_glm_test(X_eq, u_eq); t_glm.append((time.perf_counter() - t0) * 1000.0)

            if rep < n_reps_mcmc:
                t0 = time.perf_counter()
                r_mc = analyze_mcmc_k5(X_k5, n_burn=500, n_draws=2000, thin=2, seed=1000 * ci + rep)
                t_mcmc.append((time.perf_counter() - t0) * 1000.0)
                mcmc_acc_rows.append(dict(
                    n=n, rate=lam, rep=rep,
                    p_exact_k5=r_k5['p_exact'], p_mcmc_k5=r_mc['p_mcmc'],
                    abs_err=abs(r_k5['p_exact'] - r_mc['p_mcmc']),
                ))

        for meth, vals in [
            ('chebwin_d2_1d', t_c2),
            ('chebwin_d4_1d', t_c4),
            ('naive_d2_1d', t_naive),
            ('exact_k5_2d', t_k5),
            ('mcmc_k5_2d', t_mcmc),
            ('pooled_glm', t_glm),
        ]:
            bench_rows.append(dict(
                n_trials=n, rate=lam, method=meth,
                median_ms=float(np.median(vals)),
                mean_ms=float(np.mean(vals)),
                iqr_ms=float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                n_reps=len(vals),
            ))

    glmm_times = _time_glmm_r(glmm_jobs)
    for (n, lam), items in glmm_times.items():
        vals = [x[0] for x in items]
        bench_rows.append(dict(
            n_trials=n, rate=lam, method='glmmTMB',
            median_ms=float(np.median(vals)),
            mean_ms=float(np.mean(vals)),
            iqr_ms=float(np.percentile(vals, 75) - np.percentile(vals, 25)),
            n_reps=len(vals),
        ))

    bdf = pd.DataFrame(bench_rows)
    bdf.to_csv(OUT / 'runtime_benchmark.csv', index=False)
    mdf = pd.DataFrame(mcmc_acc_rows)
    mdf.to_csv(OUT / 'mcmc_accuracy.csv', index=False)

    corpus = {}
    for ds_name in ['allen', 'mouse']:
        files = sorted((ROOT / 'results' / ds_name).glob('*/counts.npz'))
        t0 = time.perf_counter()
        n_units = 0
        n_trials_total = 0
        for f in files:
            X_all = np.load(f)['placebo__chebyshev_d2']
            for u_i in range(X_all.shape[0]):
                analyze(X_all[u_i], w_c2)
            n_units += int(X_all.shape[0])
            n_trials_total += int(X_all.shape[0] * X_all.shape[1])
        dt = time.perf_counter() - t0
        if n_units > 0:
            corpus[ds_name] = dict(
                units=n_units,
                unit_trials=n_trials_total,
                single_core_s=dt,
                ms_per_unit=1000.0 * dt / n_units,
            )

    meta = dict(
        platform=platform.platform(),
        processor=platform.processor(),
        python=platform.python_version(),
        corpus_single_core=corpus,
        mcmc_median_abs_err=float(mdf['abs_err'].median()),
        mcmc_max_abs_err=float(mdf['abs_err'].max()),
        mcmc_rmse=float(np.sqrt(np.mean(mdf['abs_err'] ** 2))),
    )
    (OUT / 'benchmark_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return bdf, meta


if __name__ == '__main__':
    verify_2d_fiber_bruteforce()
    run_fiber_scaling()
    run_k5_and_interior_simulation()
    run_mouse_k5_comparison()
    run_runtime_benchmark()
