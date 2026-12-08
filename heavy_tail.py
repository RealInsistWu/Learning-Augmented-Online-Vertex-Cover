#!/usr/bin/env python3
"""Paired weight-distribution experiment using the released online algorithms.

The original experiment files are never overwritten. Each completed instance is
cached atomically, so an interrupted bounded run can resume without dropping
instances that are difficult to solve. Uncertified offline solutions stop the run.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import math
import platform
from pathlib import Path
import signal
import time
import warnings
from typing import Optional, Sequence

import networkx
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

import main as baseline

DISTRIBUTIONS = ('uniform', 'pareto_1.5', 'pareto_2.5')
RAW_COLUMNS = ('model', 'distribution', 'trial', 'replacement_rate', 'algorithm',
               'lambda', 'cost', 'opt_cost', 'advice_cost', 'competitive_ratio',
               'advice_ratio', 'advice_opt_ratio')


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sample_weights(quantiles: np.ndarray, distribution: str) -> np.ndarray:
    """Inverse-CDF samples; all three distributions have population mean 1/2."""
    quantiles = np.asarray(quantiles, dtype=float)
    if np.any(quantiles < 0) or np.any(quantiles >= 1):
        raise ValueError('quantiles must lie in [0, 1)')
    if distribution == 'uniform':
        return np.maximum(quantiles, np.finfo(float).eps)
    if distribution not in DISTRIBUTIONS:
        raise ValueError('unknown weight distribution: ' + distribution)
    shape = float(distribution.split('_')[1])
    scale = (shape - 1) / (2 * shape)
    return scale * np.power(1 - quantiles, -1 / shape)


def paired_instance(model: str, n_each: int, p: float, trial: int, seed: int,
                    distribution: str) -> baseline.Instance:
    inst = baseline.er_instance(model, n_each, p,
                                baseline.rng(seed, 'heavy-tail-graph', model, p, trial),
                                0, 1, True)
    quantiles = baseline.rng(seed, 'heavy-tail-weights', model, p, trial).random(inst.n)
    return replace(inst, w=sample_weights(quantiles, distribution))


def certified_optimum(inst: baseline.Instance, model: str,
                      time_limit: Optional[float] = None) -> tuple:
    start = time.monotonic()
    if model == 'bipartite':
        cost, cover = baseline.opt_bipartite(inst)
        details = {'solver': 'minimum_cut', 'status': 0, 'relative_gap': 0.0,
                   'dual_bound': cost, 'nodes': 0}
    else:
        m = len(inst.edges)
        if not m:
            cost, cover = 0.0, np.zeros(inst.n, dtype=np.int8)
            details = {'solver': 'HiGHS', 'status': 0, 'relative_gap': 0.0,
                       'dual_bound': 0.0, 'nodes': 0}
        else:
            row = np.repeat(np.arange(m), 2)
            col = np.fromiter((z for edge in inst.edges for z in edge), dtype=int, count=2*m)
            matrix = coo_matrix((np.ones(2*m), (row, col)), shape=(m, inst.n)).tocsr()
            options = {'mip_rel_gap': 0.0, 'threads': 1}
            if time_limit is not None:
                options['time_limit'] = time_limit
            with warnings.catch_warnings():
                # SciPy forwards this backend option to HiGHS. One solver
                # thread per process prevents oversubscription in paired runs.
                warnings.filterwarnings('ignore', message='Unrecognized options detected.*threads')
                solution = milp(c=inst.w.astype(float), integrality=np.ones(inst.n),
                                bounds=Bounds(np.zeros(inst.n), np.ones(inst.n)),
                                constraints=LinearConstraint(matrix, np.ones(m), np.full(m, np.inf)),
                                options=options)
            gap = getattr(solution, 'mip_gap', None)
            if not solution.success or solution.x is None or gap is None or gap > 1e-10:
                raise RuntimeError('Offline optimum not certified; no instance is discarded: '
                                   f'{solution.message}; relative gap={gap}')
            cover = (np.asarray(solution.x) >= .5).astype(np.int8)
            cost = baseline.cover_cost(inst.w, cover)
            details = {'solver': 'HiGHS', 'status': int(solution.status),
                       'relative_gap': float(gap), 'dual_bound': float(solution.mip_dual_bound),
                       'nodes': int(solution.mip_node_count)}
    if any(cover[u] + cover[v] < 1 for u, v in inst.edges):
        raise RuntimeError('Offline solver returned an infeasible cover')
    details['solver_seconds'] = time.monotonic() - start
    details['opt_cost'] = float(cost)
    details['optimal_cover'] = ''.join(map(str, np.asarray(cover, dtype=np.int8)))
    return float(cost), cover, details


def run_instance(inst: baseline.Instance, model: str, distribution: str, trial: int,
                 seed: int, rates: Sequence[float], lambdas: Sequence[float],
                 time_limit: Optional[float]) -> dict:
    optimum, optimal_cover, certificate = certified_optimum(inst, model, time_limit)
    bases = [('Primal-Dual', baseline.primal_dual(inst))]
    if model == 'bipartite':
        bases.insert(0, ('GreedyAllocation', baseline.greedy_allocation(
            inst, baseline.rng(seed, 'heavy-tail-greedy', model, trial))))
    rows = []
    for rate in rates:
        # Distribution is omitted from all randomness keys for paired comparisons.
        advice = baseline.make_advice(optimal_cover, inst.order, rate,
                                     baseline.rng(seed, 'heavy-tail-advice', model, trial, rate))
        advice_cover = baseline.advice_induced_cover(inst, advice)
        if any(not advice_cover[u] and not advice_cover[v] for u, v in inst.edges):
            raise RuntimeError('Advice-induced cover is infeasible')
        advice_cost = baseline.cover_cost(inst.w, advice_cover)
        costs = [(name, None, cost) for name, cost in bases]
        # This is exactly the paper's advice-induced cover, including isolated
        # vertices recommended by bit 1; do not omit those vertices from ADVICE.
        costs.append(('Blind-Following', None, advice_cost))
        for lam in lambdas:
            if model == 'bipartite':
                cost = baseline.bipartite_la(inst, advice, lam,
                    baseline.rng(seed, 'heavy-tail-la', model, trial, rate, lam))
            else:
                cost = baseline.general_la(inst, advice, lam)
                bound = min((1+1/lam)*optimum, (1+lam)*advice_cost)
                if cost > bound + 1e-8 * max(1.0, bound):
                    raise RuntimeError('General-graph LA cost exceeds its deterministic guarantee')
            costs.append((f'LA(lambda={lam:g})', lam, cost))
            costs.append((f'PDLA(lambda={lam:g})', lam, baseline.set_cover_pdla(
                inst, advice, lam,
                baseline.rng(seed, 'heavy-tail-pdla', model, trial, rate, lam))))
        for algorithm, lam, cost in costs:
            if not math.isfinite(cost) or cost < optimum - 1e-8 * max(1.0, optimum):
                raise RuntimeError(f'Invalid online cost relative to certified OPT: '
                                   f'{model}, {distribution}, trial={trial}, rate={rate}, '
                                   f'{algorithm}, cost={cost}, OPT={optimum}')
            rows.append({'model': model, 'distribution': distribution, 'trial': trial,
                         'replacement_rate': rate, 'algorithm': algorithm, 'lambda': lam,
                         'cost': cost, 'opt_cost': optimum, 'advice_cost': advice_cost,
                         'competitive_ratio': baseline.ratio(cost, optimum),
                         'advice_ratio': baseline.ratio(cost, advice_cost),
                         'advice_opt_ratio': baseline.ratio(advice_cost, optimum)})
    edges = np.asarray(inst.edges, dtype=np.int64)
    certificate.update({'model': model, 'distribution': distribution, 'trial': trial,
                        'vertices': inst.n, 'edges': len(inst.edges),
                        'graph_sha256': digest(edges.tobytes() + np.asarray(inst.order, dtype=np.int64).tobytes()),
                        'weights_sha256': digest(np.asarray(inst.w, dtype=np.float64).tobytes()),
                        'weight_min': float(inst.w.min()), 'weight_max': float(inst.w.max()),
                        'weight_mean': float(inst.w.mean()),
                        'weight_max_to_median': float(inst.w.max()/np.median(inst.w))})
    return {'certificate': certificate, 'rows': rows}


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data['log10_ratio'] = np.log10(data['competitive_ratio'])
    keys = ['model', 'distribution', 'replacement_rate', 'algorithm', 'lambda']
    grouped = data.groupby(keys, dropna=False)
    return grouped.agg(mean=('log10_ratio', 'mean'), std=('log10_ratio', 'std'),
                       count=('log10_ratio', 'count'), mean_ratio=('competitive_ratio', 'mean'),
                       max_ratio=('competitive_ratio', 'max'), mean_advice_ratio=('advice_ratio', 'mean'),
                       max_advice_ratio=('advice_ratio', 'max')).reset_index()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--n', type=int, default=500, help='vertices per side, as in main.py')
    parser.add_argument('--p', type=float, default=.1)
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--models', default='bipartite,general')
    parser.add_argument('--replacement-rates', type=baseline.floats, default=baseline.floats('0,.05,.1,.25,.5,.75,1'))
    parser.add_argument('--lambdas', type=baseline.floats, default=baseline.floats('.25,.5,.75'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mip-time-limit', type=float, default=None,
                        help='optional per-solve limit in seconds; default: no limit')
    parser.add_argument('--max-seconds', type=float, default=7200)
    parser.add_argument('--out-dir', type=Path, default=Path('results/heavy_tail'))
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args(argv)
    args.models = args.models.split(',')
    if args.n < 1 or args.trials < 1 or not 0 < args.p <= 1:
        parser.error('n/trials must be positive and p must be in (0, 1]')
    if not args.models or not set(args.models) <= {'bipartite', 'general'}:
        parser.error('models must be bipartite and/or general')
    if any(not 0 <= value <= 1 for value in args.replacement_rates):
        parser.error('replacement rates must lie in [0, 1]')
    if any(not 0 < value < 1 for value in args.lambdas):
        parser.error('lambda values must lie in (0, 1)')
    if args.max_seconds <= 0 or (args.mip_time_limit is not None and args.mip_time_limit <= 0):
        parser.error('runtime limits must be positive')
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.plot_only:
        from plot_heavy_tail import make_plots
        make_plots(args.out_dir)
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key not in ('out_dir', 'plot_only', 'max_seconds')}
    config['distributions'] = list(DISTRIBUTIONS)
    config['baseline_main_sha256'] = digest(Path(baseline.__file__).read_bytes())
    config['experiment_code_sha256'] = digest(Path(__file__).read_bytes())
    config['protocol'] = 'paired-weights-v1'
    config_hash = digest(json.dumps(config, sort_keys=True).encode())
    config['config_sha256'] = config_hash
    config_path = args.out_dir / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError('Output directory contains a different experiment configuration')
    config_path.write_text(json.dumps(config, indent=2))
    environment = {'python': platform.python_version(), 'system': platform.system(),
                   'system_release': platform.release(), 'architecture': platform.machine(),
                   'numpy': np.__version__, 'scipy': scipy.__version__,
                   'pandas': pd.__version__, 'networkx': networkx.__version__}
    (args.out_dir / 'environment.json').write_text(json.dumps(environment, indent=2))
    cache = args.out_dir / 'cache'
    cache.mkdir(exist_ok=True)
    start = time.monotonic()

    def timeout_handler(signum, frame):
        raise TimeoutError('Experiment wall-time budget exceeded; rerun to resume completed instances')

    has_alarm = hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer')
    previous_handler = signal.signal(signal.SIGALRM, timeout_handler) if has_alarm else None
    if has_alarm:
        signal.setitimer(signal.ITIMER_REAL, args.max_seconds)
    certificates, rows = [], []
    try:
        for model in args.models:
            for trial in range(args.trials):
                for distribution in DISTRIBUTIONS:
                    if time.monotonic()-start >= args.max_seconds:
                        raise TimeoutError('Experiment wall-time budget exceeded; rerun to resume')
                    path = cache / f'{model}-{trial:04d}-{distribution}.json.gz'
                    if path.exists():
                        with gzip.open(path, 'rt') as stream:
                            record = json.load(stream)
                        if record['config_sha256'] != config_hash:
                            raise RuntimeError('Cache configuration does not match this run')
                    else:
                        inst = paired_instance(model, args.n, args.p, trial, args.seed, distribution)
                        record = run_instance(inst, model, distribution, trial, args.seed,
                                              args.replacement_rates, args.lambdas, args.mip_time_limit)
                        record['config_sha256'] = config_hash
                        temporary = path.with_suffix('.tmp')
                        with gzip.open(temporary, 'wt') as stream:
                            json.dump(record, stream)
                        temporary.replace(path)
                    certificates.append(record['certificate'])
                    rows.extend(record['rows'])
                print(f'{model}: {trial+1}/{args.trials} trials complete; '
                      f'{time.monotonic()-start:.1f}s elapsed', flush=True)
        raw = pd.DataFrame(rows, columns=RAW_COLUMNS)
        raw.to_csv(args.out_dir / 'raw_results.csv', index=False)
        summarize(raw).to_csv(args.out_dir / 'summary_results.csv', index=False)
        pd.DataFrame(certificates).to_csv(args.out_dir / 'instances.csv', index=False)
        expected = 3 * args.trials * len(args.replacement_rates) * sum(
            (3 if model == 'bipartite' else 2) + 2*len(args.lambdas) for model in args.models)
        assert len(raw) == expected
        (args.out_dir / 'run_summary.json').write_text(json.dumps({
            'instances': len(certificates), 'raw_rows': len(raw), 'elapsed_seconds': time.monotonic()-start,
            'all_optima_certified': True, 'instances_discarded': 0,
            'config_sha256': config_hash,
        }, indent=2))
        print(f'Completed {len(certificates)} certified instances and {len(raw)} algorithm records.', flush=True)
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
