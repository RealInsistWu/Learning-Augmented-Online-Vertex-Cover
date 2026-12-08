#!/usr/bin/env python3
"""Repeat the published protocol, changing only the vertex-weight distribution.

Uniform costs are reused verbatim from the original release after independently
recomputing every offline optimum. Pareto runs call the same online algorithms
with the same graph, partition, arrival order, advice masks and algorithm seeds.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import signal
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy

import main as baseline
import heavy_tail as weights

DISTRIBUTIONS = weights.DISTRIBUTIONS
_STATE = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_pid(path, command, pid=None):
    if path:
        with Path(path).open('a') as stream:
            stream.write(json.dumps({'pid': os.getpid() if pid is None else pid, 'command': command})+'\n')


def initialize(config, out_dir, data_dir, source_csv, pid_log):
    log_pid(pid_log, 'bounded matched-weight worker')
    raw = pd.read_csv(source_csv)
    lookup = {}
    for keys, data in raw.groupby(['group', 'dataset', 'p', 'trial'], dropna=False):
        group, dataset, probability, trial = keys
        lookup[(group, dataset, None if pd.isna(probability) else float(probability), int(trial))] = data
    _STATE.update(config=config, out_dir=Path(out_dir), data_dir=Path(data_dir),
                  uniform=lookup, snapshots={})


def configuration_jobs(config):
    jobs = []
    for model in ['bipartite', 'general']:
        group = 'group1_er_bipartite' if model == 'bipartite' else 'group2_er_general'
        for probability in config['er_ps']:
            for trial in range(config['synthetic_trials']):
                jobs.append((group, model, 'synthetic', probability, trial))
        group = 'group3_real_bipartite' if model == 'bipartite' else 'group4_real_general'
        for dataset in config['snapshots']:
            for trial in range(config['real_trials']):
                jobs.append((group, model, dataset, None, trial))
    # Interleave models and data sources rather than leaving all real cases last.
    return sorted(jobs, key=lambda item: (item[-1], item[0], item[2], item[3] or 0))


def cache_name(job):
    group, model, dataset, probability, trial = job
    return f'{group}-{dataset}-{probability}-{trial:04d}.json.gz'


def matched_instance(job):
    group, model, dataset, probability, trial = job
    config = _STATE['config']
    if dataset == 'synthetic':
        return baseline.er_instance(model, config['n'], probability,
            baseline.rng(config['seed'], group, probability, trial, 'inst'), 0, 1, True)
    if dataset not in _STATE['snapshots']:
        _STATE['snapshots'][dataset] = baseline.read_snap(_STATE['data_dir']/dataset)
    n, edges = _STATE['snapshots'][dataset]
    return baseline.real_instance(n, edges, model,
        baseline.rng(config['seed'], group, dataset, trial, 'inst'), 0, 1, True)


def process_job(job):
    signal.alarm(1800)
    config = _STATE['config']
    target = _STATE['out_dir']/'cache'/cache_name(job)
    if target.exists():
        with gzip.open(target, 'rt') as stream:
            result = json.load(stream)
        if result['config_sha256'] != config['config_sha256']:
            raise RuntimeError('Cached instance configuration mismatch')
        signal.alarm(0)
        return cache_name(job)
    start = time.monotonic()
    group, model, dataset, probability, trial = job
    original = matched_instance(job)
    graph_hash = weights.digest(np.asarray(original.edges, dtype=np.int64).tobytes()
        + np.asarray(original.order, dtype=np.int64).tobytes())
    args = SimpleNamespace(seed=config['seed'], replacement_rates=config['replacement_rates'],
                           lambdas=config['lambdas'])
    records = []
    for distribution in config['distributions']:
        inst = replace(original, w=weights.sample_weights(original.w, distribution))
        optimum, cover, certificate = weights.certified_optimum(inst, model, config['mip_time_limit'])
        p_value = np.nan if probability is None else probability
        if distribution == 'uniform':
            data = _STATE['uniform'][(group, dataset, probability, trial)]
            if not np.allclose(data.opt_cost, optimum, rtol=1e-10, atol=1e-8):
                raise RuntimeError(f'Original uniform OPT does not reproduce: {job}')
            rows = data.to_dict('records')
        else:
            rows = []
            baseline.add_rows(rows, inst, optimum, cover, model, group,
                              dataset, p_value, trial, args)
        advice_costs = {}
        for rate in config['replacement_rates']:
            advice = baseline.make_advice(cover, inst.order, rate,
                baseline.rng(config['seed'], group, dataset, p_value, trial, rate, 'advice'))
            advice_costs[rate] = baseline.cover_cost(inst.w, baseline.advice_induced_cover(inst, advice))
            if distribution == 'uniform':
                recorded = data[(data.algorithm == 'Blind-Following') & np.isclose(data.replacement_rate, rate)]
                actual = baseline.blind_following(inst, advice)
                if len(recorded) != 1 or not np.isclose(recorded.cost.iloc[0], actual, rtol=1e-10, atol=1e-8):
                    raise RuntimeError(f'Original advice/RNG sequence does not reproduce: {job}/{rate}')
        for row in rows:
            advice_cost = advice_costs[min(advice_costs, key=lambda rate: abs(rate-row['replacement_rate']))]
            if not np.isfinite(row['cost']) or row['cost'] < optimum-1e-8*max(1., optimum):
                raise RuntimeError(f'Cost below certified OPT: {job}/{distribution}/{row["algorithm"]}')
            if model == 'general' and row['algorithm'].startswith('LA('):
                lam = row['lambda']
                bound = min((1+1/lam)*optimum, (1+lam)*advice_cost)
                if row['cost'] > bound+1e-8*max(1., bound):
                    raise RuntimeError('General-graph LA deterministic bound violated')
            row.update(distribution=distribution, advice_cost=advice_cost,
                       advice_ratio=baseline.ratio(row['cost'], advice_cost),
                       advice_opt_ratio=baseline.ratio(advice_cost, optimum))
        certificate.update(group=group, model=model, dataset=dataset, p=probability, trial=trial,
            distribution=distribution, vertices=inst.n, edges=len(inst.edges),
            graph_sha256=graph_hash, weights_sha256=weights.digest(inst.w.tobytes()),
            weight_mean=float(inst.w.mean()), weight_max=float(inst.w.max()),
            cost_source='original_uniform_release' if distribution == 'uniform' else 'matched_rerun')
        records.append({'certificate': certificate, 'rows': rows})
    result = {'config_sha256': config['config_sha256'], 'records': records,
              'seconds': time.monotonic()-start}
    temporary = target.with_suffix(f'.{os.getpid()}.tmp')
    with gzip.open(temporary, 'wt') as stream:
        json.dump(result, stream)
    temporary.replace(target)
    signal.alarm(0)
    return cache_name(job)


def aggregate(config, out_dir, jobs):
    rows = {name: [] for name in DISTRIBUTIONS}
    certificates = {name: [] for name in DISTRIBUTIONS}
    for job in jobs:
        with gzip.open(out_dir/'cache'/cache_name(job), 'rt') as stream:
            result = json.load(stream)
        assert result['config_sha256'] == config['config_sha256']
        for record in result['records']:
            distribution = record['certificate']['distribution']
            certificates[distribution].append(record['certificate'])
            rows[distribution].extend(record['rows'])
    reports = {}
    for distribution in DISTRIBUTIONS:
        folder = out_dir/distribution
        folder.mkdir(exist_ok=True)
        raw = pd.DataFrame(rows[distribution])
        raw.to_csv(folder/'raw_results.csv.gz', index=False, compression='gzip')
        summary = baseline.summarize(raw, 'sd')
        summary.to_csv(folder/'summary_results.csv', index=False)
        pd.DataFrame(certificates[distribution]).to_csv(folder/'instances.csv.gz', index=False, compression='gzip')
        reports[distribution] = {'instances': len(certificates[distribution]), 'algorithm_records': len(raw),
            'summary_rows': len(summary), 'summary_counts': sorted(map(int, summary['count'].unique())),
            'raw_csv_gz_sha256': sha(folder/'raw_results.csv.gz')}
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=500, help='vertices per side')
    parser.add_argument('--er-ps', type=baseline.floats, default=[.1,.2,.5])
    parser.add_argument('--synthetic-trials', type=int, default=100)
    parser.add_argument('--real-trials', type=int, default=100)
    parser.add_argument('--replacement-rates', type=baseline.floats, default=baseline.DEFAULT_REPLACEMENT_RATES)
    parser.add_argument('--lambdas', type=baseline.floats, default=baseline.DEFAULT_LAMBDAS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--snapshots', default=','.join(baseline.OREGON_FILES))
    parser.add_argument('--data-dir', type=Path, default=Path('data/oregon1'))
    parser.add_argument('--source-csv', type=Path, default=Path('results/raw_results.csv'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/heavy_tail_parallel'))
    parser.add_argument('--mip-time-limit', type=float, default=None,
                        help='optional per-solve limit in seconds; default: no limit')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-seconds', type=float, default=10800)
    parser.add_argument('--pid-log', type=Path)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args(argv)
    log_pid(args.pid_log, 'matched full-protocol weight experiment')
    if args.plot_only:
        from plot_heavy_tail import make_plots
        make_plots(args.out_dir)
        return 0
    if args.n < 1 or args.synthetic_trials < 0 or args.real_trials < 0 or args.workers < 1 or args.max_seconds <= 0:
        parser.error('invalid size, trial count, worker count or time budget')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/'cache').mkdir(exist_ok=True)
    config = {key:value for key,value in vars(args).items() if key not in
        ('out_dir','data_dir','source_csv','workers','max_seconds','pid_log','plot_only')}
    config.update(protocol='published-uniform-paired-weights-v2', distributions=list(DISTRIBUTIONS),
        snapshots=args.snapshots.split(','), source_csv_sha256=sha(args.source_csv),
        baseline_code_sha256=sha(baseline.__file__), weight_helpers_sha256=sha(weights.__file__),
        experiment_code_sha256=sha(__file__),
        snapshot_sha256={name:sha(args.data_dir/name) for name in args.snapshots.split(',')})
    config['config_sha256'] = weights.digest(json.dumps(config, sort_keys=True).encode())
    path = args.out_dir/'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise RuntimeError('Output directory contains a different matched experiment')
    path.write_text(json.dumps(config, indent=2))
    (args.out_dir/'environment.json').write_text(json.dumps({'python':platform.python_version(),
        'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,
        'pandas':pd.__version__,'workers':args.workers,'HiGHS_threads_per_worker':1},indent=2))
    jobs = configuration_jobs(config)
    start = time.monotonic()
    pool = mp.get_context('spawn').Pool(args.workers, initializer=initialize,
        initargs=(config,args.out_dir,args.data_dir,args.source_csv,args.pid_log))
    for process in pool._pool:
        log_pid(args.pid_log, 'foreground matched-weight worker', process.pid)
    from multiprocessing import resource_tracker
    if resource_tracker._resource_tracker._pid:
        log_pid(args.pid_log, 'multiprocessing resource tracker', resource_tracker._resource_tracker._pid)
    def terminate_requested(signum, frame):
        raise TimeoutError('Matched experiment terminated; preserve completed caches')
    previous_handler = signal.signal(signal.SIGTERM, terminate_requested)
    try:
        iterator = pool.imap_unordered(process_job, jobs, chunksize=1)
        for index in range(len(jobs)):
            name = iterator.next(timeout=max(.01,args.max_seconds-(time.monotonic()-start)))
            if (index+1)%20 == 0 or index+1 == len(jobs):
                print(f'{index+1}/{len(jobs)} matched graph trials complete; '
                      f'{time.monotonic()-start:.1f}s; latest={name}', flush=True)
        pool.close()
        pool.join()
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    reports = aggregate(config, args.out_dir, jobs)
    (args.out_dir/'run_summary.json').write_text(json.dumps({'by_distribution':reports,
        'instances':sum(item['instances'] for item in reports.values()),
        'algorithm_records':sum(item['algorithm_records'] for item in reports.values()),
        'elapsed_seconds':time.monotonic()-start,'instances_discarded':0,
        'all_optima_certified':True,'config_sha256':config['config_sha256']},indent=2))
    print(json.dumps(reports,indent=2),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
