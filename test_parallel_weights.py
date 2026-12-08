"""Checks for exact protocol matching and the accelerated equivalent updates."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import main as baseline
import heavy_tail as weights
import heavy_tail_parallel as experiment


class ParallelWeightTests(unittest.TestCase):
    def test_water_level_matches_independent_bisection(self):
        random = np.random.default_rng(1957)
        for _ in range(1500):
            size = int(random.integers(1,100))
            w = 10**random.uniform(-4,4,size)
            levels = random.choice([0,.1,.4,.8,1],size)
            wv = float(10**random.uniform(-4,4));c = float(random.uniform(.01,5))
            def feasible(y):
                return np.sum(w*np.maximum(y-levels,0))-wv*(y+c) <= 1e-12
            if feasible(1):
                expected = 1.
            else:
                lo,hi = 0.,1.
                for _ in range(60):
                    middle = (lo+hi)/2
                    if feasible(middle):lo=middle
                    else:hi=middle
                expected = lo
            actual = baseline.feasible_level(tuple(range(size)),levels,w,wv,c)
            self.assertAlmostEqual(actual,expected,places=9)

    def test_original_uniform_costs_match_all_four_groups(self):
        root = Path(__file__).resolve().parent
        raw = pd.read_csv(root/'results/raw_results.csv')
        dataset = baseline.OREGON_FILES[0]
        n,edges = baseline.read_snap(root/'data/oregon1'/dataset)
        args = SimpleNamespace(seed=42,replacement_rates=baseline.DEFAULT_REPLACEMENT_RATES,
                               lambdas=baseline.DEFAULT_LAMBDAS)
        for model in ['bipartite','general']:
            for real in [False,True]:
                group = (f'group{3 if model=="bipartite" else 4}_real_{model}' if real else
                         f'group{1 if model=="bipartite" else 2}_er_{model}')
                name = dataset if real else 'synthetic';p = np.nan if real else .1
                inst = (baseline.real_instance(n,edges,model,baseline.rng(42,group,name,0,'inst'),0,1,True)
                        if real else baseline.er_instance(model,500,p,baseline.rng(42,group,p,0,'inst'),0,1,True))
                optimum,cover,_ = weights.certified_optimum(inst,model,30)
                rows=[];baseline.add_rows(rows,inst,optimum,cover,model,group,name,p,0,args)
                previous = raw[(raw.group==group)&(raw.dataset==name)&(raw.trial==0)]
                if not real:previous=previous[np.isclose(previous.p,p)]
                for row in rows:
                    match=previous[(previous.algorithm==row['algorithm']) & np.isclose(previous.replacement_rate,row['replacement_rate'])].iloc[0]
                    self.assertAlmostEqual(row['cost'],match.cost,places=8)

    def test_matched_real_and_synthetic_smoke_and_resume(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';data.mkdir()
            snapshot='tiny.txt';(data/snapshot).write_text('0 1\n0 2\n1 3\n2 4\n3 5\n4 5\n')
            configuration={'n':4,'er_ps':[.4],'synthetic_trials':2,'real_trials':2,
                           'snapshots':[snapshot],'seed':42}
            jobs=experiment.configuration_jobs(configuration)
            args=SimpleNamespace(seed=42,replacement_rates=baseline.floats('0,.5,1'),lambdas=[.5])
            experiment._STATE.update(config=configuration,data_dir=data,snapshots={})
            rows=[]
            for job in jobs:
                group,model,name,p,trial=job
                inst=experiment.matched_instance(job)
                optimum,cover,_=weights.certified_optimum(inst,model,10)
                baseline.add_rows(rows,inst,optimum,cover,model,group,name,np.nan if p is None else p,trial,args)
            source=root/'uniform.csv';pd.DataFrame(rows).to_csv(source,index=False)
            output=root/'output'
            command=['--n','4','--er-ps','.4','--synthetic-trials','2','--real-trials','2',
                     '--snapshots',snapshot,'--data-dir',str(data),'--source-csv',str(source),
                     '--replacement-rates','0,.5,1','--lambdas','.5','--workers','2',
                     '--max-seconds','60','--out-dir',str(output)]
            if os.environ.get('EXPERIMENT_PID_LOG'):
                command += ['--pid-log',os.environ['EXPERIMENT_PID_LOG']]
            self.assertEqual(experiment.main(command),0)
            report=json.loads((output/'run_summary.json').read_text())
            self.assertEqual(report['instances'],24)
            self.assertEqual(report['algorithm_records'],324)
            for distribution in weights.DISTRIBUTIONS:
                certificates=pd.read_csv(output/distribution/'instances.csv.gz')
                self.assertEqual(len(certificates),8)
                self.assertEqual(certificates.status.max(),0)
                uniform=pd.read_csv(output/'uniform/instances.csv.gz')
                self.assertEqual(certificates.graph_sha256.tolist(),uniform.graph_sha256.tolist())
            self.assertEqual(experiment.main(command),0)


if __name__ == '__main__':
    unittest.main()
