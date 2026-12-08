"""Numerical and protocol checks for the supplementary weight experiment."""
import itertools
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import heavy_tail as experiment
import main as baseline


class HeavyTailExperimentTests(unittest.TestCase):
    def test_pareto_inverse_cdf_and_common_mean_parameter(self):
        quantiles = np.array([0.0, .25, .5, .9, .999])
        for shape in (1.5, 2.5):
            scale = (shape-1)/(2*shape)
            weights = experiment.sample_weights(quantiles, f'pareto_{shape}')
            np.testing.assert_allclose(1-(scale/weights)**shape, quantiles, atol=2e-15)
            self.assertTrue(np.all(np.diff(weights) > 0))
            self.assertAlmostEqual(shape*scale/(shape-1), .5)
        with self.assertRaises(ValueError):
            experiment.sample_weights(np.array([1.0]), 'pareto_1.5')

    def test_distributions_share_topology_arrivals_and_quantiles(self):
        instances = [experiment.paired_instance('general', 5, .3, 4, 42, distribution)
                     for distribution in experiment.DISTRIBUTIONS]
        for inst in instances[1:]:
            self.assertEqual(inst.edges, instances[0].edges)
            self.assertEqual(inst.order, instances[0].order)
            self.assertEqual(inst.adj, instances[0].adj)
        u = instances[0].w
        np.testing.assert_allclose(instances[1].w, experiment.sample_weights(u, 'pareto_1.5'))
        repeat = experiment.paired_instance('general', 5, .3, 4, 42, 'uniform')
        np.testing.assert_array_equal(repeat.w, instances[0].w)

    def test_general_optimum_matches_exhaustive_covers(self):
        for distribution in experiment.DISTRIBUTIONS:
            inst = experiment.paired_instance('general', 4, .4, 6, 81, distribution)
            exact = min(sum(inst.w[z] for z, selected in enumerate(bits) if selected)
                        for bits in itertools.product((0, 1), repeat=inst.n)
                        if all(bits[u] or bits[v] for u, v in inst.edges))
            cost, cover, certificate = experiment.certified_optimum(inst, 'general', 5)
            self.assertAlmostEqual(cost, exact, places=9)
            self.assertEqual(certificate['status'], 0)
            self.assertLessEqual(certificate['relative_gap'], 1e-10)
            self.assertTrue(all(cover[u]+cover[v] >= 1 for u, v in inst.edges))

    def test_bipartite_cut_matches_exhaustive_covers(self):
        for trial in range(12):
            for distribution in experiment.DISTRIBUTIONS:
                inst = experiment.paired_instance('bipartite', 4, .5, trial, 42, distribution)
                exact = min(sum(inst.w[z] for z, selected in enumerate(bits) if selected)
                            for bits in itertools.product((0, 1), repeat=inst.n)
                            if all(bits[u] or bits[v] for u, v in inst.edges))
                cost, cover = baseline.opt_bipartite(inst)
                self.assertAlmostEqual(cost, exact, places=11)
                self.assertTrue(all(cover[u]+cover[v] >= 1 for u, v in inst.edges))

    def test_float_residual_cut_regression(self):
        # Floating capacities previously returned the more expensive whole side
        # on this paired Pareto instance, contradicting a feasible cheaper cover.
        inst = experiment.paired_instance('bipartite', 500, .1, 0, 42, 'pareto_2.5')
        cost, cover = baseline.opt_bipartite(inst)
        optimum, _, _ = experiment.certified_optimum(inst, 'general', 10)
        self.assertAlmostEqual(cost, optimum, places=9)
        self.assertLessEqual(cost, min(inst.w[:500].sum(), inst.w[500:].sum())+1e-9)

    def test_incomplete_solver_certificate_is_not_silently_accepted(self):
        inst = experiment.paired_instance('general', 3, 1, 1, 42, 'uniform')
        class Uncertified:
            success = False
            x = None
            message = 'time limit'
            mip_gap = .1
        with patch.object(experiment, 'milp', return_value=Uncertified()):
            with self.assertRaisesRegex(RuntimeError, 'no instance is discarded'):
                experiment.certified_optimum(inst, 'general', 5)

    def test_perfect_advice_and_common_corruption_masks(self):
        masks = []
        for distribution in experiment.DISTRIBUTIONS:
            inst = experiment.paired_instance('general', 5, .3, 2, 73, distribution)
            output = experiment.run_instance(inst, 'general', distribution, 2, 73,
                                             [0, .5, 1], [.25, .5, .75], 5)
            for row in output['rows']:
                self.assertGreaterEqual(row['competitive_ratio'], 1-1e-8)
                if row['replacement_rate'] == 0 and row['algorithm'] == 'Blind-Following':
                    self.assertAlmostEqual(row['competitive_ratio'], 1, places=9)
            _, optimum, _ = experiment.certified_optimum(inst, 'general', 5)
            advice = baseline.make_advice(optimum, inst.order, .5,
                baseline.rng(73, 'heavy-tail-advice', 'general', 2, .5))
            masks.append(tuple(advice[v] != optimum[v] for v in inst.order))
        self.assertEqual(masks[0], masks[1])
        self.assertEqual(masks[0], masks[2])

    def test_mean_log_ratio_is_not_log_of_mean_ratio(self):
        raw = pd.DataFrame([{'model': 'general', 'distribution': 'uniform',
                             'replacement_rate': .5, 'algorithm': 'test', 'lambda': .5,
                             'competitive_ratio': value, 'advice_ratio': value}
                            for value in (1.0, 100.0)])
        summary = experiment.summarize(raw).iloc[0]
        self.assertAlmostEqual(summary['mean'], 1)
        self.assertEqual(summary['count'], 2)
        self.assertAlmostEqual(summary['mean_ratio'], 50.5)
        self.assertNotAlmostEqual(summary['mean'], math.log10(50.5))

    def test_smoke_output_and_cache_resume(self):
        with TemporaryDirectory() as folder:
            args = ['--n', '4', '--p', '.4', '--trials', '2', '--models', 'bipartite,general',
                    '--replacement-rates', '0,.5,1', '--lambdas', '.5', '--max-seconds', '30',
                    '--out-dir', folder]
            self.assertEqual(experiment.main(args), 0)
            first = (Path(folder)/'raw_results.csv').read_bytes()
            with patch.object(experiment, 'run_instance', side_effect=AssertionError('cache missed')):
                self.assertEqual(experiment.main(args), 0)
            self.assertEqual(first, (Path(folder)/'raw_results.csv').read_bytes())
            raw = pd.read_csv(Path(folder)/'raw_results.csv')
            self.assertEqual(len(raw), 3*2*3*(5+4))
            self.assertTrue(np.isfinite(raw['competitive_ratio']).all())


if __name__ == '__main__':
    unittest.main()
