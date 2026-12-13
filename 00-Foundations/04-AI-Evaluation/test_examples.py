"""Regression checks for worked examples and controlled interventions."""
import unittest
import math
import statistics
import cpu_lab as lab


class WorkedExamples(unittest.TestCase):
    def test_weighted_score_baseline(self):
        actual = lab.weighted_score([.8,.2],[.95,.5])
        expected = .86
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_weighted_score_intervention(self):
        actual = lab.weighted_score([.5,.5],[.95,.5])
        expected = .725
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_overlap_baseline(self):
        actual = lab.overlap(['A','B'],['A','B'])
        expected = 2
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_overlap_intervention(self):
        actual = lab.overlap(['A','A'],['B','B'])
        expected = 0
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_f1_baseline(self):
        actual = lab.f1(8,2,6)
        expected = 2/3
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_f1_intervention(self):
        actual = lab.f1(8,0,0)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_pooled_ppl_baseline(self):
        actual = lab.pooled_ppl([.5,.25,.25,.25])
        expected = 2**1.75
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_pooled_ppl_intervention(self):
        actual = lab.pooled_ppl([.25,.25,.25])
        expected = 4
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_task_success_baseline(self):
        actual = lab.task_success([(1,1,1),(0,1,1),(1,1,0)])
        expected = 1/3
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_task_success_intervention(self):
        actual = lab.task_success([(1,1,1)]*3)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_sign_p_baseline(self):
        actual = lab.sign_p(4,0)
        expected = .125
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_sign_p_intervention(self):
        actual = lab.sign_p(2,2)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_wilson_all_success_lower_baseline(self):
        actual = lab.wilson_all_success_lower(10)
        expected = 10/13.8416
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_wilson_all_success_lower_intervention(self):
        actual = lab.wilson_all_success_lower(100)
        expected = 100/103.8416
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_paired_delta_baseline(self):
        actual = lab.paired_delta([1,0,0,1],[1,1,0,1])
        expected = .25
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_paired_delta_intervention(self):
        actual = lab.paired_delta([1,0],[0,1])
        expected = 0
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_benchmark_mean_baseline(self):
        actual = lab.benchmark_mean([9,1],[10,100])
        expected = 19
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_benchmark_mean_intervention(self):
        actual = lab.benchmark_mean([1,1],[10,100])
        expected = 55
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_service_metrics_baseline(self):
        actual = lab.service_metrics(100,80,20,12)
        expected = (5,4,.15)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_service_metrics_intervention(self):
        actual = lab.service_metrics(100,60,20,12)
        expected = (5,3,.2)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_transitions_baseline(self):
        actual = lab.transitions([0,1,0,1],[1,0,1,1])
        expected = (2,1)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_transitions_intervention(self):
        actual = lab.transitions([1,0,1],[1,0,1])
        expected = (0,0)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_disagreements_baseline(self):
        actual = lab.disagreements({'a':1,'b':0},{'b':1,'a':0})
        expected = 2
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_disagreements_intervention(self):
        actual = lab.disagreements({'a':1,'b':0},{'b':0,'a':1})
        expected = 0
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_qualified_rate_baseline(self):
        actual = lab.qualified_rate([1,1,1],[80,110,90],100)
        expected = 2/3
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_qualified_rate_intervention(self):
        actual = lab.qualified_rate([1,1,0],[95,95,95],100)
        expected = 2/3
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)
