"""Regression checks for worked examples and controlled interventions."""
import unittest
import math
import statistics
import cpu_lab as lab


class WorkedExamples(unittest.TestCase):
    def test_posterior_baseline(self):
        actual = lab.posterior(.01,.9,.1)
        expected = 1/12
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_posterior_intervention(self):
        actual = lab.posterior(.5,.9,.1)
        expected = .9
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_logsumexp_baseline(self):
        actual = lab.logsumexp([1000,1000])
        expected = 1000+math.log(2)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_logsumexp_intervention(self):
        actual = lab.logsumexp([-1000,-1000])+1000
        expected = math.log(2)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_constant_risk_baseline(self):
        actual = lab.constant_risk([1,2,6])
        expected = 14/3
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_constant_risk_intervention(self):
        actual = lab.constant_risk([1,2,60])
        expected = statistics.pvariance([1,2,60])
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_clustering_loss_baseline(self):
        actual = lab.clustering_loss([0,2,8,10],[1,9])
        expected = 4
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_clustering_loss_intervention(self):
        actual = lab.clustering_loss([0,2,8,10],[0,10])
        expected = 8
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_bias_variance_baseline(self):
        actual = lab.bias_variance([2,4],4)
        expected = 2
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_bias_variance_intervention(self):
        actual = lab.bias_variance([3,3],4)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_absolute_loss_baseline(self):
        actual = lab.absolute_loss([0,0,9],3)
        expected = 12
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_absolute_loss_intervention(self):
        actual = lab.absolute_loss([0,0,9],0)
        expected = 9
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_descent_baseline(self):
        actual = lab.descent(1,4,.6,2)
        expected = 1.96
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_descent_intervention(self):
        actual = lab.descent(1,4,.5,2)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_shared_derivative_baseline(self):
        actual = lab.shared_derivative(3,2)
        expected = 12
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_shared_derivative_intervention(self):
        actual = lab.shared_derivative(-3,2)
        expected = -12
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_correlate_baseline(self):
        actual = lab.correlate(lab.correlate([1,3,6,10],[-1,1]),[-1,1])
        expected = [1,1]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_correlate_intervention(self):
        actual = lab.correlate([11,13,16,20],[-1,1])
        expected = [2,3,4]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_dual_product_baseline(self):
        actual = lab.dual_product(lab.dual_product((3,1),(3,1)),(3,1))
        expected = (27,27)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_dual_product_intervention(self):
        actual = lab.dual_product(lab.dual_product((3,2),(3,2)),(3,2))
        expected = (27,54)
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_clip_gradient_baseline(self):
        actual = lab.clip_gradient([3,4],2)
        expected = [1.2,1.6]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_clip_gradient_intervention(self):
        actual = lab.clip_gradient([0,0],2)
        expected = [0,0]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_user_accuracy_baseline(self):
        actual = lab.user_accuracy([[1]*9,[0]])
        expected = .5
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_user_accuracy_intervention(self):
        actual = lab.user_accuracy([[1],[0]])
        expected = .5
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_evaluate_constant_baseline(self):
        actual = lab.evaluate_constant([1,2,3],[3,5])
        expected = 5
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_evaluate_constant_intervention(self):
        actual = lab.evaluate_constant([3,5],[3,5])
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)
