import unittest
from cpu_lab import constant_risk, evaluate_constant, user_accuracy


class ModelEvaluationWorkflow(unittest.TestCase):
    def test_train_validation_and_group_weighting(self):
        train = [1, 2, 3]
        self.assertAlmostEqual(constant_risk(train), 2/3)
        self.assertEqual(evaluate_constant(train, [3, 5]), 5)
        self.assertEqual(evaluate_constant(train, [2, 2]), 0)
        self.assertEqual(user_accuracy([[True, True], [False]]), .5)
