import unittest
import numpy as np
from linear_algebra import fit


class LeastSquaresTest(unittest.TestCase):
    def test_affine_fit(self):
        x = np.array([[1., 0.], [1., 1.], [1., 2.]])
        w, residual, rank, _ = fit(x, np.array([1., 2., 4.]))
        np.testing.assert_allclose(w, [5/6, 3/2])
        np.testing.assert_allclose(x.T @ residual, 0, atol=1e-12)
        self.assertEqual(rank, 2)

    def test_duplicate_columns(self):
        x = np.ones((3, 2))
        w, residual, rank, _ = fit(x, np.array([1., 2., 4.]))
        np.testing.assert_allclose(w, [7/6, 7/6])
        self.assertAlmostEqual(residual @ residual, 14/3)
        self.assertEqual(rank, 1)
