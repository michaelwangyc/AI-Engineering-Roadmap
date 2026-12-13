import unittest
import numpy as np
from parallel_models import ring_sum,stage_times,quantize_rows


class ParallelModelTests(unittest.TestCase):
    def test_ring_ownership(self):
        for ranks in (1,2,3,4):
            data=np.arange(2*ranks*ranks).reshape(ranks,2*ranks)
            expected=np.broadcast_to(data.sum(axis=0),data.shape)
            np.testing.assert_array_equal(ring_sum(data),expected)

    def test_pipeline_bottleneck(self):
        self.assertEqual(stage_times([2,3,1],4),[8,14,15])
        self.assertEqual(stage_times([2,3,1],0),[0,0,0])

    def test_quantization_error_bound(self):
        w=np.array([[0.,0.,0.],[-2.,.3,2.]])
        values,scales=quantize_rows(w)
        self.assertTrue(np.all(np.abs(values*scales-w) <= scales/2))
        np.testing.assert_array_equal(values[0],0)
