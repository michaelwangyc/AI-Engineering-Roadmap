"""Regression checks for worked examples and controlled interventions."""
import unittest
import math
import statistics
import cpu_lab as lab


class WorkedExamples(unittest.TestCase):
    def test_cpu_seconds_baseline(self):
        actual = lab.cpu_seconds(800_000_000,3,3e9)
        expected = .8
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_cpu_seconds_intervention(self):
        actual = lab.cpu_seconds(1e9,1.5,3e9)
        expected = .5
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_pipeline_cycles_baseline(self):
        actual = lab.pipeline_cycles(8,4)
        expected = 11
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_pipeline_cycles_intervention(self):
        actual = lab.pipeline_cycles(1,4)
        expected = 4
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_memory_time_baseline(self):
        actual = lab.memory_time(1,.1,5,.2,80)
        expected = 3.1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_memory_time_intervention(self):
        actual = lab.memory_time(1,0,5,.2,80)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_touched_lines_baseline(self):
        actual = lab.touched_lines(range(0,512,64),64)
        expected = 8
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_touched_lines_intervention(self):
        actual = lab.touched_lines(range(0,64,8),64)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_translate_baseline(self):
        actual = lab.translate(8205,4096,{2:7})
        expected = 28685
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_translate_intervention(self):
        actual = lab.translate(8191,4096,{1:4})
        expected = 20479
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_fifo_response_baseline(self):
        actual = lab.fifo_response([8,2])
        expected = [8,10]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_fifo_response_intervention(self):
        actual = lab.fifo_response([2,8])
        expected = [2,10]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_resident_model_baseline(self):
        actual = lab.resident_model(100,5,4)
        expected = 120
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_resident_model_intervention(self):
        actual = lab.resident_model(100,5,1)
        expected = 105
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_replay_increment_baseline(self):
        actual = lab.replay_increment([(0,'read'),(1,'read'),(0,'write'),(1,'write')])
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_replay_increment_intervention(self):
        actual = lab.replay_increment([(0,'read'),(0,'write'),(1,'read'),(1,'write')])
        expected = 2
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_io_waves_baseline(self):
        actual = lab.io_waves(10,3,4)
        expected = 16
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_io_waves_intervention(self):
        actual = lab.io_waves(10,1,4)
        expected = 40
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_rpc_seconds_baseline(self):
        actual = lab.rpc_seconds(.002,1000,3000,1e6,.001)
        expected = .007
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_rpc_seconds_intervention(self):
        actual = lab.rpc_seconds(.002,1000,3000,2e6,.001)
        expected = .005
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_minimum_overlap_baseline(self):
        actual = lab.minimum_overlap(5,3,3)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_minimum_overlap_intervention(self):
        actual = lab.minimum_overlap(5,2,3)
        expected = 0
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_read_amplification_baseline(self):
        actual = lab.read_amplification(1,4096,16,128)
        expected = 2
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_read_amplification_intervention(self):
        actual = lab.read_amplification(1,4096,1,128)
        expected = 32
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_overall_speedup_baseline(self):
        actual = lab.overall_speedup(.6,3)
        expected = 5/3
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_overall_speedup_intervention(self):
        actual = lab.overall_speedup(.6,1)
        expected = 1
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_reduction_stages_baseline(self):
        actual = lab.reduction_stages(8)
        expected = [4,2,1]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_reduction_stages_intervention(self):
        actual = lab.reduction_stages(7)
        expected = [3,2,1]
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_roofline_baseline(self):
        actual = lab.roofline(100,20,2)
        expected = 40
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_roofline_intervention(self):
        actual = lab.roofline(100,20,8)
        expected = 100
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_stage_bound_baseline(self):
        actual = lab.stage_bound(2e9,1e8,1e11,1e10,.003)
        expected = .023
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)

    def test_stage_bound_intervention(self):
        actual = lab.stage_bound(2e9,1e8,2e11,1e10,.003)
        expected = .013
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, target in zip(actual, expected):
                self.assertAlmostEqual(value, target)
        else:
            self.assertAlmostEqual(actual, expected)
