import unittest
from types import SimpleNamespace

import numpy as np

from vrx_gz.rolling_scan import RollingScanAssembler


DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('time', '<f4')])


def scan():
    angles = -np.pi + (np.arange(10) + 0.5) * (2 * np.pi / 10)
    out = np.zeros(10, dtype=DTYPE)
    out['x'] = np.cos(angles)
    out['y'] = np.sin(angles)
    return out


class RollingScanTests(unittest.TestCase):
    def test_sequential_returns_actual_snapshot_times(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        result = None
        for i in range(5):
            result = a.add(i * 0.02, SimpleNamespace(frame_id='lidar'),
                           scan(), scan())
            if i < 4:
                self.assertIsNone(result)
        header, raw, filtered = result
        self.assertEqual(header.frame_id, 'lidar')
        self.assertEqual(len(raw), 10)
        self.assertTrue(np.allclose(raw['time'], np.repeat(np.arange(5)*0.02, 2)))
        self.assertTrue(np.array_equal(raw, filtered))
        self.assertEqual(a.dropped_incomplete, 0)

    def test_instantaneous_mode_has_zero_time_and_ten_hz_output(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50, mode='instantaneous')
        results = [a.add(i * 0.02, SimpleNamespace(frame_id='lidar'), scan(), scan())
                   for i in range(10)]
        self.assertEqual([i for i, v in enumerate(results) if v is not None], [0, 5])
        self.assertEqual(len(results[0][1]), 10)
        self.assertTrue(np.all(results[0][1]['time'] == 0))

    def test_irregular_snapshot_times_still_produce_sweep(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        result = None
        for t in (0.0, 0.04, 0.07, 0.11, 0.16):
            result = a.add(t, SimpleNamespace(frame_id='lidar'), scan(), scan())
        self.assertIsNotNone(result)
        self.assertTrue(np.allclose(result[1]['time'],
                                    np.repeat([0.0, 0.04, 0.07, 0.11, 0.16], 2)))
        self.assertEqual(a.dropped_incomplete, 0)

    def test_time_reversal_discards_partial_sweep(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        a.add(1.0, SimpleNamespace(frame_id='lidar'), scan(), scan())
        a.add(0.0, SimpleNamespace(frame_id='lidar'), scan(), scan())
        self.assertEqual(a.dropped_incomplete, 1)

    def test_structured_padding_survives_assembly(self):
        dtype = np.dtype({'names': ['x', 'y', 'time'],
                          'formats': ['<f4', '<f4', '<f4'],
                          'offsets': [0, 4, 12], 'itemsize': 16})
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        points = np.zeros(10, dtype=dtype)
        theta = -np.pi + (np.arange(10) + 0.5) * (2*np.pi/10)
        points['x'], points['y'] = np.cos(theta), np.sin(theta)
        for i in range(5):
            result = a.add(i*0.02, SimpleNamespace(frame_id='lidar'),
                           points, points)
        self.assertEqual(result[1].dtype.itemsize, 16)
        self.assertEqual(result[2].dtype.itemsize, 16)
        self.assertEqual(len(result[1].tobytes()), len(result[1])*16)


if __name__ == '__main__':
    unittest.main()
