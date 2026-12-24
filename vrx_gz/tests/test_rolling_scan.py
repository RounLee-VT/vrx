import unittest
from types import SimpleNamespace

import numpy as np

from vrx_gz.rolling_scan import RollingScanAssembler, sector_columns


DTYPE = np.dtype([('column', '<i4'), ('time', '<f4')])
WIDTH = 10


def points(columns, dtype=DTYPE):
    """One point per scan column in the half-open range `columns`."""
    out = np.zeros(columns[1] - columns[0], dtype=dtype)
    out['column'] = np.arange(*columns)
    return out


def feed(assembler, stamp, filtered=True, dtype=DTYPE):
    header = SimpleNamespace(frame_id='lidar', stamp=stamp)
    columns = assembler.columns(stamp, header, WIDTH)
    if columns is None:
        return None
    return assembler.add(stamp, header, points(columns, dtype),
                         points(columns, dtype) if filtered else None)


class RollingScanTests(unittest.TestCase):
    def test_sectors_cover_every_column_once(self):
        for width in (2052, 1875, 2187):                # OS1-64, 16 and 32 beams
            used = np.concatenate([np.arange(*sector_columns(width, i, 5)) for i in range(5)])
            self.assertTrue(np.array_equal(np.sort(used), np.arange(width)))

    def test_the_sweep_turns_clockwise_from_the_back(self):
        middle = [np.mean(sector_columns(2052, i, 5)) / 2052 * 360 - 180 for i in range(5)]
        self.assertTrue(np.allclose(middle, [144, 72, 0, -72, -144], atol=0.2))

    def test_sequential_returns_actual_snapshot_times(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        results = [feed(a, i * 0.02) for i in range(5)]
        self.assertEqual(results[:4], [None] * 4)
        header, raw, filtered = results[4]
        self.assertEqual(header.stamp, 0.0)             # stamp of the first snapshot
        self.assertEqual(raw['column'].tolist(), [8, 9, 6, 7, 4, 5, 2, 3, 0, 1])
        self.assertTrue(np.allclose(raw['time'], np.repeat(np.arange(5)*0.02, 2)))
        self.assertTrue(np.array_equal(raw, filtered))
        self.assertEqual((a.dropped_incomplete, a.missed_snapshots), (0, 0))

    def test_instantaneous_mode_has_zero_time_and_ten_hz_output(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50, mode='instantaneous')
        results = [feed(a, i * 0.02) for i in range(10)]
        self.assertEqual([i for i, v in enumerate(results) if v is not None], [0, 5])
        self.assertEqual(len(results[0][1]), WIDTH)
        self.assertTrue(np.all(results[0][1]['time'] == 0))

    def test_missed_snapshots_lengthen_the_sweep_and_are_counted(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        stamps = [0.0, 0.04, 0.06, 0.12, 0.14]          # 0.02, 0.08, 0.10 missing
        result = [feed(a, t) for t in stamps][-1]
        self.assertTrue(np.allclose(result[1]['time'], np.repeat(stamps, 2)))
        self.assertEqual((a.dropped_incomplete, a.missed_snapshots), (0, 3))
        feed(a, 0.18)                                   # gap between two sweeps
        self.assertEqual(a.missed_snapshots, 4)

    def test_time_reversal_discards_partial_sweep(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        feed(a, 1.0)
        feed(a, 0.0)
        self.assertEqual((a.dropped_incomplete, a.missed_snapshots), (1, 0))

    def test_unfiltered_snapshot_withholds_the_filtered_sweep_only(self):
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        result = [feed(a, i * 0.02, filtered=(i != 2)) for i in range(5)][-1]
        self.assertEqual(len(result[1]), WIDTH)
        self.assertIsNone(result[2])
        result = [feed(a, 0.1 + i * 0.02) for i in range(5)][-1]
        self.assertEqual(len(result[2]), WIDTH)

    def test_structured_padding_survives_assembly(self):
        dtype = np.dtype({'names': ['column', 'time'], 'formats': ['<i4', '<f4'],
                          'offsets': [0, 12], 'itemsize': 16})
        a = RollingScanAssembler(slices=5, sensor_rate_hz=50)
        result = [feed(a, i * 0.02, dtype=dtype) for i in range(5)][-1]
        for cloud in result[1:]:
            self.assertEqual(cloud.dtype.itemsize, 16)
            data = np.frombuffer(cloud.tobytes(), np.uint8).reshape(-1, 16)
            has_field = np.zeros(16, dtype=bool)
            for field, offset in dtype.fields.values():
                has_field[offset:offset + field.itemsize] = True
            self.assertFalse(data[:, ~has_field].any())     # not left undefined
        self.assertEqual(len(result[1].tobytes()), WIDTH * 16)


if __name__ == '__main__':
    unittest.main()
