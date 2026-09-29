"""Time-sliced, uncompensated LiDAR scans from repeated Gazebo snapshots.

Each snapshot has already been ray-cast at its own simulation time. An entire
azimuth sector is sampled at that instant, so points in a sector share one time.
No pose transformation or deskewing takes place here.
"""

import numpy as np


def select_sector(records, index, count):
    if count < 1 or not 0 <= index < count:
        raise ValueError("Invalid sector index/count")
    angle = (np.arctan2(records['y'], records['x']) + np.pi) % (2 * np.pi)
    mask = np.isfinite(angle) & (angle >= index * (2 * np.pi / count))
    mask &= angle < (index + 1) * (2 * np.pi / count)
    return records[mask].copy()


class RollingScanAssembler:
    def __init__(self, slices=5, sensor_rate_hz=50.0, mode='sequential'):
        if slices < 2 or sensor_rate_hz <= 0:
            raise ValueError("Need at least two slices and a positive rate")
        if mode not in ('sequential', 'instantaneous'):
            raise ValueError("mode must be sequential or instantaneous")
        self.slices = slices
        self.period = 1.0 / sensor_rate_hz
        self.mode = mode
        self.chunks = []
        self.start_header = None
        self.start_time = None
        self.last_time = None
        self.index = 0
        self.dropped_incomplete = 0

    def reset(self, completed=False):
        if self.chunks and not completed:
            self.dropped_incomplete += 1
        self.chunks = []
        self.start_header = self.start_time = self.last_time = None

    def add(self, stamp, header, raw, filtered):
        """Return (start_header, raw, filtered) after one complete sweep."""
        if self.mode == 'instantaneous':
            index = self.index
            self.index = (self.index + 1) % self.slices
            if index:
                return None
            a, b = raw.copy(), filtered.copy()
            a['time'] = 0.0
            b['time'] = 0.0
            return header, a, b

        # Use the timestamps actually observed. GPU rendering and bridge
        # scheduling can skip frames or deliver nonuniform intervals; a rigid
        # 20-ms gate can otherwise suppress every complete sweep.
        if self.chunks and (header.frame_id != self.start_header.frame_id or
                            stamp <= self.last_time or
                            stamp - self.last_time > 0.5):
            self.reset()
        if not self.chunks:
            self.start_header = header
            self.start_time = stamp

        index = len(self.chunks)
        a = select_sector(raw, index, self.slices)
        b = select_sector(filtered, index, self.slices)
        a['time'] = stamp - self.start_time
        b['time'] = stamp - self.start_time
        self.chunks.append((a, b))
        self.last_time = stamp
        if len(self.chunks) < self.slices:
            return None
        # NumPy can pack a structured dtype when concatenating, dropping the
        # two padding bytes before `time`. Restore the on-wire point layout.
        raw_scan = np.concatenate([x for x, _ in self.chunks]).astype(raw.dtype)
        filtered_scan = np.concatenate([y for _, y in self.chunks]).astype(filtered.dtype)
        result = (self.start_header,
                  raw_scan, filtered_scan)
        self.reset(completed=True)
        return result
