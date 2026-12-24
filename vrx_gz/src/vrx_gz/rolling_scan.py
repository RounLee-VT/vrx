"""Time-sliced, uncompensated LiDAR scans from repeated Gazebo snapshots.

Each snapshot has already been ray-cast at its own simulation time. An entire
azimuth sector is sampled at that instant, so points in a sector share one time.
No pose transformation or deskewing takes place here.

Per snapshot: columns() says which scan columns to use, add() takes their points.
"""

import numpy as np


def sector_columns(width, index, count):
    """Half-open range of scan columns covered by azimuth sector `index`.

    Snapshot columns run from -pi to +pi at a constant step, so consecutive
    column blocks are consecutive azimuth sectors. The sweep begins at the back
    and turns clockwise seen from above, like an Ouster: last columns first."""
    if count < 1 or not 0 <= index < count:
        raise ValueError("Invalid sector index/count")
    return width - (index + 1) * width // count, width - index * width // count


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
        self.previous_stamp = None
        self.index = 0
        self.dropped_incomplete = 0
        self.missed_snapshots = 0

    def reset(self, completed=False):
        if self.chunks and not completed:
            self.dropped_incomplete += 1
        self.chunks = []
        self.start_header = self.start_time = self.last_time = None

    def columns(self, stamp, header, width):
        """Columns (start, stop) to use from this snapshot, None to skip it."""
        # A lost snapshot does not abort the sweep, it makes it longer. Count
        # the losses, or they would only show up as a lower sweep rate.
        if self.previous_stamp is not None:
            gap = round((stamp - self.previous_stamp) / self.period)
            self.missed_snapshots += max(gap - 1, 0)
        self.previous_stamp = stamp

        if self.mode == 'instantaneous':
            index = self.index
            self.index = (self.index + 1) % self.slices
            return None if index else (0, width)

        # Use the timestamps actually observed. GPU rendering and bridge
        # scheduling can skip frames or deliver nonuniform intervals; a rigid
        # 20-ms gate can otherwise suppress every complete sweep.
        if self.chunks and (header.frame_id != self.start_header.frame_id or
                            stamp <= self.last_time or
                            stamp - self.last_time > 0.5):
            self.reset()
        return sector_columns(width, len(self.chunks), self.slices)

    def add(self, stamp, header, raw, filtered):
        """Add the points of the columns() block of one snapshot.

        Returns (start_header, raw, filtered) after one complete sweep, else
        None. Pass filtered=None when the snapshot could not be filtered: the
        filtered sweep is then None too, instead of silently lacking a sector."""
        if self.mode == 'instantaneous':
            raw['time'] = 0.0
            if filtered is not None:
                filtered['time'] = 0.0
            return header, raw, filtered

        if not self.chunks:
            self.start_header = header
            self.start_time = stamp
        raw['time'] = stamp - self.start_time
        if filtered is not None:
            filtered['time'] = stamp - self.start_time
        self.chunks.append((raw, filtered))
        self.last_time = stamp
        if len(self.chunks) < self.slices:
            return None
        result = (self.start_header, self.join([x for x, _ in self.chunks]),
                  self.join([y for _, y in self.chunks]))
        self.reset(completed=True)
        return result

    @staticmethod
    def join(chunks):
        if any(chunk is None for chunk in chunks):
            return None
        # np.concatenate() on whole records drops the padding bytes, and they
        # are undefined afterwards. With zeros equal sweeps have equal bytes.
        out = np.zeros(sum(len(chunk) for chunk in chunks), dtype=chunks[0].dtype)
        for name in out.dtype.names:
            out[name] = np.concatenate([chunk[name] for chunk in chunks])
        return out
