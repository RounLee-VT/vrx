"""Tests of the Omniscan 3D packets."""

import numpy as np
import pytest

from vrx_gz import omniscan3d


def test_point_set():
    angle, tof, pwr = np.float32([-0.5, 0.0, 0.7]), np.float32([0.01, 0.02, 0.03]), \
        np.float32([12.0, 20.0, 31.5])
    packet = omniscan3d.encode_point_set(7, 1495.5, 1234567890123, 456, (16.0, 13.0, 10.0),
                                         angle, tof, pwr)
    # Frame of 8 bytes, header of 80, 16 per point, checksum of 2
    assert len(packet) == 8 + 80 + 3 * 16 + 2
    decoded = omniscan3d.decode_point_set(packet)
    assert decoded['ping_number'] == 7 and decoded['version'] == 1
    assert decoded['utc_msec'] == 1234567890123 and decoded['thresholds'] == (16.0, 13.0, 10.0)
    assert decoded['pwr_is_normalized'] == 1
    for name, expected in (('angle', angle), ('tof', tof), ('pwr', pwr)):
        assert np.array_equal(decoded[name], expected)


def test_end_ping_info():
    up = np.array([-0.8, 0.6, 0.0])
    packet = omniscan3d.encode_end_ping_info(9, 1.75, 35.0, up, 451127.0, 66, 1000, 80,
                                             1234567890123, 456)
    decoded = omniscan3d.decode_end_ping_info(packet)
    assert decoded['ping_number'] == 9 and decoded['pulse_usec'] == 66
    assert decoded['range_end'] == 35.0
    assert decoded['up'] == pytest.approx(up, abs=1e-6)


def test_damaged_packet():
    packet = bytearray(omniscan3d.encode_point_set(1, 1500.0, 0, 0, (0, 0, 0), [], [], []))
    packet[20] ^= 1
    with pytest.raises(ValueError):
        omniscan3d.decode_point_set(packet)
    with pytest.raises(ValueError):
        omniscan3d.decode_end_ping_info(omniscan3d.encode_packet(1, b''))
