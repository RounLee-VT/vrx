"""Packets of the Cerulean Omniscan 3D (Ping Protocol, little-endian).

  3104 OS3D_POINT_SET  docs.ceruleansonar.com/c/omniscan3d/technical-details/api/os3d_point_set
  3010 END_PING_INFO   docs.ceruleansonar.com/c/omniscan3d/technical-details/api/end_ping_info

The vendor's device frame has the boresight along -z and x forward on a
starboard unit. The frame of the simulated sensor has x along the boresight,
y along positive angles and z aft: x_device = -z, y_device = -y, z_device = -x.
"""

import struct

import numpy as np

POINT_SET_ID = 3104
POINT_SET_FORMAT = '<IfHHIQIBBBBfff9I'          # 80 bytes
POINT_DTYPE = np.dtype([('angle', '<f4'), ('tof', '<f4'), ('pwr', '<f4'),
                        ('pt_type', 'u1'), ('reserved', 'u1', 3)])
END_PING_ID = 3010
END_PING_FORMAT = '<Iff3fIfff3ffiHHHBBIQ'
NO_SENSOR = -1000.0


def encode_packet(packet_id, payload, src=0, dst=0):
    """Framing: 'BR', length, id, source, destination, payload, 16-bit sum."""
    body = struct.pack('<2sHHBB', b'BR', len(payload), packet_id, src, dst) + payload
    return body + struct.pack('<H', sum(body) & 0xFFFF)


def decode_packet(packet, packet_id):
    """Payload of a packet with the given id."""
    packet = bytes(packet)
    magic, length, found_id, _, _ = struct.unpack_from('<2sHHBB', packet)
    if magic != b'BR' or found_id != packet_id:
        raise ValueError(f'not a packet {packet_id}')
    if struct.unpack_from('<H', packet, 8 + length)[0] != sum(packet[:8 + length]) & 0xFFFF:
        raise ValueError('wrong checksum')
    return packet[8:8 + length]


def encode_point_set(ping_number, sound_speed, utc_msec, pwr_up_msec, thresholds,
                     angle, tof, pwr, device=0):
    """OS3D_POINT_SET version 1. thresholds: (high, medium, low), like pwr in dB
    over noise."""
    header = struct.pack(POINT_SET_FORMAT, ping_number, sound_speed, len(angle), 0, 0,
                         utc_msec, pwr_up_msec, 1, device, 0, 1, *thresholds, *([0] * 9))
    points = np.zeros(len(angle), POINT_DTYPE)
    points['angle'], points['tof'], points['pwr'] = angle, tof, pwr
    return encode_packet(POINT_SET_ID, header + points.tobytes())


def decode_point_set(packet):
    """Inverse of encode_point_set, as a dict."""
    payload = decode_packet(packet, POINT_SET_ID)
    h = struct.unpack_from(POINT_SET_FORMAT, payload)
    points = np.frombuffer(payload, POINT_DTYPE, count=h[2],
                           offset=struct.calcsize(POINT_SET_FORMAT))
    return {'ping_number': h[0], 'sos_mps': h[1], 'utc_msec': h[5], 'pwr_up_msec': h[6],
            'version': h[7], 'device': h[8], 'pwr_is_normalized': h[10],
            'thresholds': h[11:14], **{name: points[name] for name in (
                'angle', 'tof', 'pwr', 'pt_type')}}


def encode_end_ping_info(ping_number, range_start, range_end, up, frequency, pulse_usec,
                         range_bins, samples_per_bin, utc_msec, pwr_up_msec, device=0):
    """END_PING_INFO. up: unit vector to the zenith in the simulated sensor's
    frame. Fields without a sensor in the real unit have the vendor's values."""
    payload = struct.pack(
        END_PING_FORMAT, 0, range_start, range_end, -up[2], -up[1], -up[0], ping_number,
        NO_SENSOR, NO_SENSOR, 0.0, 0.0, 0.0, 0.0, frequency, 0, pulse_usec, range_bins,
        samples_per_bin, device, 0, pwr_up_msec, utc_msec)
    return encode_packet(END_PING_ID, payload)


def decode_end_ping_info(packet):
    """Inverse of encode_end_ping_info, as a dict (up in the simulated sensor's frame)."""
    f = struct.unpack(END_PING_FORMAT, decode_packet(packet, END_PING_ID))
    return {'ping_number': f[6], 'range_start': f[1], 'range_end': f[2],
            'up': np.array([-f[5], -f[4], -f[3]]), 'frequency': f[13],
            'pulse_usec': f[15], 'range_bins': f[16], 'samples_per_bin': f[17],
            'device': f[18], 'pwr_up_msec': f[20], 'utc_msec': f[21]}
