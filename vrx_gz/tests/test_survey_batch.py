"""Tests of the repeated surveys."""

import numpy as np
import pytest

from vrx_gz.path_following import Leg
from vrx_gz.survey_batch import cross_track_errors, read_runs


def test_runs(tmp_path):
    path = tmp_path / 'experiment.yaml'
    path.write_text('common: {vessel: wamv16, speed: 1.5}\nseeds: [1, 2]\n'
                    'runs: {slow: {speed: 1.0}, plain: }\n')
    runs = read_runs(path)
    assert list(runs) == ['slow_seed1', 'slow_seed2', 'plain_seed1', 'plain_seed2']
    assert runs['slow_seed2'] == {'vessel': 'wamv16', 'speed': 1.0, 'seed': 2}
    assert runs['plain_seed1'] == {'vessel': 'wamv16', 'speed': 1.5, 'seed': 1}


def test_seed_zero_is_refused(tmp_path):
    path = tmp_path / 'experiment.yaml'
    path.write_text('seeds: [0, 1]\nruns: {plain: }\n')
    with pytest.raises(ValueError):
        read_runs(path)


def test_cross_track_errors_on_lines_only():
    lines = {'line 0': Leg('line 0', np.array([0.0, 0.0]), np.array([10.0, 0.0]))}
    times = np.arange(5.0)
    positions = np.array([[-5.0, 3.0], [0.0, 1.0], [5.0, -1.0], [10.0, 2.0], [12.0, 9.0]])
    legs = [(0.0, 'to line 0'), (1.0, 'line 0'), (4.0, 'finished')]
    errors = cross_track_errors(times, positions, legs, lines)
    assert np.allclose(np.abs(errors), [1.0, 1.0, 2.0])
