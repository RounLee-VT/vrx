"""Tests of the repeated surveys."""

import numpy as np
import pytest

from vrx_gz import survey_batch
from vrx_gz.path_following import Leg
from vrx_gz.survey_batch import cross_track_errors, read_runs


def test_runs(tmp_path):
    path = tmp_path / 'experiment.yaml'
    path.write_text('common: {vessel: wamv16, speed: 1.5}\nseeds: [1, 2]\n'
                    'runs: {slow: {speed: 1.0}, plain: }\n')
    runs = read_runs(path, {'vessel', 'speed'})
    assert list(runs) == ['slow_seed1', 'slow_seed2', 'plain_seed1', 'plain_seed2']
    assert runs['slow_seed2'] == {'vessel': 'wamv16', 'speed': 1.0, 'seed': 2}
    assert runs['plain_seed1'] == {'vessel': 'wamv16', 'speed': 1.5, 'seed': 1}


def test_seed_zero_is_refused(tmp_path):
    path = tmp_path / 'experiment.yaml'
    path.write_text('seeds: [0, 1]\nruns: {plain: }\n')
    with pytest.raises(ValueError):
        read_runs(path, {})


@pytest.mark.parametrize('arguments', ['line_ofset: 8', 'lines: 3,4', 'lines: ', 'seed: 5'])
def test_wrong_arguments_are_refused(tmp_path, arguments):
    path = tmp_path / 'experiment.yaml'
    path.write_text(f'seeds: [1]\nruns: {{plain: {{{arguments}}}}}\n')
    with pytest.raises(ValueError, match='plain'):
        read_runs(path, {'lines', 'line_offset'})


@pytest.mark.parametrize('ranging, missing', [('true', True), ('false', False), ('False', False)])
def test_sensors_that_are_switched_off_are_not_missing(tmp_path, monkeypatch, ranging, missing):
    """`ranging: false` in an experiments file becomes ranging:=False."""
    (tmp_path / 'bag').mkdir()
    (tmp_path / 'bag/metadata.yaml').write_text(
        'rosbag2_bagfile_information: {topics_with_message_count: []}\n')
    (tmp_path / 'survey.yaml').write_text(
        f"{{version: a, world: b, vessel: c, seed: 1, arguments: {{ranging: '{ranging}'}}}}\n")
    monkeypatch.setattr(survey_batch, 'read_messages', lambda bag, types: dict.fromkeys(types, []))
    sonar = survey_batch.COUNTS['sonar_pings']
    summary = survey_batch.summarize(tmp_path, [sonar])
    assert summary['missing_topics'] == (sonar if missing else '')


def test_cross_track_errors_on_lines_only():
    lines = {'line 0': Leg('line 0', np.array([0.0, 0.0]), np.array([10.0, 0.0]))}
    times = np.arange(5.0)
    positions = np.array([[-5.0, 3.0], [0.0, 1.0], [5.0, -1.0], [10.0, 2.0], [12.0, 9.0]])
    legs = [(0.0, 'to line 0'), (1.0, 'line 0'), (4.0, 'finished')]
    errors = cross_track_errors(times, positions, legs, lines)
    assert np.allclose(np.abs(errors), [1.0, 1.0, 2.0])
