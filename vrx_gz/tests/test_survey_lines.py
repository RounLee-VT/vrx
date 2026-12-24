"""Unit tests for the survey lines of the worlds and for the runs of an experiment."""

from pathlib import Path
import sys

import numpy as np
import pytest

from vrx_gz.path_following import Leg, plan_survey, read_lines
from vrx_gz.survey_batch import cross_track_errors, read_runs

VRX_GZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VRX_GZ / 'worlds' / 'coastal' / 'scripts'))
import gen_survey_lines  # noqa: E402

EXPERIMENTS = VRX_GZ / 'config' / 'survey_experiments.yaml'
ARGUMENTS = {'world', 'transects', 'speed', 'conditions', 'set', 'line_offset'}


def lowest_water(name, offset):
    """Smallest still-water depth on the way through all lines, over all epochs."""
    worlds = gen_survey_lines.SURVEYS[name][0]
    if not all((VRX_GZ / 'worlds/coastal/ground_truth' / f'{w}.json').exists() for w in worlds):
        pytest.skip('ground truth not generated')
    beds = [gen_survey_lines.load_bed(w) for w in worlds]
    legs = plan_survey(read_lines(VRX_GZ / f'config/{name}_survey_transects.yaml', '', offset))
    points = np.concatenate([np.linspace(leg.start, leg.end, int(leg.length / 0.5) + 2)
                             for leg in legs])
    return -gen_survey_lines.highest_bed(beds, points[:, 0], points[:, 1]).max()


@pytest.mark.parametrize('name', list(gen_survey_lines.SURVEYS))
def test_enough_water_on_the_whole_way(name):
    assert lowest_water(name, 0.0) >= 1.0


def test_enough_water_on_the_other_routes_of_the_example():
    offsets = {run.get('line_offset', 0.0) for run in read_runs(EXPERIMENTS, ARGUMENTS).values()}
    assert len(offsets) > 1
    for offset in offsets:
        assert lowest_water('cliff', offset) >= 1.0


def test_lines_end_at_the_edge_of_the_terrain():
    beds = [(np.full((101, 101), -10.0), -50.0, 50.0, 1.0)]     # 100 m x 100 m, 10 m deep
    part = gen_survey_lines.deep_part(beds, 'y', (80, -80), 0.0)
    assert part == pytest.approx((42.0, -42.0))
    assert gen_survey_lines.deep_part(beds, 'y', (80, -80), 48.0) is None


def test_every_run_is_done_with_every_seed():
    runs = read_runs(EXPERIMENTS, ARGUMENTS)
    names = {name.rsplit('_seed', 1)[0] for name in runs}
    assert len(runs) == 3 * len(names)
    assert runs['calm_seed2'] == {'world': 'cliff_coast_epoch0', 'transects': 'auto',
                                  'speed': 1.5, 'conditions': 'calm', 'seed': 2}


def test_errors_count_only_on_the_survey_lines():
    line = Leg('line 4', np.array([0.0, 0.0]), np.array([100.0, 0.0]))
    times = np.arange(6.0)
    positions = np.array([[0, 9], [0, 9], [10, 1], [20, -2], [30, 9], [40, 9]], float)
    legs = [(0.0, 'transfer'), (2.0, 'line 4'), (4.0, 'transfer')]
    errors = cross_track_errors(times, positions, legs, {'line 4': line})
    np.testing.assert_allclose(errors, [1.0, -2.0])
