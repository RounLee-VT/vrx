#!/usr/bin/env python3
"""Run a list of surveys, several at the same time, and summarize them.

  ros2 run vrx_gz run_surveys.py experiments.yaml /data/experiments --parallel 2

The file (example: config/survey_experiments.yaml) lists arguments of
coastal_survey.launch.py:

  common: {transects: auto, speed: 1.5}     # of all runs
  seeds: [1, 2, 3]                          # each run is done with each seed
  runs:
    calm: {world: cliff_coast_epoch0, conditions: calm}
    waves: {world: cliff_coast_epoch0, conditions: moderate}

Runs with the same seed get the same random numbers, so that they can be compared
in pairs. The recording of a run is the folder <output>/<run>_seed<n>, next to it
<run>_seed<n>.log has the messages of all nodes. <output>/summary.csv compares
the runs with the ground truth. The same command continues an interrupted batch:
it repeats the runs that did not finish and keeps their old recordings under
another name. To repeat a finished run its folder has to be moved away.
"""

import argparse
import csv
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
from typing import TextIO

from ament_index_python.packages import get_package_share_directory
import yaml

from vrx_gz.survey_batch import read_runs, summarize


LAUNCH = ['ros2', 'launch', 'vrx_gz', 'coastal_survey.launch.py']
OWN_ARGUMENTS = {'seed', 'headless', 'rviz', 'exit_when_done', 'record'}     # set here


@dataclass
class Job:
    """A survey that is running."""

    name: str
    process: subprocess.Popen
    log: TextIO
    started: float      # [s], as time.time()


def free_arguments():
    """Names of the launch arguments that an experiment may set."""
    description = subprocess.run([*LAUNCH, '--show-args'], check=True, text=True,
                                 stdout=subprocess.PIPE).stdout
    names = re.findall(r"^ *'(\w+)':$", description, re.MULTILINE)     # lines like 'world':
    return set(names) - OWN_ARGUMENTS


def command(folder, arguments):
    """Launch command of a run."""
    return [*LAUNCH, *[f'{key}:={value}' for key, value in arguments.items()],
            'headless:=true', 'rviz:=false', 'exit_when_done:=true', f'record:={folder}']


def start(name, folder, arguments, slot, first_domain):
    """Start a run that cannot hear the others: own ROS domain and Gazebo partition."""
    environment = dict(
        os.environ, ROS_DOMAIN_ID=str(first_domain + slot), GZ_PARTITION=f'survey_{name}',
        GZ_DISCOVERY_MSG_PORT=str(10400 + 2 * slot), GZ_DISCOVERY_SRV_PORT=str(10401 + 2 * slot))
    log = open(f'{folder}.log', 'w')
    # A new session puts the launch and everything it starts into one process group.
    process = subprocess.Popen(command(folder, arguments), env=environment, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    return Job(name, process, log, time.time())


def stop(job):
    """End a run with everything it started."""
    if job.process.poll() is None:
        os.killpg(job.process.pid, signal.SIGINT)
        try:
            job.process.wait(20.0)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(job.process.pid, signal.SIGKILL)      # what is left, usually nothing
    except ProcessLookupError:
        pass
    job.process.wait()
    job.log.close()


def move_aside(folder):
    """Rename the recording and the log of a run that did not finish."""
    suffix = time.strftime('_interrupted_%Y%m%d_%H%M%S')
    folder.rename(f'{folder}{suffix}')
    log = Path(f'{folder}.log')
    if log.exists():
        log.rename(f'{folder}{suffix}.log')


def write_table(path, rows):
    """Write dicts as lines of a CSV file, with the columns of all of them."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def report(text):
    print(time.strftime('%H:%M:%S'), text, flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('experiments', help='YAML file with the runs')
    parser.add_argument('output', type=Path, help='folder for the recordings')
    parser.add_argument('--parallel', type=int, default=1, help='surveys at the same time')
    parser.add_argument('--time-limit', type=float, default=60.0,
                        help='real time after which a run is stopped [min]')
    parser.add_argument('--first-domain', type=int, default=60,
                        help='ROS_DOMAIN_ID of the first survey, the others follow')
    parser.add_argument('--dry-run', action='store_true', help='only show the commands')
    args = parser.parse_args()

    runs = read_runs(args.experiments, free_arguments())
    share = get_package_share_directory('vrx_gz')
    topics = yaml.safe_load(Path(share, 'config', 'survey_recording.yaml').read_text())
    output = args.output.expanduser().absolute()
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        lock = open(output / '.lock', 'w')
        try:        # the system removes the lock when this program ends
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'another run_surveys.py is using {output}')
    summary = {name: {'run': name, **summarize(output / name, topics)}
               for name in runs if (output / name).exists()}
    waiting = [name for name in runs
               if name not in summary or summary[name]['status'] not in ('finished', 'capsized')]
    if args.dry_run:
        for name in waiting:
            print(' '.join(command(output / name, runs[name])))
        return
    shutil.copy(args.experiments, output / time.strftime('experiments_%Y%m%d_%H%M%S.yaml'))
    report(f'{len(waiting)} runs to do, {len(runs) - len(waiting)} finished already')
    for name in waiting:
        if summary.pop(name, None):
            move_aside(output / name)
            report(f'{name}: did not finish, repeated')

    jobs = {}       # by slot, 0 to parallel - 1
    try:
        while waiting or jobs:
            for slot in range(args.parallel):
                if slot not in jobs and waiting:
                    name = waiting.pop(0)
                    jobs[slot] = start(name, output / name, runs[name], slot, args.first_domain)
                    report(f'{name}: started')
            for slot, job in list(jobs.items()):
                late = time.time() - job.started > 60.0 * args.time_limit
                if job.process.poll() is None and not late:
                    continue
                stop(jobs.pop(slot))
                minutes = (time.time() - job.started) / 60.0
                row = summary[job.name] = {'run': job.name,
                                           **summarize(output / job.name, topics)}
                write_table(output / 'summary.csv', summary.values())
                report(f'{job.name}: {row["status"]}{" (time limit)" if late else ""} after '
                       f'{minutes:.1f} min')
            time.sleep(1.0)
    finally:        # also after Ctrl-C
        for job in jobs.values():
            stop(job)
    write_table(output / 'summary.csv', summary.values())
    report(f'summary in {output / "summary.csv"}')
    others = [f'{name} ({row["status"]})' for name, row in summary.items()
              if row['status'] != 'finished']
    if others:
        report('not finished: ' + ', '.join(others))


if __name__ == '__main__':
    main()
