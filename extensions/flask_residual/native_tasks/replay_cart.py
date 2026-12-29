"""Replay saved force commands in the bundled native MuJoCo cart model.

No learning repository, dm_control installation, tracker or action repair needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import mujoco
import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path(__file__).with_name('cartpole.xml'))
    parser.add_argument('--expected-executions', type=int, help='Default: all bundled queries; explicitly set for a smoke subset')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose a new output path; existing evidence is preserved')
    protocol = json.loads(args.queries.read_text())
    queries = {row['case']: row for row in protocol['queries']}
    if len(queries) != len(protocol['queries']):
        raise ValueError('Duplicate query identity')
    traces = [json.loads(line) for line in args.traces.read_text().splitlines()]
    expected = len(queries) if args.expected_executions is None else args.expected_executions
    if expected < 1 or len(traces) != expected:
        raise ValueError(f'Expected {expected} executions, received {len(traces)}')
    if len({row['case'] for row in traces}) != len(traces):
        raise ValueError('Duplicate command-trace identity')
    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    data = mujoco.MjData(model)
    gear = float(model.actuator_gear[0, 0])
    low, high = model.actuator_ctrlrange[0]*gear
    track_low, track_high = model.jnt_range[model.joint('slider').id]
    rows = []
    for trace in traces:
        query = queries[trace['case']]
        if not np.array_equal(query['start'], trace['initial']) or not np.array_equal(query['goal'], trace['goal']):
            raise ValueError('Changed benchmark endpoint')
        commands = np.asarray(trace['commands'], dtype=float)
        dt = float(trace['dt'])
        steps = round(dt/model.opt.timestep)
        if commands.ndim != 1 or not np.isfinite(commands).all() or np.any(commands < low) or np.any(commands > high):
            raise ValueError('Invalid native force command')
        if steps < 1 or abs(steps*model.opt.timestep-dt) > 1e-12:
            raise ValueError('Changed native clock')
        mujoco.mj_resetData(model, data)
        data.qpos[:] = trace['initial'][:2]
        data.qvel[:] = trace['initial'][2:]
        mujoco.mj_forward(model, data)
        def valid():
            return bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                        and track_low <= data.qpos[0] <= track_high)
        trajectory_valid = valid()
        begin = time.perf_counter()
        for command in commands:
            data.ctrl[0] = command/gear  # Unchanged native force-interface realization.
            for _ in range(steps):
                mujoco.mj_step(model, data)
                trajectory_valid = trajectory_valid and valid()
        delta = np.r_[data.qpos, data.qvel]-trace['goal']
        raw_error = float(np.linalg.norm(delta))
        delta[1] = (delta[1]+np.pi) % (2*np.pi)-np.pi
        task_error = float(np.linalg.norm(delta))
        rows.append(dict(case=trace['case'], native_goal_error=task_error,
                         native_goal_error_raw_l2=raw_error,
                         physical_success=bool(task_error < .1 and trajectory_valid),
                         strict_1e3_pass=bool(raw_error < 1e-3 and trajectory_valid),
                         native_constraints_valid=trajectory_valid,
                         steps=len(commands), command_hold_seconds=dt,
                         execution_wall_seconds=time.perf_counter()-begin))
    report = dict(engine='MuJoCo', version=mujoco.__version__, requested=len(queries),
                  executed=len(rows), native_successes=sum(row['physical_success'] for row in rows),
                  strict_1e3_successes=sum(row['strict_1e3_pass'] for row in rows),
                  worst_raw_endpoint_l2=max((row['native_goal_error_raw_l2'] for row in rows), default=None),
                  controller='none; unchanged saved native forces; no clipping or settling',
                  input_sha256={str(path): sha256(path) for path in [args.model, args.queries, args.traces]}, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ('rows', 'input_sha256')}))
    if not all(row['physical_success'] and row['strict_1e3_pass'] for row in rows):
        raise SystemExit('Execution qualification failed; evidence was saved')


if __name__ == '__main__':
    main()
