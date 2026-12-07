"""Measure black-bowl movement on archived discordant action pairs, without model inference or rendering.

Run with the existing LIBERO Python environment. Example from the repository root:
    python replay_discordant.py . --out paired_replay
"""
import argparse
import codecs
import csv
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


def blind_inputs(repo):
    import numpy as np

    base = repo / 'intent_study/results'
    selected = []
    for task, state in itertools.product(range(3), range(10)):
        records = []
        for condition in ('direct', 'indirect'):
            folder = base / f'task{task}_state{state:02d}_{condition}'
            row = json.loads((folder / 'result.json').read_bytes())
            records.append((folder, row))
        if records[0][1]['bowl_on_plate'] == records[1][1]['bowl_on_plate']:
            continue
        if records[0][1]['initial_sim_state_sha256'] != records[1][1]['initial_sim_state_sha256']:
            raise ValueError('Historical pair starts differ')
        selected.extend(records)
    if len(selected) != 24:
        raise ValueError(f'Expected 24 historical trajectories, got {len(selected)}')
    random.Random(425).shuffle(selected)
    inputs, scoring_key = [], {}
    for i, (folder, row) in enumerate(selected, start=1):
        identifier = f'R{i:02d}'
        actions = np.load(folder / 'executed_actions.npy', allow_pickle=False)
        if actions.shape != (row['steps'], 7) or not np.isfinite(actions).all():
            raise ValueError(f'Invalid actions for {identifier}')
        inputs.append((row['task_id'], row['initial_state_index'], identifier, actions))
        scoring_key[identifier] = row
    return inputs, scoring_key


def first_sustained(flags, count=3):
    run = 0
    for step, active in enumerate(flags, start=1):
        run = run + 1 if active else 0
        if run == count:
            return step - count + 1
    return None


def score_bowl(z0, samples):
    heights = [z - z0 for z, _ in samples]
    result = {'peak_rise_cm': round(100 * max(heights), 3)}
    for threshold_cm in (2, 3, 5):
        threshold = threshold_cm / 100
        elevated = [height >= threshold for height in heights]
        grasped_and_elevated = [height >= threshold and grasped for height, (_, grasped) in zip(heights, samples)]
        result[f'elevated_{threshold_cm}cm_step'] = first_sustained(elevated)
        result[f'grasp_lift_{threshold_cm}cm_step'] = first_sustained(grasped_and_elevated)
    result['contact_step'] = first_sustained([contact for _, contact in samples])
    return result


def measure(env, init, actions):
    env.seed(0)
    env.reset()
    env.set_init_state(init)
    for _ in range(10):
        observation, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    if any('image' in key for key in observation) or env.env.has_renderer or env.env.has_offscreen_renderer:
        raise ValueError('Replay must run without images or rendering')
    start = hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()
    domain = env.env
    goal, = domain.parsed_problem['goal_state']
    if [part.lower() for part in goal] != ['on', 'akita_black_bowl_1', 'plate_1']:
        raise ValueError(f'Unexpected task goal {goal}')
    names = sorted(name for name in domain.objects_dict if name.startswith('akita_black_bowl_'))
    if names != ['akita_black_bowl_1', 'akita_black_bowl_2']:
        raise ValueError(f'Unexpected black bowls {names}')
    body_ids = [domain.obj_body_id[name] for name in names]
    grasp_geoms = [domain.objects_dict[name].contact_geoms for name in names]
    gripper = domain.robots[0].gripper
    data = env.sim.data
    baseline_z = [float(data.body_xpos[idx, 2]) for idx in body_ids]
    samples = [[], []]
    first_goal = None
    for step, action in enumerate(actions, start=1):
        _, _, done, _ = env.step(action.tolist())
        for j in range(2):
            samples[j].append((float(data.body_xpos[body_ids[j], 2]), domain._check_grasp(gripper, grasp_geoms[j])))
        if done and first_goal is None:
            first_goal = step
    result = {'start_hash': start, 'first_goal_step': first_goal, 'steps': len(actions)}
    for role, z0, seq in zip(('target', 'other'), baseline_z, samples):
        result.update({f'{role}_{k}': v for k, v in score_bowl(z0, seq).items()})
    return result


def replay(inputs):
    import numpy as np
    import torch
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    # CPU library deserialization only. Rendering and camera observations are both disabled.
    torch.set_num_threads(1)
    np.random.seed(7)
    random.seed(7)
    suite = benchmark.get_benchmark_dict()['libero_spatial']()
    rows = []
    for task in range(3):
        if not any(item[0] == task for item in inputs):
            continue
        with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                               type(np.dtype(np.float64)), codecs.encode]):
            states = suite.get_task_init_states(task)
        env = ControlEnv(bddl_file_name=suite.get_task_bddl_file_path(task), use_camera_obs=False,
                         has_renderer=False, has_offscreen_renderer=False, camera_heights=256, camera_widths=256)
        try:
            for scene, state, identifier, actions in inputs:
                if scene == task:
                    row = measure(env, states[state], actions)
                    rows.append(dict(blind_id=identifier, task_id=task, state=state, **row))
                    print('Measured', identifier, flush=True)
        finally:
            env.close()
    return rows


def unblind(rows, key):
    if len(rows) != len(key):
        raise ValueError('Missing replay')
    for row in rows:
        old = key[row['blind_id']]
        expected_step = old['steps'] if old['bowl_on_plate'] else None
        if (row['start_hash'], row['first_goal_step']) != (old['initial_sim_state_sha256'], expected_step):
            raise ValueError(f"Replay audit failed for {row['blind_id']}: state match="
                             f"{row['start_hash'] == old['initial_sim_state_sha256']}, "
                             f"first goal={row['first_goal_step']} vs {expected_step}.")
        row.update(condition=old['condition'], bowl_on_plate=old['bowl_on_plate'])
    summaries = {}
    for condition in ('direct', 'indirect'):
        group = [row for row in rows if row['condition'] == condition]
        sensitivity = {}
        for threshold in (2, 3, 5):
            counts = Counter()
            for row in group:
                target, other = [row[f'{role}_grasp_lift_{threshold}cm_step'] is not None for role in ('target', 'other')]
                counts['both' if target and other else 'target_only' if target else 'other_only' if other else 'neither'] += 1
            sensitivity[str(threshold)] = dict(counts)
        rise_counts = {str(cm): {role: sum(r[f'{role}_elevated_{cm}cm_step'] is not None for r in group)
                                 for role in ('target', 'other')} for cm in (2, 3, 5)}
        peak_target = [r['target_peak_rise_cm'] for r in group]
        summaries[condition] = dict(episodes=len(group), goal=sum(r['bowl_on_plate'] for r in group),
                                    elevated_bowl_counts_by_threshold_cm=rise_counts,
                                    peak_target_rise_range_cm=[min(peak_target), max(peak_target)],
                                    grasp_lift_counts_by_threshold_cm=sensitivity)
    return dict(trajectories=len(rows), pairs=len(rows) // 2, matching_initial_state_hashes=len(rows),
                matching_first_goal_times=len(rows), summaries=summaries,
                elevation_definition='The black bowl root body rises >=3 cm above its post-settle baseline '
                                     'for 3 consecutive sampled 20 Hz control ticks, regardless of pad contact.',
                grasp_lift_definition='The same elevation condition with both fingerpads simultaneously contacting '
                                      'that bowl on each of the three ticks. Sensitivity computed at 2 and 5 cm. '
                                      'Other refers to the second black bowl only.',
                sampling='Only archived pairs discordant for the bowl-on-plate endpoint under the original wrapper. '
                         'The geometry scoring pass receives opaque IDs, actions and scene IDs; condition is joined after measurement. '
                         'Positions and contacts are simulator measurements. No human video ratings or new policy decisions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--worker-ids', nargs='+', help=argparse.SUPPRESS)
    parser.add_argument('--worker-file', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[var] = '1'
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', LIBERO_CONFIG_PATH=str(repo / '.libero'),
                      MPLCONFIGDIR=str(out / '.mpl-cache'), NUMBA_CACHE_DIR=str(out / '.numba-cache'))
    sys.path.insert(0, str(repo / 'LIBERO'))
    inputs, scoring_key = blind_inputs(repo)
    if args.worker_ids:
        measured = replay([entry for entry in inputs if entry[2] in args.worker_ids])
        args.worker_file.write_text(json.dumps(measured), encoding='utf-8')
        return
    # Release MuJoCo's native resources between small batches on Windows, as the policy runner does.
    identifiers = [entry[2] for entry in sorted(inputs, key=lambda entry: entry[0])]
    rows = []
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        batch_file = Path(temporary) / 'batch.json'
        for offset in range(0, len(identifiers), 4):
            subprocess.run([sys.executable, '-B', '-u', __file__, str(repo), '--out', str(out),
                            '--worker-file', str(batch_file), '--worker-ids', *identifiers[offset:offset+4]], check=True)
            rows.extend(json.loads(batch_file.read_bytes()))
    summary = unblind(rows, scoring_key)
    with (out / 'paired_replay.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r['task_id'], r['state'], r['condition'])))
    (out / 'replay_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
