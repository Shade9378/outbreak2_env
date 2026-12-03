"""Compare controlled turns and forward movement at the frozen door-policy stall."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from tools.probe_door_stall import Session
from tools.storage_guard import StorageGuard


def pose(obs):
    row = obs[-7:]
    if not row[-1] or not row[-2]:
        raise RuntimeError('Invalid pose in controlled stall comparison')
    return dict(a=float(row[0]) * 1000, b=float(row[2]) * 1000,
                heading=math.atan2(float(row[3]), float(row[4])))


def prediction(session):
    with torch.no_grad():
        obs = torch.as_tensor(session.obs[None], dtype=torch.float32)
        probabilities = session.agent.actor(obs).softmax(-1)[0].tolist()
        value = float(session.agent.get_value(obs).item())
    return dict(probabilities=probabilities, value=value)


def trial(session, condition, branch):
    session.obs, session.info = session.env.reset()
    actor = session.actor(49)
    if actor['health'] != 450 or actor['type'] != 1 or not actor['stable']:
        raise RuntimeError('Reset did not restore the identified zombie')
    intervention = session.write_zombie_zero_hp(49) if condition == 'hp0_only' else None
    for _ in range(5):
        _, term, trunc = session.step(0)
        if term or trunc:
            raise RuntimeError('Unexpected reset-settling ending')
    still = 0
    prefix = []
    for index in range(64):
        before = pose(session.obs)
        model = prediction(session)
        action = int(np.argmax(model['probabilities']))
        _, term, trunc = session.step(action)
        after = pose(session.obs)
        moved = math.hypot(after['a'] - before['a'], after['b'] - before['b'])
        prefix.append(dict(action=action, pose=after, distance=session.info['task_distance'],
                           health=session.info['diagnostics']['player_health']))
        if term or trunc:
            raise RuntimeError('Policy ended before reproducing its stall')
        still = still + 1 if action == 1 and moved < .5 else 0
        if index >= 12 and still >= 5:
            break
    else:
        raise RuntimeError('Policy stall not reproduced within64 actions')
    if session.info['diagnostics']['player_health'] != 2000:
        raise RuntimeError('Damage confounded the stall prefix')
    start = pose(session.obs)
    start_distance = session.info['task_distance']
    before_model = prediction(session)
    reward_sum = 0.
    discount = 1.
    controls = []

    def act(action):
        nonlocal reward_sum, discount
        reward, term, trunc = session.step(action)
        reward_sum += discount * reward
        discount *= session.info['transition_discount']
        controls.append(dict(action=action, pose=pose(session.obs), reward=reward,
            distance=session.info['task_distance'], duration=session.info['total_elapsed_updates'],
            discount=session.info['transition_discount'], model_after=prediction(session),
            timing=[{key:phase.get(key) for key in ('updates','input_hold_updates','input_clock')}
                    for phase in session.info.get('semantic_phases',[])],
            health=session.info['diagnostics']['player_health']))
        if term or trunc:
            raise RuntimeError('Unexpected ending during controlled branch')

    turned = 0.
    if branch != 'forward':
        action = 3 if branch.startswith('right') else 2
        target = math.pi if branch == 'back180' else math.pi / 2
        fixed = {'left_once':1,'right_once':1,'right_twice':2}.get(branch)
        for _ in range(fixed or 40):
            old = pose(session.obs)['heading']
            act(action)
            new = pose(session.obs)['heading']
            change = math.atan2(math.sin(new - old), math.cos(new - old))
            if (action == 2 and change < -.001) or (action == 3 and change > .001):
                raise RuntimeError('Observed turn sign contradicts verified controls')
            turned += change
            if fixed is None and abs(turned) >= target:
                break
        else:
            if fixed is None:raise RuntimeError('Turn did not complete within40 pulses')
    for _ in range(3):
        act(1)
    end = pose(session.obs)
    after_model = prediction(session)
    movement_result = dict(displacement=math.hypot(end['a'] - start['a'], end['b'] - start['b']),
        start_distance=start_distance, end_distance=session.info['task_distance'],
        distance_improvement=start_distance - session.info['task_distance'],
        turn_degrees=turned * 180 / math.pi,
        bootstrap_estimate=reward_sum + discount * after_model['value'])
    for _ in range(23):
        session.step(0)
    zombie = session.actor(49)
    return dict(condition=condition, branch=branch, intervention=intervention,
        prefix=prefix, start=start, end=end, before_model=before_model, after_model=after_model,
        controls=controls, movement=movement_result, zombie_after=zombie,
        final_player_health=session.info['diagnostics']['player_health'],
        verified_deallocation=not bool(zombie['allocated']),
        caveat='HP0 alone is not a verified kill; critic bootstrap estimate is not known true route value')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conditions',nargs='+',choices=('normal','hp0_only'),default=['normal','hp0_only'])
    parser.add_argument('--cases',nargs='+',choices=('forward','left90','right90','back180','left_once','right_once','right_twice'),
                        default=['forward','left90','right90','back180'])
    args = parser.parse_args()
    guard = StorageGuard(args.output)
    guard.check(force=True)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path('derived/training/door_transfer_1x_20261126/training/candidate_00000024.pt')
    session = Session(checkpoint, args.output, guard)
    result = dict(status='running', training=False, trials=[])
    try:
        session.open()
        for condition in args.conditions:
            for branch in args.cases:
                data = trial(session, condition, branch)
                result['trials'].append(data)
                (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
                print(json.dumps(dict(condition=condition, branch=branch, movement=data['movement'],
                    health=data['final_player_health'], zombie_health=data['zombie_after']['health'],
                    zombie_action=[data['zombie_after'][key] for key in ('category','action','phase')])), flush=True)
        result['status'] = 'complete'
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        session.close()
        result['source_unchanged'] = {key: hashlib.sha256(Path(session.manifest[key]).read_bytes()).hexdigest() == value
                                    for key, value in session.source_hashes.items()}
        result['storage_guard'] = guard.report()
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
