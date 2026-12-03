"""Inspect the door stall and bounded private-instance zombie interventions."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import numpy as np
import psutil
import torch

from src.environment.pcsx2_backend import Field
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed, start_instance, stop_instance

POOL = 0x44DE90
STRIDE = 0xDB0


def actor_fields(slot):
    if not isinstance(slot,int) or isinstance(slot,bool) or not 0<=slot<50:
        raise ValueError('Enemy slot must be0..49')
    base = POOL + slot * STRIDE
    layout = [('allocated', 0, 'u8'), ('type', 3, 'u8'), ('pool_id', 6, 'u8'),
              ('category', 8, 'u8'), ('action', 9, 'u8'), ('phase', 10, 'u8'),
              ('handler', 0x14, 'u32'), ('target', 0x24, 'u32'),
              ('a', 0x38, 'f32'), ('height', 0x3C, 'f32'), ('b', 0x40, 'f32'),
              ('health', 0x540, 'i16')]
    fields = [Field(name, base + offset, kind) for name, offset, kind in layout]
    fields += [Field(name + '_guard', base + offset, kind) for name, offset, kind in layout[:3]]
    fields.append(Field('handler_guard', base + 0x14, 'u32'))
    return fields


class Session:
    def __init__(self, checkpoint, output, guard):
        self.saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.output = output
        self.guard = guard
        self.manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
        self.process = self.env = None
        self.started = time.monotonic()
        self.source_hashes = {key: hashlib.sha256(Path(self.manifest[key]).read_bytes()).hexdigest()
                              for key in ('source_settings', 'source_save')}

    def open(self):
        self.process = start_instance(self.manifest, unlimited=configure_speed(self.manifest, 1))
        self.config = json.loads(Path(self.manifest['environment_config']).read_text())
        if self.config['port'] != 28111 or self.config.get('input_backend') != 'local_shared':
            raise ValueError('Require dedicated private PINE and process-local input')
        for key in ('learning_objective', 'pose_only', 'navigation_door_only', 'semantic_timing', 'interaction_clock'):
            if key in self.saved['configuration']['environment']:
                self.config[key] = copy.deepcopy(self.saved['configuration']['environment'][key])
        self.env = make_factory(self.config, action_set='semantic', encoder='legacy')()
        if self.env.interface != self.saved['interface']:
            raise ValueError('Stall probe checkpoint interface mismatch')
        torch.set_num_threads(1)
        self.agent = upstream_module().Agent(SimpleNamespace(
            single_observation_space=self.env.observation_space, single_action_space=self.env.action_space))
        self.agent.load_state_dict(self.saved['agent'])
        self.agent.eval()
        self.client = self.env.unwrapped.backend.client
        self.obs, self.info = self.env.reset()
        return self

    def check(self):
        self.guard.check()
        if Path('STOP_POLICY').exists() or time.monotonic() - self.started > 300:
            raise TimeoutError('Stall probe wall/operator budget')

    def active(self, function):
        self.check()
        self.env.clock.resume()
        try:
            return function()
        finally:
            self.env.clock.freeze()

    def actor(self, slot):
        data = self.active(lambda: self.client.read(actor_fields(slot)))
        data['slot'] = slot
        data['base'] = POOL + slot * STRIDE
        data['stable'] = all(data[key] == data[key + '_guard']
                             for key in ('allocated', 'type', 'pool_id', 'handler'))
        return data

    def survey(self):
        fields = []
        for slot in range(50):
            fields.extend(Field(f'{slot}_{field.name}', field.address, field.kind) for field in actor_fields(slot))
        data = self.active(lambda: self.client.read(fields))
        actors = []
        for slot in range(50):
            row = {field.name: data[f'{slot}_{field.name}'] for field in actor_fields(slot)}
            if row['allocated']:
                row.update(slot=slot, base=POOL + slot * STRIDE,
                    stable=all(row[key] == row[key + '_guard'] for key in ('allocated', 'type', 'pool_id', 'handler')))
                actors.append(row)
        return actors

    def write_zombie_zero_hp(self, slot):
        return self.write_zombie_health(slot,0)

    def write_zombie_health(self, slot, health):
        if health not in (0,1):raise ValueError('Diagnostic target health must be0 or1')
        owned = self.config['owned_process']
        process = psutil.Process(owned['pid'])
        if process.pid != self.process.pid or abs(process.create_time() - owned['created']) > .01:
            raise RuntimeError('Private process identity changed')
        if Path(process.exe()).resolve() != Path(owned['executable']).resolve():
            raise RuntimeError('Private executable identity changed')
        before = self.actor(slot)
        if (not before['stable'] or not before['allocated'] or before['type'] != 1
                or before['handler'] != 0x6C69D0 or before['pool_id'] != slot
                or before['target'] != 0x4C5E10):
            raise ValueError('Require a coherent allocated human-zombie actor and known handler')
        if not 0 < before['health'] <= 20000:
            raise ValueError('Require a living positive-health zombie for this targeted test')
        def apply():
            if self.client.game_id() != 'SLUS-20984':
                raise RuntimeError('Wrong game identity')
            current = self.client.read(actor_fields(slot))
            if any(current[key] != before[key] for key in ('allocated', 'type', 'pool_id', 'handler')):
                raise RuntimeError('Zombie identity changed before intervention')
            response = self.client._request(struct.pack('<BIH', 5, before['base'] + 0x540, health))
            if response:
                raise RuntimeError('Unexpected PINE health-write response')
        self.active(apply)
        return dict(before=before, after=self.actor(slot), address=before['base'] + 0x540,
                    value=health, scope='private zombie health only; not proof of death')

    def step(self, action):
        self.check()
        self.obs, reward, term, trunc, self.info = self.env.step(np.int64(action))
        return reward, term, trunc

    def close(self):
        try:
            if self.env is not None:
                self.env.close()
        finally:
            if self.process is not None:
                stop_instance(self.process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('derived/training/door_transfer_1x_20261126/training/candidate_00000024.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--zero-zombie-slot', type=int)
    args = parser.parse_args()
    if args.zero_zombie_slot is not None and not 0 <= args.zero_zombie_slot < 50:
        parser.error('Zombie slot must be0..49')
    guard = StorageGuard(args.output)
    guard.check(force=True)
    args.output.mkdir(parents=True, exist_ok=False)
    session = Session(args.checkpoint, args.output, guard)
    result = dict(status='running', training=False, synthetic=False)
    try:
        session.open()
        result['initial_actors'] = session.survey()
        if args.zero_zombie_slot is not None:
            result['intervention'] = session.write_zombie_zero_hp(args.zero_zombie_slot)
            result['lifecycle'] = []
            for step in range(30):
                _, term, trunc = session.step(0)
                result['lifecycle'].append(dict(step=step, actor=session.actor(args.zero_zombie_slot),
                    player_health=session.info['diagnostics']['player_health']))
                if term or trunc:
                    raise RuntimeError('Unexpected ending while validating zombie intervention')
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
        print(json.dumps({key: value for key, value in result.items() if key not in ('lifecycle', 'storage_guard')}), flush=True)


if __name__ == '__main__':
    main()
