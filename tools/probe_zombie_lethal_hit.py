"""Test a normal damage event after a guarded private zombie-health reduction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.environment.pcsx2_backend import Field
from src.environment.semantic_actions import SemanticActionEnv
from tools.diagnose_door_stall import pose, prediction
from tools.probe_door_stall import Session
from tools.storage_guard import StorageGuard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    guard=StorageGuard(args.output);guard.check(force=True)
    args.output.mkdir(parents=True,exist_ok=False)
    session=Session(Path('derived/training/door_transfer_1x_20261126/training/candidate_00000024.pt'),args.output,guard)
    result=dict(status='running',training=False,attempts=[])
    try:
        session.open()
        result['initial_zombie']=session.actor(49)
        for _ in range(20):
            _,term,trunc=session.step(int(np.argmax(prediction(session)['probabilities'])))
            if term or trunc:raise RuntimeError('Unexpected prefix ending')
        for _ in range(2):session.step(3)
        for _ in range(3):session.step(1)
        result['player_pose']=pose(session.obs)
        result['equipped']=session.active(lambda:session.client.read([Field('entry',0x4C6A9C,'u8')]))
        result['intervention']=session.write_zombie_health(49,1)
        semantic=session.env
        while not isinstance(semantic,SemanticActionEnv):semantic=semantic.env
        attack=next(i for i,row in enumerate(semantic.catalog['actions']) if row['name']=='attack_auto_attempt')
        for index in range(3):
            _,_,term,trunc,info=session.active(lambda:semantic.step(np.int64(attack)))
            trace=[]
            for _ in range(23):
                session.step(0)
                trace.append(session.actor(49))
            actor=trace[-1]
            result['attempts'].append(dict(index=index,ready_result=info.get('ready_attempt_result'),
                player_action=info['diagnostics'].get('player_action'),trace=trace,
                player_health=session.info['diagnostics']['player_health']))
            if term or trunc or all(row['stable'] and not row['allocated'] for row in trace[-5:]):break
        result['status']='complete'
        result['deallocation_verified']=all(row['stable'] and not row['allocated']
                                            for row in result['attempts'][-1]['trace'][-5:])
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        session.close()
        result['source_unchanged']={key:hashlib.sha256(Path(session.manifest[key]).read_bytes()).hexdigest()==value
                                    for key,value in session.source_hashes.items()}
        result['storage_guard']=guard.report()
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({key:value for key,value in result.items() if key not in ('attempts','storage_guard')}),flush=True)


if __name__=='__main__':main()
