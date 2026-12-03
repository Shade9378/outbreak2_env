"""Replay historical reward identities and frozen critic predictions without learning."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    root=Path('derived/training/door_five_actions_20261126/training');checkpoint=root/'last.pt'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    interface=saved['interface'];agent=upstream_module().Agent(SimpleNamespace(single_observation_space=SimpleNamespace(shape=(28,)),single_action_space=SimpleNamespace(n=5)))
    agent.load_state_dict(saved['agent']);agent.eval()
    calibration=json.loads(Path('derived/verification/navigation_audit_20261126/before/calibration.json').read_text())
    before=np.asarray([r['observation_before'] for r in calibration['rows']],np.float32)
    after=np.asarray([r['observation_after'] for r in calibration['rows']],np.float32)
    with torch.no_grad():v=agent.get_value(torch.tensor(before)).ravel().numpy();nv=agent.get_value(torch.tensor(after)).ravel().numpy()
    probes=[]
    for i,row in enumerate(calibration['rows']):
        d=lambda p:math.hypot(p[0]-13190,p[2]-14700)
        phi=-.5*min(d(row['before']['position'])/4000,1);next_phi=-.5*min(d(row['after']['position'])/4000,1)
        discount=.999**(row['info']['total_elapsed_updates']/30);reward=discount*next_phi-phi
        probes.append(dict(speed=row['speed'],duration=row['duration'],action=row['action'],reward=reward,
            value=float(v[i]),next_value=float(nv[i]),phi=phi,td_error=reward+discount*float(nv[i])-float(v[i]),
            theoretical_td_if_value_equals_minus_phi=reward+discount*(-next_phi)-(-phi)))
    counts=collections.Counter();max_reconstruction_error=0.;distances=[]
    segments=sorted(root.glob('steps.jsonl*'),key=lambda p:0 if p.name=='steps.jsonl' else int(p.suffix[1:]),reverse=True)
    for segment in segments:
        for line in segment.open():
            guard.check();r=json.loads(line)
            if r.get('kind')!='policy_step':continue
            counts['steps']+=1;info=r['info'];terms=info['reward_terms'];distance=info['task_distance'];discount=info['transition_discount']
            if terms['base']==0:counts['zero_base_reward']+=1
            if distance is not None:
                phi=-.5*min(distance/4000,1)
                if distances and abs(distance-distances[-1])<1e-5 and r['reward']>0:counts['stationary_positive_shaping']+=1
                if distance>=4000:counts['at_or_beyond_potential_cap']+=1
                distances.append(distance)
            error=abs(r['reward']-terms['discounted_base']-terms['potential_shaping']);max_reconstruction_error=max(error,max_reconstruction_error)
            if r.get('terminated') or r.get('truncated'):distances=[]
    results=dict(status='complete',training=False,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        legacy_interface=interface,logged_reward_counts=dict(counts),reward_decomposition_max_error=max_reconstruction_error,
        critic_probes=probes,critic_probe_mean_abs_td=float(np.mean([abs(r['td_error']) for r in probes])),
        theoretical_cancellation_max_abs_td=max(abs(r['theoretical_td_if_value_equals_minus_phi']) for r in probes),
        limitation='Critic probes use recorded calibration poses, not original on-policy rollout observations; exact cancellation is an analytic counterexample, not proof of the exclusive empirical cause')
    (a.output/'credit.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({k:v for k,v in results.items() if k not in ('legacy_interface','critic_probes')}))


if __name__=='__main__':main()
