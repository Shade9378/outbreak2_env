"""Use library-backed BC to warm-start the recorded CleanRL actor architecture."""
import argparse
from dataclasses import dataclass,field
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import d3rlpy
from d3rlpy.algos import DiscreteBCConfig
from d3rlpy.constants import ActionSpace
from d3rlpy.dataset import MDPDataset,BasicTransitionPicker
from d3rlpy.models.encoders import EncoderFactory,register_encoder_factory
from d3rlpy.models.torch.encoders import Encoder
from tools.cleanrl_models import MapStateEncoder,make_agent
from tools.cleanrl_input_masks import restrict_to_pose
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard


class DoorBCEncoder(Encoder):
    def __init__(self,interface):
        super().__init__();self.features=MapStateEncoder(interface)
        boundary=SimpleNamespace(single_observation_space=SimpleNamespace(shape=(64,)),single_action_space=SimpleNamespace(n=interface['action_count']))
        head=upstream_module().Agent(boundary).actor
        self.hidden=nn.Sequential(*list(head.children())[:-1])
    def forward(self,x):return self.hidden(self.features(x))


@dataclass
class DoorBCEncoderFactory(EncoderFactory):
    interface:dict=field(default_factory=dict)
    def create(self,observation_shape):return DoorBCEncoder(self.interface)
    def create_with_action(self,*args,**kwargs):raise NotImplementedError('Discrete BC requires state-only encoder')
    @staticmethod
    def get_type():return 'outbreak_cleanrl_door_v1'


register_encoder_factory(DoorBCEncoderFactory)


class BalancedActionPicker(BasicTransitionPicker):
    def __call__(self,episode,index):
        labels=episode.actions[:episode.transition_count].reshape(-1)
        chosen=np.random.choice(np.unique(labels));candidates=np.flatnonzero(labels==chosen)
        return super().__call__(episode,int(np.random.choice(candidates)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demonstrations',type=Path,required=True)
    p.add_argument('--template',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--updates',type=int,default=500);p.add_argument('--pose-only',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    metadata=json.loads((a.demonstrations/'demonstrations.json').read_text())
    if metadata['status']!='complete' or not all(e['task_success'] for e in metadata['episodes']):raise ValueError('Successful exact-action demonstrations required')
    saved=torch.load(a.template,map_location='cpu',weights_only=True)
    if json.dumps(saved['interface'],sort_keys=True)!=json.dumps(metadata['interface'],sort_keys=True):raise ValueError('Teacher/checkpoint interface mismatch')
    metadata['interface']=saved['interface']
    data=np.load(a.demonstrations/'demonstrations.npz');ids=data['episode_ids'];held=int(ids.max());train=ids!=held;valid=~train
    if held<1:raise ValueError('Separate demonstration episode needed for validation')
    dataset=MDPDataset(observations=data['observations'][train],actions=data['actions'][train],rewards=np.zeros(int(train.sum()),np.float32),
        terminals=data['terminals'][train],transition_picker=BalancedActionPicker(),action_space=ActionSpace.DISCRETE,action_size=25)
    d3rlpy.seed(1)
    learner=DiscreteBCConfig(batch_size=64,learning_rate=3e-4,beta=.001,encoder_factory=DoorBCEncoderFactory(metadata['interface'])).create(device='cpu:0')
    learner.build_with_dataset(dataset)
    pose_columns=restrict_to_pose(learner.impl.modules.imitator._encoder.features,metadata['interface']) if a.pose_only else None
    losses=[];began=time.monotonic();status='running'
    try:
        for update in range(a.updates):
            guard.check()
            if time.monotonic()-began>600:raise TimeoutError('BC warm-start budget reached')
            result=learner.update(dataset.sample_transition_batch(64))
            if not all(np.isfinite(v) for v in result.values()):raise FloatingPointError('Nonfinite library BC update')
            if update%50==0:losses.append(dict(update=update+1,**{k:float(v) for k,v in result.items()}))
            if update%250==0:print(json.dumps(dict(update=update+1,**{k:float(v) for k,v in result.items()})),flush=True)
        prediction=learner.predict(data['observations'][valid]);labels=data['actions'][valid]
        agent_boundary=SimpleNamespace(single_observation_space=SimpleNamespace(shape=(data['observations'].shape[1],)),single_action_space=SimpleNamespace(n=25))
        torch.manual_seed(1);agent=make_agent(upstream_module().Agent,agent_boundary,metadata['interface'])
        policy=learner.impl.modules.imitator;encoder=policy._encoder
        agent.actor[0].load_state_dict(encoder.features.state_dict())
        for index in (0,2):agent.actor[1][index].load_state_dict(encoder.hidden[index].state_dict())
        agent.actor[1][4].load_state_dict(policy._fc.state_dict())
        with torch.no_grad():
            probe=torch.as_tensor(data['observations'][valid][:64]);export_logits=agent.actor(probe)
            delta=float((export_logits.log_softmax(-1)-policy(probe).logits).abs().max())
            ignored_delta=None
            if pose_columns is not None:
                changed=probe.clone();ignored=sorted(set(range(agent.actor[0].row*agent.actor[0].history))-set(pose_columns))
                changed[:,ignored]=torch.randn_like(changed[:,ignored])
                ignored_delta=float((agent.actor(changed)-export_logits).abs().max())
                if ignored_delta>1e-6:raise RuntimeError('Pose-only input ablation failed')
        if delta>1e-5:raise RuntimeError('BC/CleanRL transfer parity failed')
        optimizer=torch.optim.Adam(agent.parameters(),lr=saved['arguments']['learning_rate'],eps=1e-5)
        npstate=np.random.get_state()
        saved.update(agent=agent.state_dict(),optimizer=optimizer.state_dict(),global_step=0,updates=0,
            torch_rng=torch.get_rng_state(),cuda_rng=[],python_rng=random.getstate(),
            numpy_rng=(npstate[0],npstate[1].tolist(),npstate[2],npstate[3],npstate[4]))
        saved['configuration']['actor_warm_start']=dict(method='d3rlpy DiscreteBC',version=d3rlpy.__version__,
            scripted_teacher=True,demonstrations=str(a.demonstrations),supervised_updates=a.updates,fresh_critic=True,ppo_updates=0,
            dynamic_input_ablation='position, heading and their validity only' if a.pose_only else None,
            limitation='Fixed entrance route and reset slot3; not a general navigation policy')
        torch.save(saved,a.output/'warmstart.pt');learner.save(str(a.output/'library_bc.d3'));guard.check(force=True);status='complete'
        report=dict(status=status,library='d3rlpy',version=d3rlpy.__version__,updates=a.updates,scripted_teacher=True,
            training_samples=int(train.sum()),validation_samples=int(valid.sum()),held_out_episode=held,
            validation_action_agreement=float(np.mean(prediction.reshape(-1)==labels)),transfer_max_logprob_difference=delta,
            pose_only=a.pose_only,ignored_dynamic_input_max_difference=ignored_delta,
            per_action_accuracy={str(int(label)):float(np.mean(prediction.reshape(-1)[labels==label]==label)) for label in np.unique(labels)},
            losses=losses,wall_seconds=time.monotonic()-began,
            dataset_sha256=hashlib.sha256((a.demonstrations/'demonstrations.npz').read_bytes()).hexdigest(),
            limitation='Scripted-demonstration assisted actor; closed-loop learned-policy evaluation is still required. This is not unassisted PPO')
        (a.output/'warmstart.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    except BaseException as exc:
        (a.output/'warmstart.json').write_text(json.dumps(dict(status='failed',error=f'{type(exc).__name__}: {exc}',losses=losses),indent=2)+'\n');raise


if __name__=='__main__':main()
