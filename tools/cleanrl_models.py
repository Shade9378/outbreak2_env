"""Observation encoders attached to the pinned CleanRL policy/value heads."""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn


class MapStateEncoder(nn.Module):
    def __init__(self,interface):
        super().__init__();self.layout=interface['layout'];self.history=self.layout['history']
        self.row=self.layout['dynamic_size']+self.layout['pixel_size'];self.branches=nn.ModuleDict();self.indices={}
        cursor=0;groups={}
        for name,shape in sorted(self.layout['dynamic_shapes'].items()):
            size=int(np.prod(shape));group=('enemies' if name in ('enemies','enemy_mask','enemy_types') else
                'items' if name in ('items','item_mask') else 'doors' if name in ('doors','door_valid') else
                'inventory' if name.startswith('inventory') else 'identities' if name=='player_categories' else
                'pose' if name in ('heading_sincos','virus_percentage') else 'player')
            groups.setdefault(group,[]).extend(frame*self.row+i for frame in range(self.history) for i in range(cursor,cursor+size))
            cursor+=size
        for name,indices in groups.items():
            key='branch_'+name
            self.register_buffer('idx_'+name,torch.tensor(indices,dtype=torch.long));self.indices[key]='idx_'+name
            self.branches[key]=nn.Sequential(nn.Linear(len(indices),64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.LayerNorm(32),nn.Tanh())
        width=len(groups)*32;self.map_offset=None;self.map_shape=None
        static_cursor=self.row*self.history
        context_indices=[]
        for name,shape in sorted(self.layout['static_shapes'].items()):
            if name=='map':self.map_offset=static_cursor;self.map_shape=tuple(shape)
            else:context_indices.extend(range(static_cursor,static_cursor+int(np.prod(shape))))
            static_cursor+=int(np.prod(shape))
        if context_indices:
            self.register_buffer('context_indices',torch.tensor(context_indices,dtype=torch.long))
            self.context_net=nn.Sequential(nn.Linear(len(context_indices),32),nn.LayerNorm(32),nn.Tanh());width+=32
        if self.map_shape:
            self.map_net=self.image_branch(self.map_shape[0]);width+=32
        if self.layout['pixel_size']:
            self.register_buffer('pixel_indices',torch.tensor([frame*self.row+self.layout['dynamic_size']+i for frame in range(self.history) for i in range(3072)],dtype=torch.long))
            self.pixel_net=self.image_branch(self.history);width+=32
        self.fusion=nn.Sequential(nn.Linear(width,64),nn.LayerNorm(64),nn.Tanh())

    @staticmethod
    def image_branch(channels):
        return nn.Sequential(nn.Conv2d(channels,8,3,padding=1),nn.GroupNorm(2,8),nn.SiLU(),
            nn.Conv2d(8,16,3,stride=2,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(256,32),nn.LayerNorm(32),nn.Tanh())

    def forward(self,x):
        outputs=[branch(x.index_select(-1,getattr(self,self.indices[name]))) for name,branch in self.branches.items()]
        if self.map_shape:
            size=int(np.prod(self.map_shape));image=x[:,self.map_offset:self.map_offset+size].reshape(-1,*self.map_shape)
            outputs.append(self.map_net(image))
        if self.layout['pixel_size']:outputs.append(self.pixel_net(x.index_select(-1,self.pixel_indices).reshape(-1,self.history,48,64)))
        if hasattr(self,'context_net'):outputs.append(self.context_net(x.index_select(-1,self.context_indices)))
        return self.fusion(torch.cat(outputs,-1))


def make_agent(cls,envs,interface=None):
    interface=interface or getattr(getattr(envs,'env',None),'interface',{})
    if interface.get('encoder','legacy')=='legacy':return cls(envs)
    if interface['encoder']!='map_state_v1':raise ValueError('Unknown checkpoint encoder')
    torch.backends.cudnn.enabled=False
    boundary=SimpleNamespace(single_observation_space=SimpleNamespace(shape=(64,)),single_action_space=envs.single_action_space)
    agent=cls(boundary)
    agent.critic=nn.Sequential(MapStateEncoder(interface),agent.critic)
    name='actor' if hasattr(agent,'actor') else 'actor_mean'
    setattr(agent,name,nn.Sequential(MapStateEncoder(interface),getattr(agent,name)))
    return agent
