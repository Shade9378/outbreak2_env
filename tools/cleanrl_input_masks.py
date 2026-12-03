"""Optional dynamic-input ablations preserved during actor training."""
import numpy as np
import torch


def restrict_to_pose(features,interface):
    layout=interface['layout'];row=layout['dynamic_size']+layout['pixel_size'];cursor=0;allowed=set()
    for name,shape in sorted(layout['dynamic_shapes'].items()):
        size=int(np.prod(shape))
        columns=(0,1,2,5) if name in ('player','player_valid') else range(size) if name=='heading_sincos' else ()
        for frame in range(layout['history']):allowed.update(frame*row+cursor+i for i in columns)
        cursor+=size
    for key,buffer in features.indices.items():
        layer=features.branches[key][0]
        keep=torch.tensor([int(i) in allowed for i in getattr(features,buffer)],dtype=layer.weight.dtype)[None,:]
        with torch.no_grad():layer.weight.mul_(keep)
        layer.weight.register_hook(lambda grad,mask=keep:grad*mask.to(grad.device))
    return sorted(allowed)
