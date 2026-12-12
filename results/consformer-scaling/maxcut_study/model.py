"""Use the fork model in training and the same masked attention on GSET neighbor lists."""
import math
import torch
from torch.nn import functional as F
from cpmpy.consformer.model.consformer import build_consformer, get_hyperparameters


def make_model(device, small=False):
    args=dict(hidden_size=24 if small else 128, layer_count=1 if small else 4, head_count=3,
              subset_threshold=0.0, dropout=0.1, ape_dim=1, rpe='mask', domain_encoding='no')
    return build_consformer(get_hyperparameters(2,args)).to(device)


def initial(batch,n,device):
    return F.one_hot(torch.randint(2,(batch,n),device=device),2).float()


def neighborhoods(n,edges,device):
    # Include the same attention self-connections as the dense model. Never score those loops.
    adjacent=[[u] for u in range(n)]
    for u,v in edges[:2].T.tolist():
        adjacent[u].append(v)
        adjacent[v].append(u)
    groups={}
    for u,row in enumerate(adjacent):
        width=1 << (len(row)-1).bit_length()
        groups.setdefault(width,[]).append(u)
    output=[]
    for width,vertices in sorted(groups.items()):
        for start in range(0,len(vertices),max(1,8192//width)):
            ids=vertices[start:start+max(1,8192//width)]
            neighbors=torch.full((len(ids),width),-1,dtype=torch.long)
            for i,u in enumerate(ids):
                row=sorted(adjacent[u])
                neighbors[i,:len(row)]=torch.tensor(row)
            output.append((torch.tensor(ids,device=device), neighbors.clamp_min(0).to(device),
                           (neighbors<0).to(device)))
    return output


def sparse_logits(net,state,groups):
    active=torch.ones(state.shape[:2],dtype=torch.bool,device=state.device)
    x=net.embedding_layer(state)
    x=net.embedding_mixer(x,net.mask_embedding,net._get_pos_embedding(x),active,None)
    for block in net.transformer_blocks:
        att=block.attn
        z=block.norm1(x)
        b,n,_=z.shape
        shape=(b,n,att.head_count,att.tf_hidden_size)
        q,k,v=(linear(z).reshape(shape) for linear in (att.Q,att.K,att.V))
        result=torch.empty_like(q)
        for ids,neighbors,padding in groups:
            energy=torch.einsum('bihd,bijhd->bijh',q[:,ids],k[:,neighbors]) / math.sqrt(att.tf_hidden_size)
            probs=energy.masked_fill(padding[None,:,:,None],-torch.inf).softmax(dim=2)
            result[:,ids]=torch.einsum('bijh,bijhd->bihd',probs,v[:,neighbors])
        x=x+att.projection(result.flatten(2))
        x=x+block.ffn(block.norm2(x))
    return net.head(x)


def sparse_step(net,state,groups):
    return F.gumbel_softmax(sparse_logits(net,state,groups),tau=net.tau,hard=False,dim=-1)
