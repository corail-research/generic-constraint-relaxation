"""Constraint-neighbor Sudoku GNN and recurrent RUN-CSP coloring baseline."""
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from cpmpy.consformer.model import consformer as model_factory
from cpmpy.consformer.model.consformer import build_consformer, get_hyperparameters
from cpmpy.consformer.sudoku import build_sudoku_N
from cpmpy.transformations.normalize import toplevel_list
from compiled import CompiledLoss, CompiledColorings, compile_model

class NeighborMessages(nn.Module):
    """Transform each source node and average its messages at neighboring variables."""

    def __init__(self, embedding_size, hidden_size, head_count, dropout, rpe):
        super().__init__()
        if rpe != "mask":
            raise ValueError("The GNN uses the CPMpy constraint graph.")
        # Match the two projections' parameter budget to the reference Q/K/V and output maps.
        message_width = 2 * head_count * hidden_size
        self.messages = nn.Sequential(nn.Linear(embedding_size, message_width), nn.GELU(),
                                      nn.Linear(message_width, hidden_size))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, rpe, log_attn=False, padding_mask=None):
        neighbors = ~rpe
        if padding_mask is not None:
            neighbors = neighbors & ~padding_mask.unsqueeze(1) & ~padding_mask.unsqueeze(2)
        weights = neighbors.to(x.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1)
        output = self.dropout(weights @ self.messages(x))
        if log_attn:
            return output, weights.unsqueeze(1)
        return output


@contextmanager
def gnn_backbone():
    constructor = partial(model_factory.ConsFormer, attention=NeighborMessages)
    with patch.object(model_factory, "ConsFormer", constructor):
        yield


class Sudoku:
    def __init__(self,device,smoke,box=3):
        self.device=device
        self.box=box
        self.k=k=box**2
        model=build_sudoku_N(box)
        self.instance=compile_model(model)
        assert self.instance.var_count==k*k and set(self.instance.edges)=={"!="}
        self.edge_count=sum(len(v["lhs"]) for v in self.instance.edges["!="].values())
        self.adj=self.instance.base_global_adj_matrix.to(device).bool()
        assert (self.adj.sum(-1)==3*k-2*box-1).all()
        by_name={v.name: i for i,v in enumerate(self.instance.var_list)}
        self.units=torch.tensor([[by_name[v.name] for v in unit.args] for unit in toplevel_list(model.constraints)],device=device)
        assert self.units.shape==(3*k,k) and self.edge_count==k*k*(3*k-2*box-1)//2
        self.compiled=CompiledLoss([self.instance],self.edge_count)
        with gnn_backbone():
            self.net=build_consformer(get_hyperparameters(k,dict(ape_dim=2,rpe="mask",hidden_size=24 if smoke else 128,
                        layer_count=1 if smoke else 7,head_count=3,subset_threshold=.5,dropout=.1))).to(device)

    def prepare(self,boards):
        return boards,boards==0

    def initial(self,batch):
        boards,free=batch
        random=torch.randint(1,self.k+1,boards.shape,device=self.device)
        return F.one_hot(torch.where(free,random,boards).long()-1,self.k).float()

    def advance(self,batch,state):
        boards,free=batch
        p,_=self.net(state,self.adj.expand(len(boards),-1,-1),free)
        return p,p

    def loss(self,p,batch,mode,compiled=None):
        if mode=="specific":
            # Xu et al.'s squared deviation of each digit count from one, averaged over 243 terms.
            return (p[:,self.units].sum(2)-1).square().mean()
        return self.compiled(p, mode)

    def violations(self,p,batch):
        grid=p.argmax(-1)
        boards,free=batch
        grouped=grid[:,self.units].sort(-1).values
        return (grouped!=torch.arange(self.k,device=p.device)).any(-1).sum(-1)+((grid+1!=boards)&~free).sum(-1)

    def verify(self,values,raw):
        k,b=self.k,self.box
        rows=values.reshape(-1,k,k)+1
        clues=raw.reshape(-1,k,k)
        assert ((clues==0)|(clues==rows)).all()
        boxes=rows.reshape(-1,b,b,b,b).transpose(2,3).reshape(-1,k,k)
        for units in (rows,rows.transpose(1,2),boxes):
            assert (units.sort(-1).values==torch.arange(1,k+1,device=raw.device)).all()


class ColorNetwork(nn.Module):
    """RUN-CSP's symmetric linear messages, degree mean, LSTM and categorical readout."""
    def __init__(self,k,width):
        super().__init__()
        self.message=nn.Linear(2*width,width,bias=False)
        self.edge_norm=nn.BatchNorm1d(width,eps=.001,momentum=.01)
        self.node_norm=nn.BatchNorm1d(width,eps=.001,momentum=.01)
        self.update=nn.LSTMCell(width,width)
        self.readout=nn.Linear(width,k,bias=False)
        self.width=width
        nn.init.xavier_uniform_(self.message.weight)
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.xavier_uniform_(self.update.weight_ih)
        nn.init.orthogonal_(self.update.weight_hh)
        nn.init.zeros_(self.update.bias_hh)
        nn.init.zeros_(self.update.bias_ih)
        with torch.no_grad(): self.update.bias_ih[width:2*width].fill_(1.)

    def forward(self,batch,state):
        adj,degree,left,right=batch
        h,c=state
        n=adj.shape[1]; width=self.width
        first,second=self.message.weight.split(width,dim=1)
        own=F.linear(h,first); neighbor=F.linear(h,second)
        # Batch normalization is affine within a step. Compute its per-directed-edge statistics
        # on the genuine messages, then apply the same transform to the mean incoming message.
        flat_own=own.reshape(-1,width); flat_neighbor=neighbor.reshape(-1,width)
        if self.training:
            messages=torch.cat((flat_own[left]+flat_neighbor[right],flat_own[right]+flat_neighbor[left]))
            normalized=self.edge_norm(messages)
            m=len(left)
            pooled=torch.zeros_like(flat_own).index_add(0,left,normalized[:m]).index_add(0,right,normalized[m:])
            pooled=pooled/degree.reshape(-1,1).clamp_min(1)
        else:
            pooled=own+torch.bmm(adj,neighbor)/degree.clamp_min(1)
            pooled=self.edge_norm(pooled.reshape(-1,width)).masked_fill(degree.reshape(-1,1)==0,0)
        rec=self.node_norm(pooled)
        h,c=self.update(rec,(h.reshape(-1,width),c.reshape(-1,width)))
        h=h.view(len(adj),n,width)
        return self.readout(h).softmax(-1),(h,c.reshape_as(h))


class Coloring:
    def __init__(self,k,device,smoke):
        self.k,self.device=k,device
        self.net=ColorNetwork(k,16 if smoke else 128).to(device)
        self.allowed=(1-torch.eye(k,device=device))

    def prepare(self,graphs):
        batch,left,right=graphs.tril(-1).nonzero(as_tuple=True)
        offsets=batch*graphs.shape[1]
        return graphs.float(),graphs.sum(-1,keepdim=True),left+offsets,right+offsets

    def initial(self,batch):
        adj=batch[0]
        h=torch.randn((*adj.shape[:2],self.net.width),device=self.device)*.05
        return h,torch.zeros_like(h)

    def advance(self,batch,state):
        return self.net(batch,state)

    def loss(self,p,batch,mode,compiled=None):
        if compiled is None:
            graphs=batch[0].detach().bool().cpu().numpy()
            layouts=CompiledColorings.from_graphs(graphs,self.k)
            compiled=layouts.batch(range(len(graphs)),p.device)
        if mode!="specific":
            return compiled(p, mode)
        if not compiled.term_count:
            return p.sum()*0
        if "specific_endpoints" not in compiled.cache:
            compiled.cache["specific_endpoints"]=compiled.endpoints()
        idx,left,right=compiled.cache["specific_endpoints"]
        probability=((p[idx,left]@self.allowed)*p[idx,right]).sum(-1)
        return -probability.clamp_min(1e-12).log().mean()

    def violations(self,p,batch):
        adj,_,a,b=batch
        colors=p.argmax(-1).flatten()
        counts=torch.zeros(len(adj),dtype=torch.long,device=p.device)
        return counts.index_add_(0,a//adj.shape[-1],(colors[a]==colors[b]).long())

    def verify(self,values,raw):
        assert ((values>=0)&(values<self.k)).all()
        assert not (raw & (values[:,:,None]==values[:,None,:])).any()


