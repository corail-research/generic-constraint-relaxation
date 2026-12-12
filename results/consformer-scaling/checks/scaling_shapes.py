"""Check shapes only. PyTorch meta tensors do not allocate weights or load checkpoints."""
import csv
import json
from pathlib import Path
import sys
import types
import torch

ROOT=Path(__file__).resolve().parents[1]
REC=ROOT/'receipts'
SRC=REC/'maxcut_standard_nll_v1/source'
sys.path[:0]=[str(SRC/'fork'),str(SRC)]
# The fork imports its training logger unconditionally. No logging or training here.
sys.modules['wandb']=types.ModuleType('wandb')
from model import build_consformer, get_hyperparameters, make_model
from cpmpy.consformer.model.solvers import ConsFormer

def count(net, expected):
    assert all(p.is_meta for p in net.parameters())
    total=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert total==expected
    return total

def shapes(net):
    return {k:tuple(p.shape) for k,p in net.state_dict().items()}

def main():
    plan=json.loads((ROOT/'maxcut_study/parameter_scaling.json').read_text())
    lights=REC/'lights_scaling_900m_v3/source'
    for file in ('solvers.py','embeddings.py','modules.py'):
        rel='fork/cpmpy/consformer/model/'+file
        assert (lights/rel).read_bytes()==(SRC/rel).read_bytes()
    out=[]
    with torch.device('meta'):
        parent=make_model('meta')
        for row in plan['widths']:
            w=row['width']
            args=dict(hidden_size=w,layer_count=plan['depth'],head_count=plan['heads'],
                      subset_threshold=0.0,dropout=0.1,ape_dim=1,rpe='mask',domain_encoding='no')
            net=build_consformer(get_hyperparameters(2,args))
            if w==128: assert shapes(net)==shapes(parent)
            assert net.positional_encoding.embed.num_embeddings>=max(g['vertices'] for g in plan['graphs'])
            out.append(['MaxCut',str(w),w,4,3,count(net,row['fork_trainable'])])
        for label,row in json.loads((lights/'config.json').read_text())['architectures'].items():
            w=row['width']
            net=ConsFormer(input_size=2,embedding_size=w,hidden_size=w,num_heads=2,expand_size=w*2,
                output_size=2,num_layers=row['layers'],vocab_size=2,drop_out=0.1,subset_threshold=0.5,
                ape_dim=1,rpe='mask',tau=0.1)
            out.append(['Lights Out',label,w,row['layers'],2,count(net,row['parameters'])])
    assert len(out)==12
    with (REC/'scaling_coverage_20261212/constructor_counts.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['study','architecture','width','layers','heads','trainable'])
        writer.writerows(out)
    for r in out:print(*r)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Checks require assertions')
    main()
