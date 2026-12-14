"""No checkpoint creation. Exercise losses and check gradients on tiny instances."""
import sys,types
sys.modules.setdefault('wandb',types.ModuleType('wandb'))
from protocol import *
import torch
import phase1,phase2
from cpmpy.consformer.model import criterion as ref
torch.set_num_threads(1)
torch.manual_seed(1927)
for spec in sum(settings(),[]):
    c=config(*spec,1479)
    if c['phase']==1:
        batches,_,_=phase1.train_data(c,'cpu',True)
        raw,edges=batches[0]
        u=torch.randn(len(raw),raw.size(1),c['size'],requires_grad=True)
        loss=phase1.objective(c,u.softmax(-1),raw,edges)
    else:
        batches,meta,keys=phase2.compile_batch(c,'train','cpu',True,lambda *_:None)
        b=batches[0]
        u=torch.randn_like(b['fixed'],requires_grad=True)
        probs=torch.where(b['mod'][:,:,None],(u+b['masks']).softmax(-1),b['fixed'])
        vals=phase2.violations(c,b,probs)
        loss=vals.mean()
        for j in range(4):
            inst=b['items'][0 if b['static'] else j]
            ld=phase1.DIMS[c['method']]
            X,P=ref.build_augmented_predictions(probs[j:j+1],inst,ld,True)
            expected=ref.calculate_parallel_loss((X,P),[inst],ld,log_loss=c['nll'])
            expected=expected+ref.calculate_sequential_loss(X,inst,ld,bool_probs=P,log_loss=c['nll'])
            assert torch.allclose(expected,vals[j],atol=1e-4,rtol=1e-4),(expected,vals[j])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(u.grad).all()
    print(c['tag'],round(loss.item(),3),round(u.grad.norm().item(),4),flush=True)
