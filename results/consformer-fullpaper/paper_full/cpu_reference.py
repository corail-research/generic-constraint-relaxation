"""Only compact summaries are persisted. Evaluate all 500 draws, including repetitions."""
from pathlib import Path
import json, time, hashlib, platform, os
from collections import Counter
import ortools
import torch
from cpmpy.consformer.benchmark import validate as validation
from cpmpy.transformations.normalize import toplevel_list
from problems import CASES, stream, key_digest

GLOBALS = ['AllDifferent (dedicated)','AllDifferentExceptN','AllDifferentExcept0','AllEqual',
           'Circuit','Inverse','IfThenElse','InDomain','Xor','Cumulative (scalar demand)',
           'NoOverlap','NoOverlapOptional','GCC (dedicated)','Count','Increasing',
           'IncreasingStrict','Decreasing','DecreasingStrict','Among','Element']


def controls(progress=print):
    rows=[]
    for name in GLOBALS:
        row, solutions=validation.validate(name)
        del solutions
        progress(name,row['supported'],row.get('density'),row['problems'])
        rows.append({k:v for k,v in row.items() if k not in ('pacc','fractional')})
    return rows


def reference(progress=print):
    rows=[]
    for name,n in CASES:
        ident=hashlib.sha256()
        status=Counter()
        distinct=set()
        start=time.monotonic()
        for model, key in stream(name,n,'test',500):
            token=key_digest(key)
            distinct.add(token)
            ident.update(token)
            ok=model.solve(solver='ortools',time_limit=10.0,num_search_workers=6)
            status[model.status().exitstatus.name]+=1
            if ok:
                assert all(bool(cons.value()) for cons in toplevel_list(model.constraints))
        assert sum(status.values())==500
        rows.append(dict(task=name,n=n,count=500,unique=len(distinct),status=dict(status),
                         solved=sum(status[k] for k in ('FEASIBLE','OPTIMAL')),input_sha256=ident.hexdigest(),
                         seconds=time.monotonic()-start))
        progress(name,n,rows[-1]['solved'],rows[-1]['unique'])
    return rows


if __name__=='__main__':
    import sys
    assert __debug__ and ortools.__version__=='9.14.6206'
    torch.set_num_threads(1)
    out=Path(sys.argv[1])
    for mode,fn in [('phase2_cpsat',reference),('globals',controls)]:
        result=dict(ortools=ortools.__version__,platform=platform.platform(),workers=6 if fn==reference else None,
                    torch=torch.__version__,rows=fn())
        (out/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False,default=int)+'\n')
