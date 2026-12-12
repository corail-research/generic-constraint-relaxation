"""Stage the authors' 100-vertex tensors and GSET benchmarks on the data mount."""
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import torch
from expmon.reporter import atomic_json, report_metrics

ARCHIVE = Path('/mnt/home/consformer/consformer_20261208_155704/paper/data/consformer-data.zip')
ARCHIVE_SHA = 'ea84361dec419c968f7a44401e18928e8cf0a9f0790e4fa60ee8a20706b2614d'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stage():
    torch.set_num_threads(1)
    folder = Path(os.environ['EXPERIMENT_RUN_ROOT'])
    target = folder / 'data'
    target.mkdir()
    spec = json.loads(Path(__file__).with_name('benchmark.json').read_text())
    assert digest(ARCHIVE) == ARCHIVE_SHA
    files = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = [p.filename for p in archive.infolist() if p.filename.startswith('data/maxcut/')]
        atomic_json(folder/'inventory.json',names)
        for name in ['maxcut_100_train', 'maxcut_100_test', *spec]:
            member = 'data/maxcut/' + ('GSET/' if name in spec else '') + name + '.pt'
            if member not in names:
                raise RuntimeError(f'Official archive lacks {member}; see inventory.json')
            path=target/(name+'.pt')
            with archive.open(member) as src,path.open('xb') as dst:
                shutil.copyfileobj(src,dst)
            value=torch.load(path,map_location='cpu',weights_only=True)
            if value.ndim==2:value=value.unsqueeze(0)
            assert value.ndim==3 and value.size(1)==value.size(2)
            # Check in bounded blocks, including the diagonal and both halves.
            for block in value.split(16):
                assert torch.equal(block,block.transpose(1,2)) and not block.diagonal(dim1=1,dim2=2).any()
            meta=dict(shape=list(value.shape),dtype=str(value.dtype),source=member,sha256=digest(path),bytes=path.stat().st_size)
            if name in spec:
                u,v=value[0].triu(1).nonzero(as_tuple=True)
                w=value[0,u,v]
                assert len(value)==1 and torch.equal(w,w.to(torch.int64).to(w.dtype))
                meta.update(weight_values=w.unique().tolist(),edges=len(u),**spec[name])
                # Keep the signed weights in the cut scorer and retain a compact edge list.
                edgefile=target/(name+'_edges.pt')
                torch.save(torch.stack([u,v,w.long()]),edgefile)
                meta['edge_sha256']=digest(edgefile)
            else:
                assert value.shape[1:]==(100,100)
                vals=set()
                for block in value.split(32):vals.update(block.unique().tolist())
                meta['weight_values']=sorted(vals)
            files[name]=meta
            report_metrics({'files_checked':len(files)},stage='input_archive')
    assert len(files)==37
    atomic_json(folder/'results.json',dict(archive_sha256=ARCHIVE_SHA,files=files))
    report_metrics({'files_checked':len(files),'arms_completed':1},stage='inputs_verified')

if __name__=='__main__':
    stage()
