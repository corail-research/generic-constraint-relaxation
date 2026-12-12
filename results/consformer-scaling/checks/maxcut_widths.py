"""Read-only checks for both proposed MaxCut cohorts. No GPU allocation or weight transfer."""
from copy import deepcopy
from datetime import datetime, timezone
from collections import Counter
import json
import os
import subprocess
import sys

from scaling_shapes import SRC, ROOT, shapes, torch, make_model
from model import sparse_logits
sys.path.insert(0, str(ROOT/'maxcut_study'))
from width_plan import OUTPUT, GRAPHS, WIDTHS, SEEDS, model_for_width, read, sha, validate


def check_cases(cohort):
    path = OUTPUT/f'maxcut_{cohort}_dry_run.json'
    manifest = read(path)
    validate(manifest,cohort)
    tasks = manifest['tasks']
    assert Counter(t['width'] for t in tasks)=={w:6*len(SEEDS[cohort]) for w in WIDTHS}
    assert all((t['action']=='replay_iterations_only') == (t['width']==128) for t in tasks)
    for seed in SEEDS[cohort]:
        assert manifest['graph_seeds'][str(seed)]=={g:seed+200027+i for i,g in enumerate(GRAPHS)}
    for fault in ['width','parameters','seed','duplicate','missing','subset','retrain','hash','budget']:
        bad = deepcopy(manifest)
        cases = bad['tasks']
        anchor = next(c for c in cases if c['width']==128)
        if fault=='width': cases[0]['width']=128
        if fault=='parameters': cases[0]['parameters']+=1
        if fault=='seed': bad['graph_seeds']['1479']['G48']=201479
        if fault=='duplicate': cases.append(cases[0])
        if fault=='missing': cases.pop()
        if fault=='subset': bad['graphs'].pop()
        if fault=='retrain': anchor['action']='train_and_score'
        if fault=='hash': anchor['checkpoint_sha256']='0'*64
        if fault=='budget': bad['evaluation']['seconds_per_graph']=90
        try:
            validate(bad,cohort)
        except ValueError:
            continue
        raise AssertionError(f'{cohort} accepted {fault}')
    return dict(sha256=sha(path),cases=len(tasks),negative_checks_passed=9)


def check_inputs():
    meta=read(SRC/'inputs.json')
    status=read(ROOT/'receipts/maxcut_paper_inputs_v1/preflight_status.json')
    assert status['status']=='done' and status['exit_code']==0
    output = subprocess.check_output(['eai','data','content','ls','snow.home.leo_boisvert',
        '--path',meta['folder'].removeprefix('/mnt/home'),'--max-depth','1',
        '--fields','name,size,modified','--format','json'],
        env=dict(os.environ,EAI_PROFILE='yul201'),timeout=45)
    entries={x['name']:x for x in map(json.loads,output.splitlines())}
    result={}
    for name in ['maxcut_100_train','maxcut_100_test',*GRAPHS]:
        ref=meta['files'][name]
        path=name+('_edges.pt' if name in GRAPHS else '.pt')
        entry=entries[path]
        assert 0<entry['size'] and datetime.fromisoformat(entry['modified'])<datetime.fromisoformat(status['ended_at'])
        if name not in GRAPHS: assert entry['size']==ref['bytes']
        result[path]=dict(bytes=entry['size'],modified=entry['modified'],
                          sha256_at_staging=ref['edge_sha256' if name in GRAPHS else 'sha256'])
    return result


def check_shapes():
    # Shapes only, no materialized model weights, training data or evaluation graphs.
    counts={}
    # Both paths set the default variable mask to all True (subset_threshold=0).
    # Only boolean indexing in EmbeddingMixer needs this data-dependent shape.
    from torch.fx.experimental import _config
    with _config.patch(meta_nonzero_assume_all_nonzero=True), torch.inference_mode(), torch.device('meta'):
        parent=make_model('meta')
        for w in WIDTHS:
            net=model_for_width(w,'meta').eval()
            assert all(p.is_meta for p in net.parameters())
            if w==128: assert shapes(net)==shapes(parent)
            assert len(net.transformer_blocks)==4 and not net.subset_improvement
            assert all(b.attn.head_count==3 and b.attn.tf_hidden_size==w for b in net.transformer_blocks)
            x=torch.empty((512,100,2))
            mask=torch.empty((512,100,100),dtype=torch.bool)
            assert net(x,mask)[0].shape==x.shape
            for vertices in [3000,5000,7000,10000]:
                state=torch.empty((20,vertices,2))
                # Exercise the gather kernel on a representative padded group.
                groups=[(torch.empty(512,dtype=torch.long),torch.empty((512,16),dtype=torch.long),
                         torch.empty((512,16),dtype=torch.bool))]
                assert sparse_logits(net,state,groups).shape==state.shape
            counts[w]=sum(p.numel() for p in net.parameters() if p.requires_grad)
    return counts


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    checks = dict(cohorts={k:check_cases(k) for k in SEEDS}, parameters=check_shapes(),inputs=check_inputs())
    checks.update(checked_at=datetime.now(timezone.utc).isoformat(),mode='dry run with PyTorch meta tensors and remote file metadata')
    (OUTPUT/'maxcut_dry_run_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks['cohorts'],checks['parameters'],len(checks['inputs']),'files',checks['checked_at'])
