"""Build/validate the proposed generic sweep without uploading or submitting any job.

One task represents one width, objective, reduction and training seed. At 128 the
primary cuts stay frozen. Only the missing iteration measurements need a replay.
"""
from itertools import product
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'receipts/maxcut_standard_nll_v1'
PROPOSAL = Path(__file__).with_name('parameter_scaling.json')
OUTPUT = ROOT / 'receipts/scaling_coverage_20261212'
WIDTHS = {40: 92407, 72: 295351, 128: 926471, 232: 3030391, 408: 9350551}
GRAPHS = ('G48', 'G49', 'G50', 'G55', 'G58', 'G60', 'G63', 'G70')
METHODS = ('godel', 'lukasiewicz', 'product')
FORMS = ('standard', 'nll')
SEEDS = {'pilot': [1479, 1480], 'paper': list(range(1479, 1484))}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, detail):
    if not value:
        raise ValueError(detail)


def model_for_width(width, device):
    """Construct the four-layer fork, including the frozen positional table."""
    from model import build_consformer, get_hyperparameters
    require(width in WIDTHS, 'unplanned MaxCut width')
    config = dict(hidden_size=width, layer_count=4, head_count=3, subset_threshold=0.0,
                  dropout=0.1, ape_dim=1, rpe='mask', domain_encoding='no')
    net = build_consformer(get_hyperparameters(2, config)).to(device)
    require(sum(p.numel() for p in net.parameters() if p.requires_grad) == WIDTHS[width],
            'unexpected number of trainable parameters')
    require(net.positional_encoding.embed.num_embeddings >= 10000, 'G70 would exceed positional table')
    return net


def anchors():
    receipt = read(OUTPUT/'verified.json')
    coverage = OUTPUT/'maxcut_width_coverage.csv'
    require(sha(coverage) == receipt['files'][coverage.name], 'coverage changed since audit')
    with coverage.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['width']=='128']
    index = {(r['method'], r['loss'], int(r['seed'])):r for r in rows}
    require(len(rows)==len(index)==30 and all(r['primary_scores']=='8' for r in rows),
            'expected 30 completed width-128 models')
    return index


def panel():
    proposal = read(PROPOSAL)
    plan = read(PARENT/'plan.json')
    refs = read(PARENT/'source/benchmark.json')
    inputs = read(PARENT/'source/inputs.json')['files']
    require(plan['campaign']==proposal['parent_campaign'] and sha(PARENT/'release.tar.gz')==plan['sha256'],
            'parent release mismatch')
    require((proposal['depth'], proposal['heads'])==(4,3) and
            [(x['width'],x['fork_trainable']) for x in proposal['widths']]==list(WIDTHS.items()),
            'model size mismatch')
    require(tuple(proposal['scope_options']['generic'])==METHODS and tuple(proposal['objectives'])==FORMS
            and all(proposal[k+'_seeds']==v for k,v in SEEDS.items()), 'cohort mismatch')
    train = proposal['training']
    require((train['epochs'], train['effective_batch'], train['validation_every_epochs'],
             train['validation_steps'], train['optimizer'], train['learning_rate'])==(5000,512,10,10,'AdamW',.0001),
            'training protocol mismatch')
    for tag, suffix, n in [('train','train',9000),('validation','test',1000)]:
        meta = inputs['maxcut_100_'+suffix]
        require(meta['sha256']==train[tag+'_sha256'] and meta['shape']==[n,100,100], 'wrong '+tag+' split')
    require((proposal['evaluation']['starts'],proposal['evaluation']['seconds_per_graph'])==(20,180),
            'evaluation budget mismatch')
    require(tuple(g['graph'] for g in proposal['graphs'])==GRAPHS and
            tuple(k for k,r in refs.items() if r['group']=='GSETS_3k')==GRAPHS, 'wrong large graph group')
    for i,g in enumerate(proposal['graphs'],27):
        name = g['graph']
        require(i==g['parent_graph_index']==list(refs).index(name) and
                g['edge_sha256']==inputs[name]['edge_sha256'] and
                g['vertices']==inputs[name]['shape'][1] and g['best_known']==refs[name]['bks'],
                'graph, reference or seed index mismatch for '+name)
    return proposal


def build(cohort):
    proposal = panel()
    prior = anchors()
    tasks = []
    for seed, width, method, form in product(SEEDS[cohort], WIDTHS, METHODS, FORMS):
        case = dict(width=width, parameters=WIDTHS[width], method=method, form=form, seed=seed,
                    task_id=f'w{width}_{method}_{form}_{seed}', action='train_and_score')
        if width==128:
            r = prior[method, form, seed]
            case.update(action='replay_iterations_only', checkpoint=r['checkpoint'],
                        checkpoint_sha256=r['checkpoint_sha256'], selected_epoch=int(r['selected_epoch']),
                        primary_cuts={g:int(r[g]) for g in GRAPHS})
        tasks.append(case)
    return dict(cohort=cohort, proposal_sha256=sha(PROPOSAL), parent=proposal['parent_campaign'],
                train=proposal['training'], evaluation=proposal['evaluation'], graphs=proposal['graphs'],
                graph_seeds={str(s):{g['graph']:s+200000+g['parent_graph_index'] for g in proposal['graphs']}
                             for s in SEEDS[cohort]}, tasks=tasks)


def validate(manifest, cohort):
    """Allow different scheduling orders, reject missing, extra or altered tasks."""
    expected = build(cohort)
    require({k:v for k,v in manifest.items() if k!='tasks'} ==
            {k:v for k,v in expected.items() if k!='tasks'}, 'wrong protocol, graphs or solver seeds')
    cases = {c['task_id']:c for c in manifest['tasks']}
    require(len(cases)==len(manifest['tasks']), 'duplicate work')
    require(cases=={c['task_id']:c for c in expected['tasks']}, 'missing or altered task or checkpoint')


if __name__=='__main__':
    for name in SEEDS:
        proposal = build(name)
        validate(proposal, name)
        path = OUTPUT/f'maxcut_{name}_dry_run.json'
        path.write_text(json.dumps(proposal, indent=2, allow_nan=False)+'\n')
        todo = sum(t['action']=='train_and_score' for t in proposal['tasks'])
        print(name, 'train', todo, 'replay only', len(proposal['tasks'])-todo, 'sha256', sha(path))
