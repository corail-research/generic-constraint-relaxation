"""Train matched ConsFormer models on 5x5 Lights Out and evaluate native and transferred solving."""
from contextlib import nullcontext
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from boards import CONFIG, load_training, original, schedule, transfer
from problems import Problem, RELAX, fingerprint, toggle_numpy
from pilot import advance, digest, weight_hash
from evaluator import verify_witness
from expmon.reporter import atomic_json, report_metrics
from cpmpy.consformer.model.solvers import ConsFormer

ROOT = Path(os.environ['EXPERIMENT_RUN_ROOT'])
RELAX.update({'godel_neglog': (0, True), 'lukasiewicz_neglog': (1, True)})


def make_model(shape):
    width = shape['width']
    return ConsFormer(input_size=2, embedding_size=width, hidden_size=width, num_heads=2,
                      expand_size=width * 2, output_size=2, num_layers=shape['layers'],
                      vocab_size=2, drop_out=0.1, subset_threshold=0.5, ape_dim=1, rpe='mask', tau=0.1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def problem(n, device):
    p = Problem('lights', n)
    p.graph = p.graph.to(device)
    p.padded = p.padded.to(device)
    return p


def objective(p, state, method, form):
    if method == 'dedicated' and form == 'standard':
        count = p.n ** 2
        spins = F.pad(1 - 2 * state[:, :count, 1], (0, 1), value=1)
        parity = spins[:, p.padded].prod(-1)
        target = 1 - 2 * state[:, count:, 1]
        return ((1 - parity * target) / 2).mean()
    if method != 'dedicated' and form == 'nll':
        method += '_neglog'
    return p.loss(state, method)


def check_semantics(p, device):
    rng = np.random.default_rng(6142)
    answers = rng.integers(2, size=(8, p.n, p.n), dtype=np.int64)
    lamps = np.stack([toggle_numpy(x) for x in answers]).reshape(len(answers), -1)
    obs = torch.as_tensor(lamps, device=device)
    press = torch.as_tensor(answers.reshape(len(answers), -1), device=device)
    valid = p.hard_state(obs, press)
    corrupt = valid.clone()
    corrupt[:, 0] = corrupt[:, 0].flip(1)
    wrong = p.violations(corrupt, obs)
    assert (wrong == 3).all()
    # Soft states exercise every nested operator and both outer loss reductions.
    z = torch.randn(valid.shape, device=device, dtype=torch.float64, requires_grad=True)
    fixed, free = p.pack(obs)
    soft = torch.where(free[..., None], z.softmax(-1), fixed.double())
    checks = {}
    for form in CONFIG['forms']:
        values = {}
        for method in CONFIG['methods']:
            assert abs(float(objective(p, valid, method, form))) < 1e-6
            expected = 3 / p.terms * (1 if form == 'standard' else -math.log(1e-6))
            bad = float(objective(p, corrupt, method, form))
            assert abs(bad - expected) < 1e-5
            value = objective(p, soft, method, form)
            grad, = torch.autograd.grad(value, z, retain_graph=True)
            assert torch.isfinite(value) and torch.isfinite(grad).all() and grad.norm() > 0
            values[method] = value.detach(), grad
            checks[method + '_' + form] = dict(loss=float(value.detach()), gradient_norm=float(grad.norm()))
        for dedicated, generic in zip(values['dedicated'], values['product']):
            torch.testing.assert_close(dedicated, generic, atol=1e-10, rtol=1e-10)
    return checks


def autocast(device):
    if device == 'cuda':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def rollout(net, p, obs, case):
    state, free = p.start(obs)
    losses = []
    for _ in range(CONFIG['refinements']):
        state = advance(net, p, state, free)
        # Compute the constraint probabilities and the logarithm in full precision.
        with torch.autocast(device_type=obs.device.type, enabled=False):
            losses.append(objective(p, state.float(), case['method'], case['form']))
    return torch.stack(losses).mean()


@torch.no_grad()
def validate(net, p, valid, case, device):
    net.eval()
    total = 0.0
    with torch.random.fork_rng(devices=[0] if device == 'cuda' else []), autocast(device):
        torch.manual_seed(case['seed'] + 96753)
        for obs in valid.split(CONFIG['batch']):
            total += float(rollout(net, p, obs, case)) * len(obs)
    result = total / len(valid)
    assert math.isfinite(result)
    return result


def step(net, p, batch, case, optimizer, device, microbatch):
    net.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for chunk in batch.split(microbatch):
        with autocast(device):
            loss = rollout(net, p, chunk, case) * (len(chunk) / len(batch))
        loss.backward()
        total += float(loss.detach())
    assert math.isfinite(total)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return total, float(norm)


def save_weights(net, path):
    tmp = path.with_suffix('.tmp')
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def learning_rate(update, smoke=False):
    return CONFIG['learning_rate'] * min(1., update / (1 if smoke else CONFIG['warmup']))


def train(case, folder, p, boards, indices, valid, device, smoke):
    seed = case['seed']
    torch.manual_seed(seed)
    net = make_model(dict(width=32, layers=2) if smoke else case)
    count = count_parameters(net)
    assert smoke or count == case['parameters']
    initial = weight_hash(net)
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=CONFIG['learning_rate'], fused=device == 'cuda')
    updates = 2 if smoke else CONFIG['updates']
    batch = 8 if smoke else CONFIG['batch']
    microbatch = 4 if smoke else CONFIG['microbatch']
    checkpoints = {1, 2} if smoke else {64, *range(256, updates + 1, 256)}
    best = float('inf')
    path = folder / 'best.pt'
    trace = []
    progress = []
    head = net.head.weight.detach().clone()
    start = time.monotonic()
    initial_loss = validate(net, p, valid, case, device)
    zero_grad_steps = 0
    for update in range(1, updates + 1):
        optimizer.param_groups[0]['lr'] = learning_rate(update, smoke)
        selected = indices[(update-1)*batch:update*batch]
        loss, norm = step(net, p, boards[selected], case, optimizer, device, microbatch)
        zero_grad_steps += int(norm == 0)
        if update == 1:
            assert norm > 0 and not torch.equal(head, net.head.weight)
        if update == 1 or update % 64 == 0 or update in checkpoints:
            stats = dict(update=update, train_loss=loss, grad_norm=norm, zero_grad_steps=zero_grad_steps,
                         lr=learning_rate(update, smoke), parameters=count, seed=seed,
                         elapsed_seconds=time.monotonic()-start)
            if update in checkpoints:
                value = validate(net, p, valid, case, device)
                trace.append([update, value])
                if value < best:
                    best = value
                    save_weights(net, path)
                stats.update(validation_loss=value, best_loss=best)
                atomic_json(folder / 'validation.json', trace)
            progress.append(stats)
            atomic_json(folder / 'progress.json', progress)
            report_metrics(stats, stage='training_' + folder.name)
    selected_step, value = min(trace, key=lambda x: x[1])
    assert value == best and len(trace) == len(checkpoints)
    net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    lock = dict(**case, selected_update=selected_step, validation_loss=value,
                initial_validation_loss=initial_loss, updates=updates, validation_checks=len(trace),
                zero_grad_steps=zero_grad_steps,
                initial_weights_sha256=initial, validation_trace_sha256=digest(folder / 'validation.json'),
                validation_sha256=CONFIG['inputs']['valid_sha256'], checkpoint_sha256=digest(path),
                checkpoint=str(path), train_order_sha256=CONFIG['inputs']['schedules'][str(seed)][str(case['train_count'])],
                train_seconds=time.monotonic()-start, actual_parameters=count, smoke=smoke)
    atomic_json(folder / 'selection_lock.json', lock)
    return net.eval(), lock


@torch.no_grad()
def evaluate(net, p, folder, seed, device, smoke):
    # Load held-out model inputs only after this run's selection is locked.
    assert (folder / 'selection_lock.json').is_file()
    if p.n == 5:
        raw, labels = original('test')
    else:
        raw, labels = transfer(), None
    if smoke:
        raw = raw[:8]
    budget = 4 if smoke else CONFIG['eval_steps']
    size = 4 if smoke else CONFIG['eval_batch']
    boards = torch.as_tensor(raw, device=device)
    start = time.monotonic()
    first, best, witnesses = [], [], []
    with autocast(device):
        for i, obs in enumerate(boards.split(size)):
            torch.manual_seed(seed * 1000 + 7651031 + 100000 * (1 if p.n == 5 else 2) + i)
            state, free = p.start(obs)
            hit = torch.full((len(obs),), budget + 1, device=device)
            minimum = torch.full_like(hit, p.n**2 + 1)
            witness = torch.zeros_like(obs)
            for iteration in range(1, budget+1):
                state = advance(net, p, state, free)
                # Count failed lamp equations using the physical toggles.
                grid = state[:, :p.n**2].argmax(-1).reshape(-1, p.n, p.n)
                effect = grid.clone()
                effect[:, 1:] ^= grid[:, :-1]
                effect[:, :-1] ^= grid[:, 1:]
                effect[:, :, 1:] ^= grid[:, :, :-1]
                effect[:, :, :-1] ^= grid[:, :, 1:]
                errors = (effect.flatten(1) != obs).sum(1)
                witness = torch.where((errors < minimum)[:, None], grid.flatten(1), witness)
                hit = torch.where((errors == 0) & (hit > iteration), iteration, hit)
                minimum = torch.minimum(minimum, errors)
            first.extend(hit.tolist())
            best.extend(minimum.tolist())
            witnesses.extend(witness.tolist())
            report_metrics(dict(boards=len(first), solved=best.count(0), seed=seed, size=p.n),
                           stage='scoring_' + folder.name)
    for puzzle, answer, mistakes in zip(raw, witnesses, best):
        effect = toggle_numpy(np.asarray(answer).reshape(p.n, p.n))
        assert int((effect.ravel() != puzzle).sum()) == mistakes
        if mistakes == 0:
            assert verify_witness(p, puzzle, answer)
    assert all((t <= budget) == (v == 0) for t, v in zip(first, best))
    atomic_json(folder / f'boards_{p.n}.json', dict(first=first, best=best, witnesses=witnesses))
    summary = dict(total=len(first), solved=best.count(0), mean_best_errors=float(np.mean(best)),
                   by_step={str(t): sum(s <= t for s in first) for t in (1, 16, 64, 256, 512, 1024, 2048) if t <= budget},
                   sha256=fingerprint(raw), seconds=time.monotonic()-start)
    if labels is not None:
        summary['by_band'] = [int(np.sum((labels[:len(best)] == j) & (np.array(best) == 0))) for j in range(4)]
    return summary


def kernel_check(p, boards, device, case):
    torch.manual_seed(819)
    net = make_model(dict(width=32, layers=2)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=device == 'cuda')
    before = net.head.weight.detach().clone()
    loss, norm = step(net, p, boards[:8], case, opt, device, 4)
    assert norm > 0 and not torch.equal(net.head.weight, before)
    return dict(loss=loss, norm=norm)


def compare_startup(p, boards, device):
    """Reproduce the old benchmark and isolate the effect of warmup on the same batches."""
    case = dict(**CONFIG['architectures']['largest'], method='product', form='standard')
    traces = {}
    for name in ['constant', 'warmup']:
        torch.manual_seed(1479)
        net = make_model(case).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-5, fused=True)
        gaps = []
        def measure(layer, inputs, output):
            logits = output.detach()[:, :p.n**2].float()
            gaps.append((logits[..., 0] - logits[..., 1]).abs().mean())
        handle = net.head.register_forward_hook(measure)
        trace = traces[name] = []
        for i in range(3):
            gaps.clear()
            lr = 1e-5 if name == 'constant' else learning_rate(i+1)
            opt.param_groups[0]['lr'] = lr
            loss, norm = step(net, p, boards[i*64:(i+1)*64], case, opt, device, CONFIG['microbatch'])
            trace.append(dict(update=i+1, lr=lr, loss=loss, grad_norm=norm,
                              mean_abs_logit_gap=float(torch.stack(gaps).mean())))
            atomic_json(ROOT / 'startup_comparison.json', traces)
        handle.remove()
        del net, opt
    return traces


def benchmark(p, other, boards, device, order):
    probes = {}
    traces = compare_startup(p, boards, device)
    for label in ['small', 'largest']:
        case = dict(**CONFIG['architectures'][label], method='product', form='standard')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(1479)
        net = make_model(case).to(device)
        assert count_parameters(net) == case['parameters']
        opt = torch.optim.AdamW(net.parameters(), lr=CONFIG['learning_rate'], fused=True)
        head = net.head.weight.detach().clone()
        times, norms = [], []
        batch = CONFIG['batch']
        for i in range(3):
            opt.param_groups[0]['lr'] = learning_rate(i+1)
            start = time.monotonic()
            selected = order[i*batch:(i+1)*batch]
            loss, norm = step(net, p, boards[selected], case, opt, device, CONFIG['microbatch'])
            torch.cuda.synchronize()
            times.append(time.monotonic()-start)
            norms.append(norm)
            atomic_json(ROOT / 'probe_steps.json', dict(label=label, grad_norms=norms, loss=loss))
            assert norm > 0, (label, i+1, norm, loss)
        assert not torch.equal(net.head.weight, head)
        net.eval()
        solve_times = {}
        with torch.no_grad(), autocast(device):
            for panel in (p, other):
                obs = torch.randint(2, (CONFIG['eval_batch'], panel.n**2), device=device)
                state, free = panel.start(obs)
                state = advance(net, panel, state, free)
                torch.cuda.synchronize()
                start = time.monotonic()
                for _ in range(12):
                    state = advance(net, panel, state, free)
                torch.cuda.synchronize()
                solve_times[str(panel.n)] = (time.monotonic()-start)/12
                assert torch.isfinite(state).all()
        probes[label] = dict(parameters=case['parameters'], train_step_seconds=times, grad_norms=norms,
                             solve_iteration_seconds=solve_times, peak_bytes=torch.cuda.max_memory_allocated(),
                             loss=loss, grad_norm=norm)
        del opt, net, head, state
        report_metrics(dict(arms_completed=len(probes), parameters=case['parameters']), stage='checked_'+label)
    atomic_json(ROOT/'results.json', dict(verified=True, probes=probes, startup=traces))


def main(lane):
    torch.set_num_threads(2)
    torch.manual_seed(21711)
    smoke = lane == 'preflight'
    device = 'cpu' if smoke else 'cuda'
    if not smoke:
        assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
        assert torch.cuda.is_bf16_supported()
    if smoke or lane == 'benchmark':
        cases = [r for items in CONFIG['lanes'] for r in items
                 if r['seed'] == CONFIG['seeds'][0] and r['label'] == 'small']
        assert [(r['method'], r['form']) for r in cases] == [
            (m, f) for m in CONFIG['methods'] for f in CONFIG['forms']]
    else:
        cases = CONFIG['lanes'][int(lane[4:])-1]
    p = problem(5, device)
    other = problem(7, device)
    checks = check_semantics(p, device)
    if smoke:
        check_semantics(other, device)
    with torch.device('meta'):
        counts = {name: count_parameters(make_model(shape)) for name, shape in CONFIG['architectures'].items()}
    assert counts == {name: shape['parameters'] for name, shape in CONFIG['architectures'].items()}
    raw, bands = load_training(Path(CONFIG['data_root']), CONFIG['inputs'])
    boards = torch.as_tensor(raw, device=device)
    valid = torch.as_tensor(original('validation')[0], device=device)
    if smoke:
        valid = valid[:8]
    check = kernel_check(p, boards, device, cases[0])
    runtime = dict(device='cpu' if smoke else torch.cuda.get_device_name(0),
                   torch=torch.__version__, parameter_counts=counts, checks=checks, kernel=check,
                   train_count=len(boards), geometry=p.geometry, transfer_geometry=other.geometry)
    if not smoke:
        props = torch.cuda.get_device_properties(0)
        runtime.update(device_uuid=str(getattr(props, 'uuid', '')), memory_bytes=props.total_memory)
    atomic_json(ROOT / 'runtime.json', runtime)
    orders = {}
    for seed in CONFIG['seeds']:
        for count in (32768, 131072):
            order = schedule(bands, count, seed)
            assert fingerprint(order) == CONFIG['inputs']['schedules'][str(seed)][str(count)]
            orders[seed, count] = torch.as_tensor(order, device=device)
    if lane == 'benchmark':
        benchmark(p, other, boards, device, orders[1479, 131072])
        return
    summaries = []
    for case in cases:
        folder = ROOT / '{label}_{method}_{form}_{seed}'.format(**case)
        folder.mkdir()
        order = orders[case['seed'], case['train_count']]
        net, lock = train(case, folder, p, boards, order, valid, device, smoke)
        scores = {str(panel.n): evaluate(net, panel, folder, case['seed'], device, smoke)
                  for panel in (p, other)}
        del net
        if not smoke:
            torch.cuda.empty_cache()
        row = dict(**lock, scores=scores)
        atomic_json(folder/'summary.json', row)
        summaries.append(row)
        atomic_json(ROOT/'results.json', dict(completed=len(summaries), runs=summaries,
                                              verified=len(summaries)==len(cases)))
        report_metrics(dict(arms_completed=len(summaries), native_solved=scores['5']['solved'],
                            transfer_solved=scores['7']['solved']), stage='scored_' + folder.name)


if __name__ == '__main__':
    main(sys.argv[1])
