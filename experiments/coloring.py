"""Train one standard or negative-log graph-coloring model and score ID and OOD."""

import hashlib
import math

import torch
from cpmpy.consformer.model.consformer import build_consformer, get_hyperparameters
from cpmpy.consformer.model.criterion import _primitive_violation
from cpmpy.consformer.model.solvers import random_assignment

from .common import DIMS, digest, graphs, seed_all, sha_rows, write_json
from .edges import graph_batch


def weights(net):
    h = hashlib.sha256()
    for name, p in sorted(net.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def snapshot(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def init(raw, k, hard):
    zeros = torch.zeros((*raw.shape[:2], k), device=raw.device)
    return random_assignment(zeros, zeros, hard_random_init=hard)


def topology(raw, original):
    if original:
        identity = torch.eye(raw.shape[1], dtype=torch.bool, device=raw.device)
        return (
            raw | identity,
            torch.ones(raw.shape[:2], dtype=torch.bool, device=raw.device),
            None,
            None,
        )
    active = raw.any(-1)
    order = (~active).long().argsort(dim=1, stable=True)
    adj = raw.gather(1, order[:, :, None].expand_as(raw)).gather(
        2, order[:, None, :].expand_as(raw)
    )
    keep = active.gather(1, order)
    # Padded query outputs are discarded. Give them one finite attention key.
    adj[:, :, 0] |= ~keep
    return adj, keep, order, order.argsort(dim=1)


def advance(net, state, structure, original):
    adj, active, order, inverse = structure
    if original:
        return net(state, adj, active)[0]
    compact = state.gather(1, order[:, :, None].expand_as(state))
    result = net(compact, adj, active, padding_mask=~active)[0]
    return result.gather(1, inverse[:, :, None].expand_as(result))


def loss_from_edges(x, edges, method, nll):
    b, u, v = edges
    # The dedicated coloring violation is the same dot product as Product.
    dim = DIMS["product" if method == "dedicated" else method]
    value = _primitive_violation("!=", x[b, u], x[b, v], dim, log_loss=nll)
    return value.sum() / len(x)


def eval_split(net, rows, k, budget, seed, original, hard):
    counts = {i: 0 for i in sorted({c for c in (1, 10, 100, 500, 1000, budget) if c <= budget})}
    seed_all(seed)
    complete = 0
    with torch.no_grad():
        for boards in rows.split(64):
            raw = boards.to(next(net.parameters()).device)
            structure = topology(raw, original)
            x = init(raw, k, hard)
            if not original:
                x = x.masked_fill(~raw.any(-1).unsqueeze(-1), 0)
            hit = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            b, u, v = raw.tril(-1).nonzero(as_tuple=True)
            for step in range(1, budget + 1):
                x = advance(net, x, structure, original)
                colors = x.argmax(-1)
                conflict = torch.zeros(len(raw), dtype=torch.long, device=raw.device)
                conflict.index_add_(0, b, (colors[b, u] == colors[b, v]).long())
                new = ~hit & (conflict == 0)
                if new.any():
                    answer = colors[new]
                    assert not ((answer[:, :, None] == answer[:, None, :]) & raw[new]).any()
                hit |= new
                if step in counts:
                    counts[step] += int(hit.sum())
                if hit.all():
                    for cut in counts:
                        if cut > step:
                            counts[cut] += len(hit)
                    break
            complete += len(raw)
    return dict(total=complete, solved=counts[budget], by_step=counts)


def fit_upstream(
    net, rows, train_ids, valid, opt, device, k, batch, epochs, seed, root, smoke, hard
):
    from consformer.criterion import CustomGCOLAccuracy, CustomGCOLLossDot
    from consformer.csptask import GraphColoringTask
    from consformer.trainer import Trainer
    from torch.utils.data import DataLoader, TensorDataset

    task = GraphColoringTask(CustomGCOLLossDot(), CustomGCOLAccuracy())

    def loader(graphs, shuffle):
        n = graphs.shape[1]
        dataset = TensorDataset(
            torch.zeros(len(graphs), n, k),
            task.get_constraint_graph_adj_mat(graphs),
            torch.ones(len(graphs), n, dtype=torch.bool),
        )
        return DataLoader(dataset, batch_size=batch, shuffle=shuffle)

    train = loader(rows[train_ids], True)
    val = loader(valid, False)
    trainer = Trainer(
        net,
        task,
        device,
        train,
        val,
        optimizer=opt,
        num_epochs=epochs,
        log_interval=1 if smoke else 10,
        hard_random_init=hard,
    )
    trace = []
    best = math.inf
    head = net.head.weight.detach().clone()
    for epoch in range(1, epochs + 1):
        loss, _ = trainer._run_epoch_iter(train, "training", 1)
        assert math.isfinite(loss)
        if epoch == 1 or epoch % 10 == 0:
            change = float((head - net.head.weight.detach()).abs().max())
            assert change > 0
            stats = dict(epoch=epoch, training_loss=loss, head_max_change=change)
            write_json(root / "progress.json", stats)
            print(stats, flush=True)
        if epoch % (1 if smoke else 10) == 0:
            with torch.random.fork_rng(devices=[] if smoke else [0]):
                torch.manual_seed(seed + 150000)
                value, _ = trainer._run_epoch_iter(val, "test", 2 if smoke else 10)
            assert math.isfinite(value)
            trace.append([epoch, value])
            if value < best:
                best = value
                tmp = root / "best.tmp"
                torch.save(net.state_dict(), tmp)
                tmp.replace(root / "best.pt")
            write_json(root / "validation.json", trace)
    return best, trace


def train(args, root):
    task, method, seed, smoke = args.task, args.method, args.seed, args.smoke
    hard = args.init == "hard"
    nll = args.loss == "nll"
    k = int(task[5:])
    device = torch.device("cpu" if smoke else "cuda")
    original = method == "original"
    seed_all(seed)
    rows = graphs(args.data, k, "train", smoke)
    perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(64031))
    n = 2 if smoke else 500
    tr, vi = perm[n:], perm[:n]
    valid = rows[vi]
    assert len(tr) == (6 if smoke else 8500) and len(vi) == (2 if smoke else 500)
    epochs = 2 if smoke else (3000 if k == 5 else 5000)
    batch = 4 if smoke else 512
    depth = 1 if smoke else (3 if k == 5 else 7)
    size = 24 if smoke else 128
    budget = 3 if smoke else (2300 if k == 5 else 1450)
    hp = dict(
        hidden_size=size,
        dropout=0.1,
        head_count=3,
        layer_count=depth,
        ape_dim=1,
        rpe="mask",
        subset_threshold=0.7,
        hard_random_init=hard,
        learning_rate=0.0001,
        loss_dim=DIMS.get(method, 2),
        log_loss=nll,
        batch_size=batch,
    )
    if original:
        from consformer.solvers import ConsFormer

        net = ConsFormer(
            input_size=k,
            embedding_size=size,
            hidden_size=size,
            output_size=k,
            num_heads=3,
            expand_size=size,
            drop_out=0.1,
            num_layers=depth,
            vocab_size=k,
            subset_threshold=0.7,
            ape_dim=1,
            rpe="mask",
            tau=0.1,
        ).to(device)
    else:
        net = build_consformer(get_hyperparameters(k, hp)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
    if not original:
        batches = [graph_batch(rows, i, k, device) for i in tr.split(batch)]
        validation = [graph_batch(rows, i, k, device) for i in vi.split(batch)]
    runtime = dict(
        task=task,
        method=method,
        seed=seed,
        smoke=smoke,
        epochs=epochs,
        solve_budget=budget,
        device="cpu" if smoke else torch.cuda.get_device_name(0),
        train_rows=len(tr),
        validation_rows=len(vi),
        train_sha256=sha_rows(rows[tr]),
        validation_sha256=sha_rows(valid),
        initial_sha256=weights(net),
        rpe="mask",
        layers=depth,
        learning_rate=0.0001,
        batch_size=batch,
    )
    write_json(root / "runtime.json", runtime)
    best = math.inf
    trace = []
    file = root / "best.pt"
    first_step = None

    def forward(raw, edges, steps):
        structure = topology(raw, original)
        x = init(raw, k, hard)
        if not original:
            x = x.masked_fill(~raw.any(-1).unsqueeze(-1), 0)
        for _ in range(steps):
            x = advance(net, x, structure, original)
        return loss_from_edges(x, edges, method, nll)

    if original:
        best, trace = fit_upstream(
            net, rows, tr, valid, opt, device, k, batch, epochs, seed, root, smoke, hard
        )
    for epoch in range(1, epochs + 1) if not original else ():
        net.train()
        total = 0.0
        for raw, edges in batches:
            loss = forward(raw, edges, 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if first_step is None:
                first_step = float(
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), float("inf"), error_if_nonfinite=True
                    )
                )
                assert first_step > 0
            opt.step()
            total += float(loss.detach())
        assert math.isfinite(total)
        if epoch == 1 or epoch % 10 == 0:
            stats = dict(
                epoch=epoch, training_loss=total / len(batches), first_gradient_norm=first_step
            )
            write_json(root / "progress.json", stats)
            print(stats, flush=True)
        if epoch % (1 if smoke else 10) == 0:
            net.eval()
            with torch.no_grad(), torch.random.fork_rng(devices=[] if smoke else [0]):
                torch.manual_seed(seed + 150000)
                score = sum(
                    float(forward(raw, edges, 2 if smoke else 10)) for raw, edges in validation
                ) / len(validation)
            assert math.isfinite(score)
            trace.append([epoch, score])
            if score < best:
                best = score
                snapshot(file, net.state_dict())
            write_json(root / "validation.json", trace)
    assert len(trace) == (2 if smoke else epochs // 10)
    lock = dict(
        epoch=min(trace, key=lambda v: v[1])[0],
        loss=best,
        validation_checks=len(trace),
        validation_sha256=runtime["validation_sha256"],
        checkpoint_sha256=digest(file),
        checkpoint=str(file),
    )
    write_json(root / "locked_checkpoint.json", lock)
    net.load_state_dict(torch.load(file, weights_only=True, map_location=device))
    assert digest(file) == lock["checkpoint_sha256"]
    net.eval()
    scores = {}
    for idx, split in enumerate(("id", "ood")):
        held = graphs(args.data, k, split, smoke)
        assert len(held) == (8 if smoke else 1200)
        scores[split] = eval_split(net, held, k, budget, seed + 100000 + idx, original, hard)
        scores[split]["input_sha256"] = sha_rows(held)
    record = dict(**runtime, selection=lock, scores=scores)
    return record
