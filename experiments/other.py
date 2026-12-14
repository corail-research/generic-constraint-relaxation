"""Batched evaluation of the CPMpy fork's actual constraint DAG and packed loss."""

import hashlib
import math

import torch
from cpmpy.consformer.instance import CPM_instance
from cpmpy.consformer.model import criterion as loss
from cpmpy.consformer.model.consformer import build_consformer, get_hyperparameters
from cpmpy.consformer.model.solvers import random_assignment
from cpmpy.transformations.normalize import toplevel_list
from torch.nn import functional as F

from .common import DIMS, digest, write_json
from .problems import GRIDS, key_digest, stream


def compile_batch(c, split, device, smoke, progress):
    f, n = c["task"], c["size"]
    static = f not in GRIDS
    count = 4 if smoke else c["train_count"] if split == "train" else 500
    items = []
    keys = []
    for model, key in stream(f, n, split, 1 if static else count):
        inst = CPM_instance(model.constraints)
        inst.decompose_model(inst.base_cpm_expr)
        items.append(inst)
        keys.append(key_digest(key))
        if len(items) % 256 == 0:
            progress("decompose_" + split, dict(instances=len(items)))
    if static:
        keys *= count
    # All nonogram starts are cell indices. This holds even if a smoke sample lacks long offsets.
    lb = 1 if f == "interval" else 0
    width = {"golfers": 3, "interval": n, "magic": n, "nonogram": n, "minesweeper": 2}[f]
    al = min(lb, min(i.aug_domain_lb for i in items))
    ah = max(lb + width - 1, max(i.aug_domain_ub for i in items))
    length = max(i.var_count for i in items)
    aug = max(i.aug_var_count for i in items)
    for inst in items:
        assert lb <= inst.domain_lb and inst.domain_ub < lb + width
        inst.initialize_base_model(lb, width, length)
        inst.initialize_augmented_model(al, ah - al + 1, aug)
        assert set(inst.global_cons) <= set(loss.GLOBAL_LOSSES)
        assert not loss.loss_check_misses_solutions(inst)
    digest = hashlib.sha256(b"".join(keys)).hexdigest()
    batch_size = c["batch"] if split == "train" else 128
    batches = []
    for start in range(0, count, batch_size):
        b = min(batch_size, count - start)
        subset = items if static else items[start : start + b]

        def collect(fn):
            t = torch.stack([fn(i) for i in subset]).to(device)
            return t.expand(b, *t.shape[1:]) if static else t

        adj = collect(lambda i: i.base_global_adj_matrix.bool())
        mod = collect(lambda i: i.base_var_inds)
        values = collect(lambda i: i.base_preassigned_vals)
        padding = collect(lambda i: torch.arange(length) >= i.var_count)
        masks = collect(lambda i: i.get_domain_onehot_masks())
        features = collect(lambda i: i.get_domain_features())
        fixed = (
            F.one_hot((values - lb).clamp_min(0), width).float().masked_fill(padding[:, :, None], 0)
        )
        assert torch.isfinite(masks).any(-1).all()
        if c["rpe"] == "mask":
            assert adj.any(-1).all()
        batches.append(
            dict(
                items=subset,
                adj=adj,
                mod=mod,
                fixed=fixed,
                padding=padding,
                masks=masks,
                features=features,
                lb=lb,
                cache={},
                static=static,
            )
        )
    return batches, dict(count=count, width=width, unique=len(set(keys)), sha256=digest), keys


def begin(batch, hard):
    free = random_assignment(batch["fixed"], batch["masks"], hard_random_init=hard)
    return torch.where(batch["mod"].unsqueeze(-1), free, batch["fixed"])


def advance(net, b, x):
    return net(
        x,
        b["adj"],
        b["mod"],
        padding_mask=b["padding"],
        domain_mask=b["masks"],
        domain_features=b["features"],
    )[0]


def violations(c, b, x, hard=False):
    ld = 2 if hard else DIMS[c["method"]]
    items, cache = b["items"], b["cache"]
    data = x.unsqueeze(0 if b["static"] else 1)
    X, P = loss.build_augmented_predictions_batched(
        data, items, ld, use_nested_loss_dim=True, cache=cache
    )
    v = loss.calculate_parallel_loss(
        (X, P), items, ld, per_instance=True, cache=cache, log_loss=c["nll"] and not hard
    )
    groups = loss._cached(cache, "globals", lambda: loss._concat_globals(items, X.device))
    for name, g in groups.items():
        # The pinned trainer applies log_loss to the primitives and leaves dedicated globals unchanged.
        v.index_add_(1, g["inst"], loss.GLOBAL_LOSSES[name](X, g, ld))
    return v.flatten()


def forward(c, net, b):
    x = advance(net, b, begin(b, c["hard"]))
    return violations(c, b, x).mean()


def verify(inst, row):
    inst.set_variables_values(row, ignore_var_inds=True)
    assert all(bool(cons.value()) for cons in toplevel_list(inst.base_cpm_expr))


@torch.no_grad()
def evaluate(c, net, device, smoke, progress, train_keys):
    batches, meta, keys = compile_batch(c, "test", device, smoke, progress)
    train = set(train_keys)
    meta["test_draws_seen_in_train"] = sum(k in train for k in keys)
    torch.manual_seed(c["seed"] + 100000)
    solved = 0
    processed = 0
    for b in batches:
        x = begin(b, c["hard"])
        hit = torch.zeros(len(x), device=device, dtype=torch.bool)
        answer = torch.zeros_like(x[:, :, 0], dtype=torch.long)
        for step in range(c["iterations"]):
            x = advance(net, b, x)
            discrete = x.argmax(-1)
            exact = F.one_hot(discrete, x.size(-1)).float()
            ok = violations(c, b, exact, True) < loss.SOLVED_VIOLATION_TOL
            answer = torch.where((ok & ~hit)[:, None], discrete + b["lb"], answer)
            hit |= ok
            if hit.all():
                break
        chosen = hit.nonzero().flatten().tolist()
        for j in chosen:
            verify(b["items"][0 if b["static"] else j], answer[j].cpu())
        solved += len(chosen)
        processed += len(x)
        progress("evaluate", dict(evaluated=processed, solved=solved))
    assert processed == meta["count"]
    return {"test": dict(**meta, total=processed, solved=solved)}


def train(args, root):
    """Additional CSPs have no validation set. Evaluate the final epoch."""
    grid = args.task in GRIDS
    c = dict(
        task=args.task,
        size=args.size,
        method=args.method,
        nll=args.loss == "nll",
        hard=args.init == "hard",
        seed=args.seed,
        batch=4 if args.smoke else 512,
        epochs=1 if args.smoke else (1000 if grid else 2000),
        iterations=3 if args.smoke else 2000,
        train_count=4096 if grid else 512,
        rpe="mask" if args.task == "interval" else "learned",
    )
    device = "cpu" if args.smoke else "cuda"

    def progress(stage, metrics):
        print(stage, metrics, flush=True)

    batches, meta, keys = compile_batch(c, "train", device, args.smoke, progress)
    torch.manual_seed(args.seed)
    hp = get_hyperparameters(
        meta["width"],
        dict(
            hidden_size=128,
            dropout=0.1,
            head_count=3,
            layer_count=4,
            ape_dim=1,
            rpe=c["rpe"],
            subset_threshold=0.5,
            hard_random_init=c["hard"],
            learning_rate=0.0001,
            loss_dim=DIMS[args.method],
            use_nested_loss_dim=True,
            log_loss=c["nll"],
            batch_size=c["batch"],
            domain_encoding="basic" if grid else "no",
        ),
    )
    net = build_consformer(hp).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
    for epoch in range(1, c["epochs"] + 1):
        net.train()
        total = torch.zeros((), device=device)
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            value = forward(c, net, batch)
            value.backward()
            opt.step()
            total += value.detach()
        avg = float(total) / len(batches)
        assert math.isfinite(avg)
        if epoch == 1 or epoch % 25 == 0:
            progress("training", dict(epoch=epoch, loss=avg))
    file = root / "final.pt"
    torch.save(net.state_dict(), file)
    write_json(root / "selection.json", dict(epoch=c["epochs"], checkpoint_sha256=digest(file)))
    net.load_state_dict(torch.load(file, weights_only=True, map_location=device))
    net.eval()
    del opt, batches, batch
    scores = evaluate(c, net, device, args.smoke, progress, keys)
    return dict(epochs=c["epochs"], solve_budget=c["iterations"], train=meta, scores=scores)
