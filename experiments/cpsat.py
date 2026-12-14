"""CP-SAT reference. Timeouts and infeasible instances count in the denominator."""

from collections import Counter

import ortools
import torch
from cpmpy.transformations.normalize import toplevel_list
from ortools.sat.python import cp_model

from .common import boards, graphs, sha_rows
from .problems import stream


def sudoku(model, board):
    x = [model.new_int_var(1, 9, f"c{i}") for i in range(81)]
    for cell, v in zip(x, board.tolist(), strict=True):
        if v:
            model.add(cell == v)
    groups = [[9 * i + j for j in range(9)] for i in range(9)]
    groups += [[9 * i + j for i in range(9)] for j in range(9)]
    groups += [
        [9 * (3 * r + i) + 3 * c + j for i in range(3) for j in range(3)]
        for r in range(3)
        for c in range(3)
    ]
    for unit in groups:
        model.add_all_different([x[j] for j in unit])
    return (
        x,
        lambda z: (
            all(len({z[i] for i in u}) == 9 for u in groups)
            and all(not v or v == a for a, v in zip(z, board.tolist()))
        ),
    )


def coloring(model, adj, k):
    assert torch.equal(adj.T, adj) and not adj.diagonal().any()
    x = [model.new_int_var(1, k, f"v{i}") for i in range(len(adj))]
    pairs = adj.triu(1).nonzero().tolist()
    for i, j in pairs:
        model.add(x[i] != x[j])
    return x, lambda z: all(z[i] != z[j] for i, j in pairs) and all(1 <= v <= k for v in z)


def solve(task, row):
    m = cp_model.CpModel()
    x, verify = sudoku(m, row) if task == "sudoku" else coloring(m, row, int(task[5:]))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    solver.parameters.num_search_workers = 6
    status = solver.solve(m)
    assert status != cp_model.MODEL_INVALID
    values = []
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        values = [solver.value(v) for v in x]
        assert verify(values)
    return solver.status_name(status), solver.wall_time, values


def summary(status):
    return dict(
        total=sum(status.values()),
        solved=status["OPTIMAL"] + status["FEASIBLE"],
        status=dict(status),
    )


def solve_all(args, root):
    scores = {}
    if args.task in ("sudoku", "color5", "color10"):
        for split in ("id", "ood"):
            if args.task == "sudoku":
                x, _ = boards(
                    args.data, "39_50_test" if split == "id" else "47_64_test", args.smoke
                )
                rows = torch.where(x.sum(-1) > 0, x.argmax(-1) + 1, 0).reshape(len(x), 81)
            else:
                rows = graphs(args.data, int(args.task[5:]), split, args.smoke)
            status = Counter(solve(args.task, row)[0] for row in rows)
            scores[split] = dict(**summary(status), input_sha256=sha_rows(rows))
    else:
        status = Counter()
        for model, _ in stream(args.task, args.size, "test", 4 if args.smoke else 500):
            ok = model.solve(solver="ortools", time_limit=10.0, num_search_workers=6)
            status[model.status().exitstatus.name] += 1
            if ok:
                assert all(bool(c.value()) for c in toplevel_list(model.constraints))
        scores["test"] = summary(status)
    return dict(ortools=ortools.__version__, workers=6, budget_seconds=10, scores=scores)
