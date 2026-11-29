"""Solve the Consformer graph coloring instances directly with OR-Tools CP-SAT (no cpmpy)."""
import argparse
import json
import os

import torch
from ortools.sat.python import cp_model

# Same names as in main.py: (vertices, colors)
PROBLEMS = {
    "graph-coloring": (50, 5),
    "graph-coloring-ood": (100, 5),
    "graph-coloring-10": (100, 10),
    "graph-coloring-10-ood": (200, 10),
}
PROBLEM = "graph-coloring-10"  # default, when not given as program argument
MAX_INSTANCES = 50_000  # None = the whole test set (1200 instances)
TIMEOUT = 10.0  # seconds per instance

# Relative to cpmpy/cpmpy/consformer, where this file must be run from
DATA_DIR = "../../../Consformer/data/graph_coloring"
LOG_DIR = "../../../_results/ortools"


def solve_gcol(adj_mat, colors_count, solver):
    model = cp_model.CpModel()
    colors = [model.new_int_var(1, colors_count, f"node_{i}") for i in range(len(adj_mat))]
    for i, j in adj_mat.triu(1).nonzero().tolist():
        model.add(colors[i] != colors[j])
    return solver.solve(model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", nargs="?", choices=PROBLEMS, default=PROBLEM)
    problem = parser.parse_args().problem

    vertices_count, colors_count = PROBLEMS[problem]
    path = f"{DATA_DIR}/graphcoloring_{vertices_count}_vert_{colors_count}_color_test.pt"
    graphs = torch.load(path, weights_only=True, map_location="cpu")[:MAX_INSTANCES]

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIMEOUT

    solved, times = [], []
    for idx, adj_mat in enumerate(graphs, 1):
        status = solve_gcol(adj_mat, colors_count, solver)
        solved.append(status in (cp_model.OPTIMAL, cp_model.FEASIBLE))
        times.append(solver.wall_time)  # seconds
        # UNKNOWN = timeout, INFEASIBLE = proven to have no coloring
        print(f"Instance {idx}/{len(graphs)}: {solver.status_name(status)} ({solver.wall_time:.2f}s)", flush=True)

    print(f"\n{problem} ({vertices_count} vertices, {colors_count} colors)")
    print(f"Solved instances: {[idx for idx, ok in enumerate(solved, 1) if ok]}")
    print(f"Accuracy in {TIMEOUT:g}s: {100 * sum(solved) / len(graphs):.2f}% ({sum(solved)}/{len(graphs)})")

    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = f"{LOG_DIR}/ortools_gcol_{vertices_count}v_{colors_count}c.json"
    with open(log_path, "w") as f:
        json.dump({"timeout": TIMEOUT, "max_instances": MAX_INSTANCES,
                   "accuracy": sum(solved) / len(solved), "solved": solved, "times": times}, f)
    print(f"Log saved to {log_path}")
