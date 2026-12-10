"""Compare the production Sudoku loss and its gradient with a direct board-level calculation."""
import itertools
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parents[1] / "cpmpy"))

from cpmpy.consformer.instance import CPM_instance
from cpmpy.consformer.sudoku import build_sudoku_N_neq
from cpmpy.consformer.model.criterion import build_augmented_predictions_batched, calculate_parallel_loss


def check():
    model = build_sudoku_N_neq()
    instance = CPM_instance(model.constraints)
    instance.decompose_model(instance.base_cpm_expr)
    instance.initialize_base_model(1, 9, 81)
    instance.initialize_augmented_model(1, 9, instance.aug_var_count)

    board = torch.arange(81).reshape(9, 9)
    boxes = board.reshape(3, 3, 3, 3).transpose(1, 2).reshape(9, 9)
    pairs = [pair for group in [*board, *board.T, *boxes] for pair in itertools.combinations(group.tolist(), 2)]
    assert len(pairs) == 972
    unique = sorted({tuple(sorted(pair)) for pair in pairs})
    compiled_edges = next(iter(instance.edges["!="].values()))
    compiled_pairs = {tuple(sorted(pair)) for pair in zip(compiled_edges["lhs"].tolist(), compiled_edges["rhs"].tolist())}
    assert set(unique) == compiled_pairs and len(unique) == len(compiled_edges["lhs"]) == 810
    left, right = torch.tensor(unique).T
    torch.manual_seed(1847)
    logits = torch.randn((4, 81, 9), dtype=torch.float64, requires_grad=True)
    p = logits.softmax(-1)
    def compiled(pred, dim):
        packed = build_augmented_predictions_batched([pred], [instance], dim, True)
        return calculate_parallel_loss(packed, [instance], dim)

    # Total variation identity for two normalized categorical distributions.
    reference = (1 - 0.5 * (p[:, left] - p[:, right]).abs().sum(-1)).sum()
    actual = compiled(p, 0)
    loss_delta = (actual-reference).abs().item()
    g, = torch.autograd.grad(actual, logits, retain_graph=True)
    ref_grad, = torch.autograd.grad(reference, logits)
    grad_delta = (g-ref_grad).abs().max().item()
    assert loss_delta < 1e-9 and grad_delta < 1e-12

    row, col = board // 9, board % 9
    solution = (row * 3 + row // 3 + col) % 9
    valid = torch.nn.functional.one_hot(solution.reshape(1,81),9).double()
    same = torch.zeros_like(valid)
    same[...,0] = 1
    uniform = torch.full_like(valid, 1/9)
    valid_loss, same_loss, uniform_loss = [float(compiled(x,0)) for x in (valid, same, uniform)]
    assert valid_loss == 0 and same_loss == 810 and abs(uniform_loss-810) < 1e-9
    return dict(method="godel", model_comparisons=len(pairs), compiled_unique_edges=len(unique),
                random_boards=4, float_dtype="float64", reference="sum(1 - 0.5 * L1(p, q))",
                total_loss_absolute_error=loss_delta, max_logit_gradient_absolute_error=grad_delta,
                known_solution_loss=valid_loss, all_cells_digit_one_loss=same_loss, all_cells_uniform_loss=uniform_loss)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
