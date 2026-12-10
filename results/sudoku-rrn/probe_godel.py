"""Measure the digit-substitution rule on 64 SATNet validation boards."""
import argparse
import json
from pathlib import Path

import torch

from load_model import load_model


@torch.inference_mode()
def probe(method, seed, data):
    paths = [data / f"{name}_39_50_test.pt" for name in ("sudoku", "labels")]
    clues, labels = [torch.load(path, map_location="cpu", weights_only=True)[:64].reshape(64, 81, 9)
                     for path in paths]
    clues = clues.float()
    blanks = clues.sum(-1) == 0
    i = torch.arange(81)
    row, col = i // 9, i % 9
    box = row // 3 * 3 + col // 3
    peers = (row[:, None] == row) | (col[:, None] == col) | (box[:, None] == box)
    graph = peers.expand(64, -1, -1).contiguous()

    model = load_model(method, seed)
    masks = []
    sample_subset = model._sample_subset

    def capture_mask(cells):
        mask = sample_subset(cells)
        masks.append(mask)
        return mask

    model._sample_subset = capture_mask
    torch.manual_seed(517)
    x = torch.where(blanks.unsqueeze(-1), torch.rand_like(clues).softmax(-1), clues)
    for step in range(10):
        torch.manual_seed(518 + step)
        out, logits = model(x, graph, blanks)
        if step < 9:
            x = out
    torch.manual_seed(527)
    _, rotated = model(x.roll(1, -1), graph, blanks)
    updated = masks[-2]
    assert torch.equal(updated, masks[-1])
    current, proposed = x.argmax(-1), logits.argmax(-1)
    first = torch.arange(64)[:, None] < 32
    fit = updated & first
    test = updated & ~first
    table = torch.bincount(current[fit] * 9 + proposed[fit], minlength=81).reshape(9, 9).argmax(-1)

    return dict(method=method, seed=seed, table=(table + 1).tolist(),
                updated_cells=int(updated.sum()), heldout_updated_cells=int(test.sum()),
                table_agreement=(table[current[test]] == proposed[test]).float().mean().item(),
                rotation_agreement=(rotated.argmax(-1)[updated] == (proposed[updated] + 1) % 9).float().mean().item(),
                mean_top_probability=logits.softmax(-1).amax(-1)[updated].mean().item(),
                blank_cell_accuracy=(out.argmax(-1)[blanks] == labels.argmax(-1)[blanks]).float().mean().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["godel", "product", "product_neglog"])
    parser.add_argument("seed", type=int)
    parser.add_argument("satnet_tensor_dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(probe(args.method, args.seed, args.satnet_tensor_dir), indent=2))
