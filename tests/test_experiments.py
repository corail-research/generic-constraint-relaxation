"""Fast CPU checks for the paper entry point and the loss/initialization controls."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.__main__ import parse, run
from experiments.coloring import init, loss_from_edges
from experiments.common import checked_file
from experiments.edges import graph_batch


class Experiments(unittest.TestCase):
    def test_defaults(self):
        for task in ("color5", "color10"):
            self.assertEqual(parse([task, "--smoke"]).init, "hard")
            self.assertEqual(parse([task, "--method", "original", "--smoke"]).init, "soft")
        self.assertEqual(parse(["sudoku", "--smoke"]).init, "soft")
        self.assertEqual(parse(["magic", "--size", "4", "--smoke"]).loss, "nll")
        with contextlib.redirect_stderr(io.StringIO()):
            for options in (
                ["sudoku", "--init", "hard"],
                ["magic", "--size", "3"],
                ["color5", "--method", "original", "--loss", "nll"],
                ["color10", "--method", "cpsat", "--init", "soft"],
            ):
                with self.assertRaises(SystemExit):
                    parse([*options, "--smoke"])

    def test_initial_states(self):
        adj = torch.zeros(4, 7, 7, dtype=torch.bool)
        torch.manual_seed(1479)
        soft = init(adj, 5, False)
        torch.manual_seed(1479)
        hard = init(adj, 5, True)
        self.assertTrue((soft > 0).all())
        self.assertTrue(torch.equal(soft.argmax(-1), hard.argmax(-1)))
        self.assertTrue(torch.all(hard.count_nonzero(-1) == 1))

    def test_edge_penalty_and_isolate(self):
        # One triangle and an isolated vertex.
        raw = torch.zeros(1, 4, 4, dtype=torch.bool)
        raw[0, :3, :3] = ~torch.eye(3, dtype=torch.bool)
        _, edges = graph_batch(raw, torch.tensor([0]), 2, "cpu")
        self.assertEqual(edges[0].numel(), 3)
        p = torch.full((1, 4, 2), 0.5, requires_grad=True)
        for m in ("product", "dedicated"):
            self.assertAlmostEqual(float(loss_from_edges(p, edges, m, False).detach()), 1.5)
        loss = loss_from_edges(p, edges, "product", True)
        torch.testing.assert_close(loss, 3 * torch.log(torch.tensor(2.0)))
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(p.grad[0, -1].count_nonzero(), 0)

    def test_wrong_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sudoku_39_50_train.pt"
            path.write_bytes(b"wrong input")
            with self.assertRaises(ValueError):
                checked_file(path.parent, path.name)

    def test_end_to_end(self):
        for args in (
            ["color5", "--loss", "nll"],
            ["color10", "--method", "original", "--init", "hard"],
            ["sudoku", "--method", "godel", "--loss", "nll"],
            ["sudoku", "--method", "original"],
            ["magic", "--size", "4"],
            ["color5", "--method", "cpsat"],
        ):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                opts = parse([*args, "--smoke"])
                with contextlib.redirect_stdout(io.StringIO()):
                    run(opts, root)
                r = json.loads((root / "result.json").read_text())
                self.assertEqual(set(r["scores"]), {"test"} if opts.size else {"id", "ood"})
                for score in r["scores"].values():
                    self.assertTrue(0 <= score["solved"] <= score["total"])
                if opts.task.startswith("color") and opts.method != "cpsat":
                    self.assertEqual(r["selection"]["validation_checks"], 2)
                with self.assertRaises(FileExistsError):
                    run(opts, root)


if __name__ == "__main__":
    unittest.main()
