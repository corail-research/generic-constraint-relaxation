"""Select on SATNet and open the held-out RRN puzzles only after selection."""

import csv
import json
from contextlib import chdir
from pathlib import Path

import torch

from .common import boards, checked_file, digest, write_json


def original(args, root, epochs, budget):
    import main_sudoku

    directory = root / "data/sudoku"
    directory.mkdir(parents=True)
    (root / "saved_models").mkdir()
    (root / "results").mkdir()

    def stage(part):
        if args.smoke:
            for name, tensor in zip(("sudoku", "labels"), boards(None, part, True)):
                torch.save(tensor, directory / f"{name}_{part}.pt")
        else:
            for kind in ("sudoku", "labels"):
                name = f"{kind}_{part}.pt"
                (directory / name).symlink_to(checked_file(args.data, name))

    def before_eval(name):
        best = root / "saved_models" / (name + "_best")
        write_json(root / "selection.json", {"checkpoint_sha256": digest(best)})
        stage("47_64_test")

    stage("39_50_train")
    stage("39_50_test")
    with chdir(root):
        main_sudoku.main(
            ["--epochs", str(epochs), "--threshold", "0.5"],
            before_eval=before_eval,
            test_iters=[budget],
        )
    (file,) = (root / "results").iterdir()
    scores = {}
    with file.open() as stream:
        for row in csv.DictReader(stream):
            assert int(row["test_iter"]) == budget
            split = {"sudoku_39_50": "id", "sudoku_47_64": "ood"}[row["dataset_name"]]
            count = (3 if args.smoke else 1000) if split == "id" else (4 if args.smoke else 18000)
            scores[split] = dict(total=count, solved=round(count * float(row["instance_accuracy"])))
    return scores


def generic(args, root, epochs, budget):
    from cpmpy.consformer import main as entry
    from cpmpy.consformer.sudoku import (
        build_sudoku_N,
        build_sudoku_N_neq,
        onehot_to_values,
    )

    dedicated = args.method == "dedicated"
    index = {"dedicated": 0, "godel": 1, "lukasiewicz": 2, "product": 3}[args.method]
    hp = dict(entry.HYPERPARAMS[index], epochs=epochs, log_loss=args.loss == "nll")
    assert not hp["hard_random_init"]
    hp["problem_name"] = entry.PROBLEMS[index][0] + "_3x3_39_50"
    hp["test_problem_name"] = hp["problem_name"]
    build = build_sudoku_N if dedicated else build_sudoku_N_neq

    def load(part):
        return [
            onehot_to_values(t).reshape(len(t), 81) for t in boards(args.data, part, args.smoke)
        ]

    model_path = root / "model"
    if not args.smoke:
        torch.set_default_device("cuda")
    x, y = load("39_50_train")
    validation, labels = load("39_50_test")
    assert (len(x), len(validation)) == ((5, 3) if args.smoke else (9000, 1000))
    entry.train(
        build(),
        hp.copy(),
        x,
        x == 0,
        data_labels=y,
        model_save_path=str(model_path),
        val_models=build(),
        val_data=validation,
        val_data_labels=labels,
        val_variable_mask=validation == 0,
    )
    best = Path(str(model_path) + "_best")
    signature = digest(best)
    write_json(root / "selection.json", dict(checkpoint_sha256=signature, validation="39_50_test"))
    # Score RRN first to preserve the random stream of the original OOD runs.
    ood, _ = load("47_64_test")
    assert len(ood) == (4 if args.smoke else 18000)
    scores = {}
    for split, data, model in (("ood", ood, build_sudoku_N()), ("id", validation, build())):
        assert digest(best) == signature
        params = dict(hp, test_problem_name=split)
        entry.validate(
            model,
            params,
            data,
            data == 0,
            str(model_path),
            budget,
            use_best_model=True,
            batch_size=entry.TEST_BATCH_SIZE,
        )
        stats = json.loads((model_path / f"test_logs_{split}.json").read_text())
        flags = stats["instance_solved"]
        assert len(flags) == len(data) and stats["use_best_model"]
        scores[split] = dict(total=len(flags), solved=int(sum(flags)))
    return scores


def train(args, root):
    epochs, budget = (1, 2) if args.smoke else (5000, 2000)
    fn = original if args.method == "original" else generic
    scores = fn(args, root, epochs, budget)
    assert set(scores) == {"id", "ood"}
    return dict(epochs=epochs, solve_budget=budget, scores=scores)
