"""Rebuild the five-seed NLL comparisons from the immutable ConsFormer records."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from provenance.build import BASE, NAMES, NLL, SEEDS, SUDOKU, csv_text, read  # noqa: E402

PROV = ROOT / "provenance"
METHODS = ("product", "lukasiewicz", "godel")
CONDITIONS = {
    ("color5", "id"): "5 colors, 50 vertices",
    ("color5", "ood"): "5 colors, 100 vertices",
    ("color10", "id"): "10 colors, 100 vertices",
    ("color10", "ood"): "10 colors, 200 vertices",
    ("sudoku", "ood"): "Sudoku, RRN",
    ("sudoku", "id"): "Sudoku, SATNet selection",
    ("golfers", "test"): "Social golfers, 3–3–3",
}


def index(path):
    rows = read(path)
    result = {r["tag"]: r for r in rows}
    assert len(rows) == len(result)
    return result


def load():
    for path, sha in [
        (
            HERE / "heads.csv",
            "76137361226468a926e6388fae446ee92c66fcca3aa0af485c4aafa9cba90fec",
        ),
        (
            PROV / "runtime_checks.csv",
            "528a59aecbbf01cf6d958f3682b098eb1bda7e4985e20d22991d607fa67a5ed9",
        ),
        (
            PROV / "dec14/results.csv",
            "e326596102192e5583cb1d2eaf2baa78dbd24222ecc2b4f436aeac8e25c6b697",
        ),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
    subprocess.run([sys.executable, "-B", str(PROV / "build.py")], check=True)
    plan = json.loads((BASE / "neural/plan.json").read_text())
    specs = {r["tag"]: r for lane in plan["lanes"] for r in lane}
    heads = index(HERE / "heads.csv")
    runtime = index(PROV / "runtime_checks.csv")
    for tag, h in heads.items():
        assert runtime[tag]["result_sha256"] == h["result_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", h["initial_head_sha256"])
        runtime[tag].update(h)
    curves = {}
    for lane in range(1, 13):
        for run in json.loads((BASE / f"neural/lane{lane}_results.json").read_text())[
            "runs"
        ]:
            for split, score in run["scores"].items():
                if "by_step" in score:
                    curves[run["tag"], split] = {
                        int(k): v for k, v in score["by_step"].items()
                    }
    # The PDF cells determine the comparisons. Never take a training result from the PDF.
    paired = defaultdict(dict)
    for line, r in enumerate(read(PROV / "dec14/results.csv"), 2):
        if r["method"] in METHODS and (r["task"], r["split"]) in CONDITIONS:
            group = paired[r["task"], r["split"], r["method"]]
            assert r["objective"] not in group
            group[r["objective"]] = dict(r, line=line)
    assert len(paired) == 20 and all(
        set(p) == {"standard", "nll"} for p in paired.values()
    )
    scores = read(BASE / "new_per_seed.csv")
    pairs = []
    budgets = []
    groups = []
    used = set()
    for task, split in CONDITIONS:
        for method in METHODS[: 2 if task == "golfers" else 3]:
            key = task, split, method
            pdf = paired[key]
            rows = {}
            for objective, cell in pdf.items():
                lines = list(map(int, cell["separate_replay_lines"].split()))
                rows[objective] = [dict(scores[line - 2], line=line) for line in lines]
                sample = rows[objective]
                assert [int(r["seed"]) for r in sample] == SEEDS
                assert all(
                    (r["task"], r["split"], r["method"], r["objective"], r["size"])
                    == (*key, objective, cell["size"])
                    for r in sample
                )
                assert all(r["tag"] in heads for r in sample)
                used.update(r["tag"] for r in sample)
            x, y = rows["standard"], rows["nll"]
            common = dict(task=task, split=split, method=method)
            counts = defaultdict(list)
            for a, b in zip(x, y, strict=True):
                u, v = a["tag"], b["tag"]
                assert specs[u]["nll"] is False
                assert specs[v] == dict(specs[u], tag=v, nll=True)
                # The selected epoch, loss trace and trained weights can differ.
                for field in (
                    "train_sha256",
                    "validation_sha256",
                    "parameters",
                    "selection",
                    "checks",
                    "device",
                    "torch",
                    "initial_head_sha256",
                ):
                    assert runtime[u][field] == runtime[v][field], (u, field)
                assert all(
                    a[f] == b[f] for f in ("input_sha256", "steps", "total", "seed")
                )
                n = int(a["total"])
                i, j = int(a["solved"]), int(b["solved"])
                limit = specs[u]["iterations"]
                if task != "golfers":
                    left, right = curves[u, split], curves[v, split]
                    assert left.keys() == right.keys() == {1, 10, 100, 500, 1000, limit}
                    assert (left[limit], right[limit]) == (i, j)
                    for step in sorted(left):
                        counts[step].append((left[step], right[step]))
                pairs.append(
                    dict(
                        **common,
                        seed=a["seed"],
                        standard_line=a["line"],
                        nll_line=b["line"],
                        standard_solved=i,
                        nll_solved=j,
                        total=n,
                        delta_pp=f"{100 * (j - i) / n:.6f}",
                        standard_epoch=a["selected_epoch"],
                        nll_epoch=b["selected_epoch"],
                        updates_per_run=a["steps"],
                        refinements=limit,
                        standard_tag=u,
                        nll_tag=v,
                        initial_head_sha256=runtime[u]["initial_head_sha256"],
                        train_sha256=runtime[u]["train_sha256"],
                        validation_sha256=runtime[u]["validation_sha256"],
                        evaluation_sha256=a["input_sha256"],
                    )
                )
            assert len({a["total"] for a in x}) == 1
            for step, values in counts.items():
                budgets.append(dict(**common, refinements=step, **stats(values, n)))
            result = stats(
                [
                    (int(a["solved"]), int(b["solved"]))
                    for a, b in zip(x, y, strict=True)
                ],
                n,
            )
            for obj, cell in pdf.items():
                assert result[obj + "_mean"] == cell["separate_replay_mean"]
                assert result[obj + "_sd"] == cell["separate_replay_sd"]
            std, nll = pdf["standard"], pdf["nll"]
            groups.append(
                dict(
                    **common,
                    role=std["separate_replay_role"],
                    **result,
                    refinements=limit,
                    pdf_table=std["table"],
                    pdf_standard_line=std["line"],
                    pdf_nll_line=nll["line"],
                    pdf_standard=std["pdf_pct"],
                    pdf_nll=nll["pdf_pct"],
                    pdf_difference_pp=f"{Decimal(nll['pdf_pct']) - Decimal(std['pdf_pct']):.2f}",
                )
            )
    assert used == heads.keys() and len(used) == 110
    assert len(set((p["standard_tag"], p["nll_tag"]) for p in pairs)) == 55
    assert len(pairs) == 100 and len(groups) == 20 and len(budgets) == 108
    return groups, pairs, budgets


def stats(counts, n):
    assert len(counts) == len(SEEDS) == 5
    assert all(0 <= a <= n and 0 <= b <= n for a, b in counts)
    x, y = ([Fraction(100 * k, n) for k in values] for values in zip(*counts))
    d = [b - a for a, b in zip(x, y, strict=True)]
    loo = [mean(d[:j] + d[j + 1 :]) for j in range(len(d))]

    def fmt(value):
        return f"{float(value):.2f}"

    return dict(
        standard_mean=fmt(mean(x)),
        standard_sd=fmt(stdev(x)),
        nll_mean=fmt(mean(y)),
        nll_sd=fmt(stdev(y)),
        delta_pp=fmt(mean(d)),
        paired_sd_pp=fmt(stdev(d)),
        wins=sum(z > 0 for z in d),
        ties=d.count(0),
        losses=sum(z < 0 for z in d),
        omit_one_min_pp=fmt(min(loo)),
        omit_one_max_pp=fmt(max(loo)),
    )


def native():
    """Historical Sudoku sensitivity analysis, kept separate from the single-release study."""
    old = defaultdict(dict)
    for line, r in enumerate(read(BASE / "existing_per_seed.csv"), 2):
        if r["task"] == "sudoku" and r["method"] in METHODS:
            assert (r["split"], r["layers"], r["epochs"], r["total"]) == (
                "ood",
                "7",
                "5000",
                "18000",
            )
            k = r["study"], r["method"], r["objective"]
            seed = int(r["seed"])
            assert seed not in old[k]
            old[k][seed] = dict(r, line=line)
    out = []
    for m in METHODS:
        study = SUDOKU if m == "product" else NLL
        a, b = old[SUDOKU, m, "standard"], old[study, m, "nll"]
        assert sorted(a) == sorted(b) == SEEDS
        if m == "product":
            for i in SEEDS:
                repeat = old[NLL, m, "nll"][i]
                assert repeat["job_id"] != b[i]["job_id"]
                assert all(
                    repeat[k] == b[i][k]
                    for k in ("solved", "selected_epoch", "checkpoint_sha256")
                )
        values = [(int(a[i]["solved"]), int(b[i]["solved"])) for i in SEEDS]
        out.append(
            dict(
                task="sudoku",
                split="ood",
                method=m,
                **stats(values, 18000),
                standard_study=SUDOKU,
                nll_study=study,
                standard_lines=" ".join(str(a[i]["line"]) for i in SEEDS),
                nll_lines=" ".join(str(b[i]["line"]) for i in SEEDS),
            )
        )
    return out


def tables(groups, older):
    rows = [
        "# Standard loss and NLL on the same five seeds",
        "",
        "Each rate is the percentage solved, averaged over seeds 1479–1483. The ± values are sample standard deviations across seeds. The change is NLL minus standard in percentage points (pp), computed within each seed before rounding. W/T/L counts the seeds where NLL solved more, the same number, or fewer. The PDF column subtracts the two printed means and has no paired uncertainty.",
        "",
        "The first three tables use the December 13–14 release. The [audit](README.md) explains checkpoint selection, overlap and the earlier Sudoku runs.",
    ]

    def add(title, sample, pdf=True):
        rows.extend(
            [
                "",
                "## " + title,
                "",
                "| Evaluation | Method | Standard % | NLL % | Change ± SD (pp) | W/T/L |"
                + (" PDF change (pp) |" if pdf else ""),
                "|---|---|---:|---:|---:|---:|" + ("---:|" if pdf else ""),
            ]
        )

        def sign(x):
            return ("+" if float(x) > 0 else "") + x.replace("-", "−")

        for g in sample:
            label = CONDITIONS[g["task"], g["split"]]
            rows.append(
                f"| {label} | {NAMES[g['method']]} | {g['standard_mean']} ± {g['standard_sd']} | "
                f"{g['nll_mean']} ± {g['nll_sd']} | **{sign(g['delta_pp'])} ± {g['paired_sd_pp']}** | "
                f"{g['wins']}/{g['ties']}/{g['losses']} |"
                + (f" {sign(g['pdf_difference_pp'])} |" if pdf else "")
            )

    add(
        "Graph coloring on 1,200 graphs per split",
        [g for g in groups if g["task"].startswith("color")],
    )
    rows.extend(
        [
            "",
            "The larger graphs have twice the training size. Each model supplies both graph sizes. The two rows for a given color count and method share the same five trained pairs.",
        ]
    )
    add("Sudoku with hard starts", [g for g in groups if g["task"] == "sudoku"])
    rows.extend(
        [
            "",
            "RRN contains 18,000 separate test boards. SATNet ID contains the 1,000 boards used for checkpoint selection.",
        ]
    )
    add(
        "Repeated trials on one fixed problem",
        [g for g in groups if g["task"] == "golfers"],
    )
    rows.extend(
        [
            "",
            "Each seed has 500 attempts on the same Social golfers problem used in training. Product with standard loss solved 10, 1, 4, 0 and 500 attempts in seed order.",
        ]
    )
    add("Earlier Sudoku runs with soft starts", older, False)
    rows.extend(
        [
            "",
            "Product compares two arms in one release. The other two methods compare the same seeds across two releases. The later Product NLL repeat has identical checkpoint hashes at all five seeds and contributes no extra observations.",
            "",
        ]
    )
    return "\n".join(rows)


def verify_insert(groups, older):
    tex = (HERE / "paper-insert.tex").read_text()
    expected = [
        (
            f"{float(g['delta_pp']):+.2f}" if float(g["delta_pp"]) else "0.00",
            g["paired_sd_pp"],
        )
        for g in groups
    ]
    assert re.findall(r"\$([+-]?\d+\.\d+)\\pm(\d+\.\d+)\$", tex) == expected
    note = (HERE / "paired-loss.tex").read_text()
    assert re.findall(r"\$\+(\d+\.\d+)\$", note) == [g["delta_pp"] for g in older]


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    groups, pairs, budgets = load()
    older = native()
    verify_insert(groups, older)
    outputs = {
        "summary.csv": csv_text(groups),
        "pairs.csv": csv_text(pairs),
        "budgets.csv": csv_text(budgets),
        "earlier_sudoku.csv": csv_text(older),
        "TABLES.md": tables(groups, older),
    }
    for name, value in outputs.items():
        if args.write:
            (HERE / name).write_text(value, encoding="utf-8")
        else:
            assert (HERE / name).read_text(encoding="utf-8") == value, name
    print(
        "Verified 55 matched training pairs, 100 split comparisons, 20 five-seed estimates and 3 earlier Sudoku comparisons."
    )


if __name__ == "__main__":
    main()
