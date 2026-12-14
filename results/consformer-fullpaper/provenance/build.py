"""Recompute the manuscript ledger and the single-study table from the pinned summaries."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "receipts/paper_full_v1"
GIT = "https://github.com/corail-research/generic-consformer/blob/"
START = "07731c2e42aca0fd0b6edfabcf163438d14fe06a"
END = "a339aefb9187d17d0f2842177e51149418747dde"
RECORDS = "/results/consformer-fullpaper/receipts/paper_full_v1/"
SEEDS = list(range(1479, 1484))
FIELDS = ("task", "size", "method", "objective", "split")
NAMES = dict(
    original="Original",
    dedicated="Dedicated",
    product="Product",
    lukasiewicz="Łukasiewicz",
    godel="Gödel",
    cpsat="CP-SAT",
)
SUDOKU = "sudoku_satnet_select_5x6"
NLL = "neglog_sudoku_gc_v1"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def group(name):
    rows = defaultdict(list)
    for line, row in enumerate(read(BASE / name), 2):
        row["line"] = line
        rows[tuple(row[k] for k in FIELDS)].append(row)
    return rows


def aggregate(rows):
    if len(rows) == 1:
        assert rows[0]["method"] == "cpsat"
    else:
        assert sorted(int(r["seed"]) for r in rows) == SEEDS
    values = [100 * int(r["solved"]) / int(r["total"]) for r in rows]
    return mean(values), stdev(values) if len(rows) > 1 else None


def fmt(avg, sd):
    if avg is None:
        return "…"
    return f"{avg:.2f}" + (f" ± {sd:.2f}" if sd is not None else "")


def csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def protocol():
    """Enforce equality within task and size, allowing only the intended treatment and seed."""
    plan = json.loads((BASE / "neural/plan.json").read_text())
    assert plan["sha256"] == "537bf0e5bf68c4d27c2b6c2916a39eb503630865c6cd560700478a0c9533b8a3"
    assert plan["paper_sha256"] == "a3a9edd7e6c40d3e687f748e9e518968c1067eaa6f8f5c81421871d699c30082"
    runtime = read(HERE / "runtime_checks.csv")
    by_tag = {r["tag"]: r for r in runtime}
    assert len(by_tag) == len(runtime) == 240
    assert len({(r["device"], r["torch"]) for r in runtime}) == 1
    scores = defaultdict(list)
    for row in read(BASE / "new_per_seed.csv"):
        scores[row["tag"]].append(row)
    assert set(scores) == set(by_tag)
    designs = defaultdict(set)
    splits = defaultdict(set)
    arch = defaultdict(set)
    inputs = {(r["task"], r["size"]): r for r in read(BASE / "inputs.csv")}
    for lane in plan["lanes"]:
        for spec in lane:
            k = spec["task"], str(spec["size"])
            tag = spec["tag"]
            r = by_tag[tag]
            designs[k].add(
                tuple((a, b) for a, b in sorted(spec.items()) if a not in ("method", "nll", "seed", "tag"))
            )
            splits[k].add((r["train_sha256"], r["validation_sha256"]))
            arch[k, spec["method"] == "original"].add(r["parameters"])
            for s in scores[tag]:
                assert r["result_sha256"] == s["result_sha256"] and r["epoch"] == s["selected_epoch"]
                assert s["fixed_solved"] == s["solved"]
                assert (s["input_sha256"] == r["validation_sha256"]) == (
                    k[0] == "sudoku" and s["split"] == "id"
                )
            if spec["phase"] == 1:
                assert r["selection"] == "validation" and r["checks"] == "500"
                assert len(r["trace_sha256"]) == len(r["validation_sha256"]) == 64
            else:
                assert r["selection"] == "final" and r["checks"] == "0" and not r["trace_sha256"]
                assert int(r["epoch"]) == spec["epochs"] and r["train_sha256"] == inputs[k]["train_sha256"]
                assert scores[tag][0]["input_sha256"] == inputs[k]["test_sha256"]
    assert len(designs) == len(splits) == 14
    assert all(len(v) == 1 for table in (designs, splits, arch) for v in table.values())
    for lane in range(1, 13):
        worker = json.loads((BASE / f"neural/lane{lane}_results.json").read_text())
        for r in worker["runs"]:
            assert str(r["params"]) == by_tag[r["tag"]]["parameters"]
            if "test" in r["scores"]:
                s = scores[r["tag"]][0]
                ref = inputs[s["task"], s["size"]]
                for field in ("test_draws_seen_in_train", "unique"):
                    assert (
                        str(r["scores"]["test"][field])
                        == ref["unique_test" if field == "unique" else field]
                    )
    check_cp()
    return inputs


def check_cp():
    extra = json.loads((BASE / "phase2_cpsat.json").read_text())
    for row in read(BASE / "cp_sat.csv"):
        if row["split"] == "test":
            record = next(
                r for r in extra["rows"] if (r["task"], str(r["n"])) == (row["task"], row["size"])
            )
            settings, states = extra, record["status"]
        else:
            record = json.loads(
                (BASE / "cpsat" / (row["task"] + "_" + row["split"] + "_results.json")).read_text()
            )
            assert record["verified"] and record["budget_s"] == 10 and record["job_id"] == row["job_id"]
            settings, states = record, record["states"]
        assert settings["workers"] == 6 and settings["ortools"] == "9.14.6206"
        assert record["input_sha256"] == row["input_sha256"] and sum(states.values()) == int(row["total"])
        assert (
            sum(states.get(k, 0) for k in ("FEASIBLE", "OPTIMAL")) == int(row["solved"]) == record["solved"]
        )
        assert states.get("UNKNOWN", 0) == int(row["unknown"]) and states.get("INFEASIBLE", 0) == int(
            row["infeasible"]
        )
    controls = read(BASE / "constraints.csv")
    assert len({r["constraint"] for r in controls}) == 20
    assert all(float(r["density"]) < 0.01 and float(r["additional_min_invalid"]) > 0 for r in controls)


def location(k):
    task, _, m, obj, split = k
    if split == "test":
        return 4, dict(cpsat=1107, lukasiewicz=1109, product=1111)[m]
    offset = list(("cpsat", "original", "dedicated", "product", "lukasiewicz", "godel")).index(m)
    line = (1010 if task == "sudoku" else 1027) + offset + int(offset >= 3) + 3 * (obj == "nll")
    return 3, line


def drafts(k):
    # Transcribed from the November source and December PDF identified in README.md.
    task, _, m, obj, split = k
    if obj == "nll" or split == "test":
        return "", ""
    if task == "sudoku":
        nov = dict(dedicated=55.08, product=49.22, lukasiewicz=56.39, godel=57.77)
        dec = dict(
            dedicated=(49.41, 2.57),
            product=(50.02, 1.48),
            lukasiewicz=(50.23, 3.13),
            godel=(44.79, 4.27),
            original=(49.74, 3.30),
        )
        if m not in dec:
            return "", ""
        if split == "id":
            return ("L869 100" if m in nov else ""), "3a 100"
        return ("L870 " + str(nov[m]) if m in nov else ""), "3a " + fmt(*dec[m])
    old = dict(
        cpsat=[83.08, 57.17, 53.58, 11.17],
        product=[76.25, 38.17, 50.17, 10.92],
        lukasiewicz=[33.50, 0, 0, 0],
        godel=[54.25, 3.58, 0, 0],
    )
    if m not in old:
        return "", ""
    i = 2 * (task == "color10") + (split == "ood")
    return f"L{[880, 881, 884, 885][i]} {old[m][i]:.2f}", f"3b {old[m][i]:.2f}"


def archive_lines(k):
    # Lines in the December 11 seed export. Empty standard graph rows have n=0.
    task, _, m, obj, split = k
    if task == "sudoku" and split == "ood" and m != "cpsat":
        base = dict(dedicated=2, original=5, godel=8, lukasiewicz=11, product=14)[m]
        return "15 17" if m == "product" and obj == "nll" else str(base + (obj == "nll"))
    if task.startswith("color") and obj == "nll":
        return str(
            25
            + 28 * (task == "color10")
            + 14 * (split == "id")
            + dict(godel=0, lukasiewicz=3, product=6)[m]
        )
    return ""


def role(k, inputs):
    task, size, method, _, split = k
    if task == "sudoku" and split == "id":
        return "SATNet selection split"
    if split != "test":
        return "Separate test split"
    if task in ("golfers", "magic", "interval"):
        return "One fixed CSP, 500 trials"
    overlap = int(inputs[task, size]["test_draws_seen_in_train"])
    return f"{overlap}/500 draws seen in training" if overlap else "Unseen grid inputs"


def lines(rows):
    return " ".join(str(r["line"]) for r in sorted(rows, key=lambda x: int(x.get("seed", 0))))


def build(inputs):
    prior = group("existing_per_seed.csv")
    current = group("new_per_seed.csv")
    current.update(group("cp_sat.csv"))
    ledger = []
    for index, r in enumerate(read(BASE / "comparison.csv"), 2):
        k = tuple(r[f] for f in FIELDS)
        table, line = location(k)
        nov, dec = drafts(k)
        paper = float(r["paper_pct"]) if r["paper_pct"] else None
        sd = float(r["paper_sd"]) if r["paper_sd"] else None
        history = {study: [x for x in prior[k] if x["study"] == study] for study in (SUDOKU, NLL)}
        selected = history[NLL] or history[SUDOKU]
        assert bool(selected) == bool(archive_lines(k))
        if all(history.values()):
            assert k == ("sudoku", "9", "product", "nll", "ood")
            assert len({(s["seed"], s["solved"], s["checkpoint_sha256"]) for s in prior[k]}) == 5
        if selected:
            avg, spread = aggregate(selected)
            if round(avg, 2) != paper or (sd is not None and round(spread, 2) != sd):
                verdict = "Earlier runs differ"
            else:
                verdict = "Mean and SD match" if sd is not None else "Mean matches, SD absent"
        else:
            avg = spread = None
            if paper is None:
                verdict = "Missing paper mean"
            elif dec and float(dec.split()[1]) == paper:
                verdict = "Earlier draft only"
            else:
                verdict = "No comparable earlier record"
        values = current[k]
        fresh, fresh_sd = aggregate(values)
        assert fresh == float(r["new_pct"]) and (fresh_sd is None or fresh_sd == float(r["new_sd"]))
        src = "cp_sat.csv" if r["method"] == "cpsat" else "new_per_seed.csv"
        ledger.append(
            dict(
                table=table,
                tex_line=line,
                **{f: r[f] for f in FIELDS},
                paper_pct=paper,
                paper_sd=sd,
                evidence=verdict,
                nov29_tex=nov,
                dec08_pdf_page15=dec,
                dec11_seed_export_lines=archive_lines(k),
                earlier_pct=avg,
                earlier_sd=spread,
                sudoku_study_lines=lines(history[SUDOKU]),
                nll_study_lines=lines(history[NLL]),
                earlier_records=GIT + START + RECORDS + "existing_per_seed.csv" if selected else "",
                comparison=GIT + END + RECORDS + f"comparison.csv?plain=1#L{index}",
                current_pct=fresh,
                current_sd=fresh_sd,
                current_minus_paper_pp=round(fresh - paper, 6) if paper is not None else None,
                current_role=role(k, inputs),
                current_n=len(values),
                total_per_run=values[0]["total"],
                current_solved=" ".join(
                    x["solved"] for x in sorted(values, key=lambda x: int(x.get("seed", 0)))
                ),
                current_lines=lines(values),
                current_records=GIT + END + RECORDS + src,
            )
        )
    assert len(ledger) == len(current) == 89
    neural = [row for row in ledger if row["method"] != "cpsat"]
    assert len(neural) == 72 and sum(row["paper_pct"] is not None for row in neural) == 70
    assert sum(row["paper_sd"] is not None for row in neural) == 22
    assert Counter(row["current_role"] for row in neural) == {
        "Separate test split": 40,
        "Unseen grid inputs": 8,
        "SATNet selection split": 8,
        "One fixed CSP, 500 trials": 12,
        "500/500 draws seen in training": 2,
        "42/500 draws seen in training": 2,
    }
    evidence = Counter(r["evidence"] for r in ledger)
    assert evidence == {
        "Mean and SD match": 13,
        "Mean matches, SD absent": 2,
        "Earlier runs differ": 5,
        "Earlier draft only": 20,
        "No comparable earlier record": 47,
        "Missing paper mean": 2,
    }
    print(evidence)
    return ledger


def check_sources(ledger, tex, archive):
    """Optional verification against the original local files, without copying them into Git."""
    if tex:
        assert (
            hashlib.sha256(tex.read_bytes()).hexdigest()
            == json.loads((BASE / "paper_targets.json").read_text())["sha256"]
        )
        source = tex.read_text().splitlines()
        from re import findall

        positions = Counter()
        for r in ledger:
            n = r["tex_line"]
            positions[n] += 1
            col = positions[n] + int(n == 1107 and positions[n] > 1)
            cell = source[n - 1].split("&")[col].replace(r"\multicolumn{2}{c}", "")
            numeric = list(map(float, findall(r"\d+(?:\.\d+)?", cell)))
            assert numeric == [v for v in (r["paper_pct"], r["paper_sd"]) if v is not None], (n, col, cell)
        print("Matched all 89 cells against the source manuscript.")
    if archive:
        assert (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            == "05add4b38803873a8eaf755bbf39aeaad40671b24bf3f584937882e5bbacce86"
        )
        exports = read(archive)
        history = read(BASE / "existing_per_seed.csv")
        checked = 0
        for r in ledger:
            for line in r["dec11_seed_export_lines"].split():
                a = exports[int(line) - 2]
                assert a["protocol"] == "ConsFormer" and a["n_seeds"] == "5"
                assert a["method"] == dict(original="Upstream rerun", dedicated="Dedicated fork").get(
                    r["method"], NAMES[r["method"]]
                )
                assert a["estimate"] == ("Negative log" if r["objective"] == "nll" else "Standard")
                assert (
                    a["problem"]
                    == dict(sudoku="Sudoku", color5="5-color graphs", color10="10-color graphs")[r["task"]]
                )
                assert a["test_set"] == (
                    "RRN"
                    if r["task"] == "sudoku"
                    else str(int(r["size"]) * (20 if r["split"] == "ood" else 10)) + " vertices"
                )
                assert math.isclose(float(a["mean"]), r["earlier_pct"]) and math.isclose(
                    float(a["sample_sd"]), r["earlier_sd"]
                )
                lines_key = (
                    "sudoku_study_lines"
                    if a["cohort"] in ("Standard campaign", "Earlier Product campaign")
                    else "nll_study_lines"
                )
                for seed, pos in zip(SEEDS, r[lines_key].split(), strict=True):
                    x = history[int(pos) - 2]
                    assert int(x["seed"]) == seed and math.isclose(
                        float(x["pct"]), float(a[f"seed_{seed}"])
                    )
                    assert x["total"] == a["test_instances_per_seed"]
                checked += 1
        assert checked == 21
        print("Verified 21 historical export rows, including the repeated Product NLL cohort.")


def single_study(ledger):
    cells = {tuple(r[f] for f in FIELDS): r for r in ledger}
    used = set()

    def show(task, size, method, obj, split):
        k = (task, str(size), method, "solver" if method == "cpsat" else obj, split)
        r = cells[k]
        used.add(k)
        return "[" + fmt(r["current_pct"], r["current_sd"]) + "](" + r["comparison"] + ")"

    out = [
        "# Results from the December 13–14 campaign",
        "",
        "All neural results come from one frozen training release. Each percentage is the mean ± sample SD over seeds 1479–1483. CP-SAT is a separate reference with one measurement per split. Each table value links to its row at commit `a339aef`. Read the `new_pct` and `new_sd` columns. The [cell map](paper_map.csv) lists solved counts in seed order and the exact source lines.",
        "",
        "## Separate test splits",
        "",
        "The Sudoku test contains 18,000 RRN puzzles. Each coloring split contains 1,200 graphs, including infeasible and unresolved instances. The 10-second clock was shared by each batch of up to 64 graphs. Fixed iteration limits gave identical counts in every run.",
        "",
        "| Method | Sudoku OOD | 5 colors ID | 5 colors OOD | 10 colors ID | 10 colors OOD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    methods = (
        [(m, "standard") for m in NAMES if m != "cpsat"]
        + [(m, "nll") for m in ("product", "lukasiewicz", "godel")]
        + [("cpsat", "solver")]
    )
    for m, obj in methods:
        name = NAMES[m] + (" NLL" if obj == "nll" else "")
        values = [show("sudoku", 9, m, obj, "ood")] + [
            show("color" + str(n), n, m, obj, s) for n in (5, 10) for s in ("id", "ood")
        ]
        out.append("| " + " | ".join([name] + values) + " |")
    out.extend(
        [
            "",
            "Dedicated and standard Product yield identical checkpoints for all ten graph seed and color pairs. Treat them as equivalent here. Original uses the upstream model class in the shared runner. Dedicated Sudoku uses absolute count errors. The upstream comparator uses squared errors.",
            "",
            "## Sudoku validation",
            "",
            "All eight methods scored 100.00 ± 0.00% on the 1,000 SATNet selection puzzles. CP-SAT solved all 1,000. This split was used to choose checkpoints. Report it separately from test accuracy.",
            "",
        ]
    )
    for m, obj in methods:
        show("sudoku", 9, m, obj, "id")
        r = cells["sudoku", "9", m, obj, "id"]
        assert r["current_pct"] == 100 and r["current_sd"] in (0, None)
    sections = [
        (
            "Unseen grid inputs",
            "None of these 500 test draws per size had the same input fingerprint as a training example.",
            [("nonogram", 5), ("minesweeper", 4), ("minesweeper", 5), ("minesweeper", 6)],
        ),
        (
            "Grids with training overlap",
            "Training contained 500 of the 500 Nonogram 3×3 test draws and 42 of the 500 Nonogram 4×4 draws. These aggregate scores include repeated inputs.",
            [("nonogram", 3), ("nonogram", 4)],
        ),
        (
            "Repeated attempts on fixed problems",
            "Each score uses 500 trials on a single CSP per size. Social golfers uses the same CP-SAT measurement for both objectives.",
            [("golfers", 3), ("magic", 4), ("magic", 7), ("interval", 3), ("interval", 4)],
        ),
    ]
    for title, text, tasks in sections:
        out.extend(
            [
                "## " + title,
                "",
                text,
                "",
                "| Problem | Loss | Łukasiewicz | Product | CP-SAT |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for task, n in tasks:
            name = dict(
                golfers="Social golfers",
                magic="Magic sequence",
                interval="All-interval",
                nonogram="Nonogram",
                minesweeper="Minesweeper",
            )[task]
            size = (
                "3-3-3"
                if task == "golfers"
                else f"{n}×{n}"
                if task in ("nonogram", "minesweeper")
                else str(n)
            )
            for obj in ["nll", "standard"] if task == "golfers" else ["nll"]:
                values = [show(task, n, m, obj, "test") for m in ("lukasiewicz", "product", "cpsat")]
                out.append(
                    "| "
                    + " | ".join([name + " " + size, obj.upper() if obj == "nll" else "Standard"] + values)
                    + " |"
                )
        out.append("")
    assert used == set(cells) and len(used) == 89
    return "\n".join(out)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    subprocess.run([sys.executable, "-B", str(ROOT / "verify_snapshot.py")], check=True)
    ledger = build(protocol())
    check_sources(ledger, args.tex, args.archive)
    outputs = {"paper_map.csv": csv_text(ledger), "TABLES.md": single_study(ledger)}
    for name, value in outputs.items():
        if args.write:
            (HERE / name).write_text(value)
        else:
            assert (HERE / name).read_text() == value, name
    print("Verified 89 source mappings and single-study outcomes.")


if __name__ == "__main__":
    main()
