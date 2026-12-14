"""Map the exact December 14 PDF to independent run records. Requires Poppler pdftotext."""

from collections import Counter
from pathlib import Path
import csv
import json
import re
import hashlib
import subprocess
import sys
import argparse
import io
import tarfile
import math
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "receipts/paper_full_v1"
SHA = "4431ec2a80e41ad0f8e8e60ddba0a9f779f32142fb75c00ff0576064c4188937"
PDF = Path.home() / "Downloads/Generic_CSP_Transformer_Majeed_CPAIOR27.pdf"
GH = "https://github.com/corail-research/generic-consformer/blob/"
PRIOR = GH + "07731c2e42aca0fd0b6edfabcf163438d14fe06a/results/consformer-fullpaper/receipts/paper_full_v1/"
FRESH = GH + "a339aefb9187d17d0f2842177e51149418747dde/results/consformer-fullpaper/receipts/paper_full_v1/"
NAMES = {
    "original": "Original",
    "dedicated": "Dedicated",
    "product": "Product",
    "lukasiewicz": "Łukasiewicz",
    "godel": "Gödel",
    "cpsat": "CP-SAT",
}
KEY = ("task", "size", "method", "objective", "split")
HISTORY = ("sudoku_satnet_select_5x6", "neglog_sudoku_gc_v1")
METHODS = [
    ("cpsat", "solver"),
    ("original", "standard"),
    ("dedicated", "standard"),
    ("product", "standard"),
    ("lukasiewicz", "standard"),
    ("godel", "standard"),
    ("product", "nll"),
    ("lukasiewicz", "nll"),
    ("godel", "nll"),
]
COLUMNS = [("sudoku", "9"), ("color5", "5"), ("color10", "10")]
ADDITIONAL = [
    ("golfers", "3"),
    ("golfers", "3"),
    ("magic", "4"),
    ("magic", "7"),
    ("interval", "3"),
    ("interval", "4"),
    ("nonogram", "3"),
    ("nonogram", "4"),
    ("nonogram", "5"),
    ("minesweeper", "4"),
    ("minesweeper", "5"),
    ("minesweeper", "6"),
]
DIGITS = r"(?:\d+(?:\.\d+)?)"
RUN_NAMES = ["sudoku_satnet_20261209_193622", "neglog_sudoku_gc_20261210_154901"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return tuple(row[k] for k in KEY)


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def output(name, rows, write):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if write:
        (HERE / name).write_text(f.getvalue())
    else:
        assert (HERE / name).read_text() == f.getvalue(), name


def extract(path):
    assert sha(path) == SHA, "This map requires the exact December 14 PDF"
    pages = subprocess.check_output(["pdftotext", "-layout", str(path), "-"]).decode().split("\f")
    assert "Table 3." in pages[13] and "Table 4." in pages[14]
    rows = []
    labels = [
        "CP-SAT (OR-Tools)",
        "ConsFormer (orig.)",
        "Dedicated",
        "Product",
        "Łukasiewicz",
        "Gödel",
        "Product (NLL)",
        "Łukasiewicz (NLL)",
        "Gödel (NLL)",
    ]
    for i, (label, (method, obj)) in enumerate(zip(labels, METHODS, strict=True), 1):
        (line,) = [
            s.strip() for s in pages[13].splitlines() if re.match(re.escape(label) + r"\s+\d", s.strip())
        ]
        matches = re.findall(rf"({DIGITS})\s*(?:±\s*)?({DIGITS}|\.\.\.)", line[len(label) :])
        assert len(matches) == 6, (label, matches)
        for j, (value, sd) in enumerate(matches):
            task, size = COLUMNS[j // 2]
            rows.append(
                dict(
                    page=14,
                    table=3,
                    row=i,
                    column=j + 1,
                    task=task,
                    size=size,
                    method=method,
                    objective=obj,
                    split=("id", "ood")[j % 2],
                    pdf_pct=value,
                    pdf_sd="" if sd == "..." else sd,
                    printing="SD placeholder" if sd == "..." else "numeric",
                )
            )
    for i, (label, method) in enumerate(
        [
            ("CP-SAT", "cpsat"),
            ("ConsFormer", "original"),
            ("Łukas. (NLL)", "lukasiewicz"),
            ("Product (NLL)", "product"),
        ],
        1,
    ):
        (line,) = [
            s.strip()
            for s in pages[14].splitlines()
            if s.strip().startswith(label + " ")
            and len(s.strip()[len(label) :].split()) == 12
            and re.fullmatch(r"[0-9. -]+", s.strip()[len(label) :])
        ]
        for j, ((task, size), value) in enumerate(zip(ADDITIONAL, line[len(label) :].split(), strict=True)):
            assert re.fullmatch(DIGITS + "|-", value)
            assert (value == "-") == (method == "original" or (method == "cpsat" and j == 1))
            obj = "standard" if j == 1 else "nll"
            rows.append(
                dict(
                    page=15,
                    table=4,
                    row=i,
                    column=j + 1,
                    task=task,
                    size=size,
                    method=method,
                    objective="solver" if method == "cpsat" else obj,
                    split="test",
                    pdf_pct="" if value == "-" else value,
                    pdf_sd="",
                    printing="dash" if value == "-" else "mean only",
                )
            )
    measured = [r for r in rows if r["pdf_pct"]]
    assert len(rows) == 102 and len(measured) == len(set(map(key, measured))) == 89
    assert len([r for r in measured if r["method"] != "cpsat"]) == 72
    assert sum(r["printing"] == "SD placeholder" for r in measured) == 3
    return rows


def summary(rows):
    if not rows:
        return "", ""
    if "seed" in rows[0]:
        assert sorted(int(r["seed"]) for r in rows) == list(range(1479, 1484))
    else:
        assert len(rows) == 1 and rows[0]["method"] == "cpsat"
    x = [100 * int(r["solved"]) / int(r["total"]) for r in rows]
    return f"{mean(x):.2f}", f"{stdev(x):.2f}" if len(x) > 1 else ""


def settings(r):
    task, _, method, _, split = key(r)
    if r["printing"] == "dash":
        return "No separate measure", "No separate measure"
    if method == "cpsat":
        return (
            "p. 13 and p. 21" if task.startswith("color") else "p. 13 and pp. 21–22",
            "OR-Tools 9.14, Intel i7-10750H (6 cores). "
            + (
                "10 s per graph. Infeasible counts as unsolved."
                if task.startswith("color")
                else "Solver timeout and repeat count unspecified."
            ),
        )
    if split != "test":
        common = "3 heads, 5000 epochs, batch 512, LR 0.0001, dropout 10%. "
        if task == "sudoku":
            return (
                "pp. 12–14, 21",
                common + "7 layers, rho 0.5, no masked RPE, 2000 iterations. SATNet train and ID, RRN OOD.",
            )
        k = 5 if task == "color5" else 10
        return (
            "pp. 12–14, 21",
            common
            + f"{4 if k == 5 else 7} layers, rho 0.3, {10 * k}/{20 * k} vertices ID/OOD, 10 s per graph (about {2300 if k == 5 else 1450} steps). Infeasible counts as unsolved.",
        )
    common = "4 layers, 3 heads, 1D APE, learned RPE, rho 0.5, 500 trials, 2000 test steps. "
    if task in ("nonogram", "minesweeper"):
        grid = "p(shaded)=0.5" if task == "nonogram" else "p(mine)=0.2, p(hint if safe)=0.6"
        return "pp. 12–15, 21–22", common + f"Up to 4000 epochs, 4096 training grids, {grid}."
    return (
        "pp. 12–15, 21–22",
        common + "Up to 2000 epochs, 512 random assignments per epoch for one fixed CSP at each size.",
    )


def history_protocol(r):
    task, _, m, obj, split = key(r)
    if task == "sudoku":
        if m == "original" and split == "id":
            return "Upstream, soft start, no RPE, 7 layers, 5000 epochs. Same 1000 SATNet boards used for selection and scoring after 2000 steps. Paired RRN means differ."
        impl = "upstream" if m == "original" else "CPMpy"
        return f"{impl}, soft start, no RPE, 7 layers, 5000 epochs. 9000 SATNet train, 1000 SATNet select, 18000 RRN scored at 2000 steps."
    five = task == "color5"
    return (
        f"CPMpy, hard start, masked attention, {3 if five else 7} layers, {3000 if five else 5000} epochs. "
        f"8500 train, 500 select, 1200 graphs per split, fixed {2300 if five else 1450} steps. No wall-clock cutoff."
    )


def describe(r, prior):
    task, _, m, obj, split = key(r)
    if r["printing"] == "dash":
        return (
            "No separate score",
            "Same solver problem as the preceding column."
            if m == "cpsat"
            else "No ConsFormer measurement printed.",
        )
    if m == "cpsat":
        if task.startswith("color"):
            return (
                "Earlier table only",
                "November 29 Table 3b has the same percentage. The script alone cannot verify its run or SD.",
            )
        return (
            "Solver reference only",
            "Single later reference. Original run, time limit and replication unavailable.",
        )
    if prior:
        a, b = summary(prior)
        if float(a) != float(r["pdf_pct"]) or (r["pdf_sd"] and float(r["pdf_sd"]) != float(b)):
            return (
                "Different aggregate",
                "Same method and split, different estimate. No matching five-seed result identified.",
            )
        if task == "color5":
            return (
                "Mean and SD match",
                "Six matching cells use 3 layers and 3000 epochs in the archive. PDF states 4 and 5000.",
            )
        if task == "color10":
            return (
                "Mean and SD match",
                "Same depth and epoch count. The archived runner uses a step cap and H100.",
            )
        if split == "id":
            return (
                "Mean and SD match",
                "Both split results in each original evaluation file. ID doubles as selection. The paired RRN mean differs.",
            )
        if not r["pdf_sd"]:
            return (
                "Mean only matches",
                "PDF leaves SD blank. Candidate SD is calculated from the archived runs.",
            )
        return "Mean and SD match", "A zero score alone is weak evidence of provenance."
    if task == "sudoku":
        return (
            "No linked earlier runs",
            "The earlier fork studies record SATNet selection losses and RRN scores. Neither establishes SATNet solve rates.",
        )
    if task.startswith("color"):
        return "No linked earlier runs", (
            "Caption equates the two graph losses. A separate run is unverified."
            if m in ("dedicated", "product")
            else "No standard-loss seed records identified for this PDF result."
        )
    if task in ("minesweeper", "nonogram"):
        return (
            "No linked earlier runs",
            "Separate replay used 1000 epochs. The PDF permits up to 4000. Actual stopping epoch unknown.",
        )
    if task == "interval":
        return (
            "No linked earlier runs",
            "Separate replay used masked RPE. Appendix B specifies learned RPE.",
        )
    return (
        "No linked earlier runs",
        "Repeated attempts on a fixed CSP. Historical trial counts per seed and stopping rule unverified.",
    )


def verify_archives(workspace, reference):
    """Reconcile the dated export, local release files and job receipts with Git records."""
    archive = workspace / "outputs/consformer-loss-uncertainty-20261211/seed_uncertainty.csv"
    assert sha(archive) == "05add4b38803873a8eaf755bbf39aeaad40671b24bf3f584937882e5bbacce86"
    export = csv_rows(archive)
    rows = csv_rows(BASE / "existing_per_seed.csv")
    records = {(r["study"], key(r), int(r["seed"])): r for r in rows}
    assert len(records) == 155
    hashes = json.loads((BASE / "neural/plan.json").read_text())["parents"]
    seen = set()
    for i, study in enumerate(HISTORY):
        folder = workspace / "receipts" / study
        plan = json.loads((folder / "plan.json").read_text())
        assert plan["campaign"] == RUN_NAMES[i]
        assert sha(folder / "release.tar.gz") == plan["sha256"] == hashes[i]
        with tarfile.open(folder / "release.tar.gz") as tar:
            for f in ["settings.json", "worker.py", "lane.py"] + (["color.py", "data.py"] if i else []):
                assert tar.extractfile(f).read() == (folder / "source" / f).read_bytes()
        assert all(
            s["hard_random_init"] is False and s["epochs"] == 5000 and s["rpe"] == "no"
            for s in json.loads((folder / "source/settings.json").read_text())
        )
        for lane in range(1, 9):

            def load(kind):
                return json.loads((folder / f"lane{lane}_{kind}.json").read_text())

            job, status, data = map(load, ["job", "status", "results"])
            assert (
                job["id"] == status["job_id"]
                and status["status"] == "done"
                and job["resources"]["gpuModel"] == "H100"
            )
            assert plan["sha256"] in str(job["command"])
            for a in data["arms"]:
                assert not a["smoke"]
                if i:
                    assert a["negative_log"]
                    m, t, loss, scores, epoch, digest = (
                        a["method"],
                        a["task"],
                        "nll",
                        a["scores"],
                        a["selected_epoch"],
                        a["sha256"],
                    )
                else:
                    assert a["selection"]["validation_calls"] == 500 and a["budget"] == 2000
                    m, t = a["arm"].removesuffix("_neglog"), "sudoku"
                    loss = "nll" if a["arm"].endswith("_neglog") else "standard"
                    scores, epoch, digest = {"ood": a}, a["selection"]["best_epoch"], a["best_sha256"]
                for split, score in scores.items():
                    k = (t, dict(COLUMNS)[t], m, loss, split)
                    u = study, k, a["seed"]
                    r = records[u]
                    assert u not in seen and (int(r["solved"]), int(r["total"])) == (
                        score["solved"],
                        score["total"],
                    )
                    assert (r["job_id"], int(r["selected_epoch"]), r["checkpoint_sha256"]) == (
                        job["id"],
                        epoch,
                        digest,
                    )
                    seen.add(u)
    assert seen == set(records)
    n = 0
    for r in reference:
        for j in r["dec11_seed_export_lines"].split():
            a = export[int(j) - 2]
            group = HISTORY[1 if a["cohort"] == "Current campaign" else 0]
            for seed in range(1479, 1484):
                old = records[group, key(r), seed]
                assert math.isclose(float(old["pct"]), float(a[f"seed_{seed}"]))
                assert old["total"] == a["test_instances_per_seed"]
                n += 1
    assert n == 105
    jobdir = workspace / "receipts/retry1/controls"
    controls = json.loads((jobdir / "controls_results.json").read_text())
    assert json.loads((jobdir / "job.json").read_text())["id"] == "d8bff43e-824e-40bb-bfc0-204f05c885d9"
    assert {c["case"] for c in controls} == {r["constraint"] for r in csv_rows(BASE / "constraints.csv")}
    for c in controls:
        assert c["supported"] and not c["problems"]
        for d in ("0", "1", "2"):
            assert c["loss"][d]["sol"]["max"] == 0 and c["loss"][d]["non-sol"]["min"] > 0
    print(
        "Checked both releases, all 155 archived scores, 105 scores in the dated export and 20 earlier controls."
    )


def build(pdf, workspace=None):
    records = extract(pdf)
    reference = csv_rows(HERE.parent / "paper_map.csv")
    if workspace:
        verify_archives(workspace, reference)
    refs = {key(r): r for r in reference}
    assert set(refs) == {key(r) for r in records if r["pdf_pct"]}
    prior = csv_rows(BASE / "existing_per_seed.csv")
    paired = csv_rows(HERE / "original_id.csv")
    for entry in paired:
        (rrn,) = [
            x
            for x in prior
            if x["method"] == "original" and x["study"] == HISTORY[0] and x["seed"] == entry["seed"]
        ]
        assert all(rrn[k] == entry[k] for k in ("checkpoint_sha256", "selected_epoch", "job_id"))
        assert rrn["solved"] == entry["paired_rrn_solved"] and entry["total"] == "1000"
        assert key(entry) == ("sudoku", "9", "original", "standard", "id")
        if workspace:
            (lane,) = [
                f
                for f in (workspace / "receipts" / HISTORY[0]).glob("lane*_results.json")
                if entry["evaluation_sha256"] in f.read_text()
            ]
            assert any(
                x["evaluation_sha256"] == entry["evaluation_sha256"]
                and x["best_sha256"] == entry["checkpoint_sha256"]
                for x in json.loads(lane.read_text())["arms"]
            )
        entry["study"] = HISTORY[0]
    new = csv_rows(BASE / "new_per_seed.csv")
    cp = csv_rows(BASE / "cp_sat.csv")
    result = []
    for r in records:
        k = key(r)
        tracked = bool(r["pdf_pct"])
        ref = refs[k] if tracked else {}
        source = paired if k == key(paired[0]) else prior
        matched = [(i, x) for i, x in enumerate(source, 2) if key(x) == k] if tracked else []
        studies = [[x for _, x in matched if x["study"] == s] for s in HISTORY]
        if all(studies):
            assert k == ("sudoku", "9", "product", "nll", "ood")
            assert len({(x["seed"], x["checkpoint_sha256"], x["solved"]) for _, x in matched}) == 5
        earlier = sorted(studies[1] or studies[0], key=lambda x: int(x["seed"]))
        a, b = summary(earlier)
        evidence, note = describe(r, earlier)
        page, protocol = settings(r)
        is_cp = r["method"] == "cpsat"
        comparison = [x for x in (cp if is_cp else new) if key(x) == k] if tracked else []
        f, g = summary(comparison)
        if tracked:
            assert float(f) == round(float(ref["current_pct"]), 2)
            if not is_cp:
                assert float(g) == round(float(ref["current_sd"]), 2)
        if earlier and source is prior:
            assert float(a) == round(float(ref["earlier_pct"]), 2) and float(b) == round(
                float(ref["earlier_sd"]), 2
            )
        if tracked and not is_cp:
            common = "AdamW, random domain values, A100-SXM4-40GB. Five seeds claimed. Checkpoint rule and seed IDs unspecified."
        else:
            common = ""
        details = "H100, seeds 1479–1483, AdamW, LR 0.0001, batch 512, dropout 10%, 3 heads. Earliest minimum of ten-step validation loss every 10 epochs."
        attribution = "No run ID in PDF" if tracked else "No score"
        if not tracked:
            comparison_note = ""
        elif is_cp:
            comparison_note = "One CP-SAT reference, 6 workers, 10 s, OR-Tools 9.14.6206."
        elif r["table"] == 3:
            comparison_note = "Hard start, minimum validation loss, 5000 epochs. " + (
                "7 layers. SATNet ID used for selection."
                if r["task"] == "sudoku"
                else ("4" if r["task"] == "color5" else "7") + " layers. Timed batches plus fixed cap."
            )
        else:
            comparison_note = "Hard start, final checkpoint. " + (
                "1000 epochs, learned RPE."
                if r["task"] in ("nonogram", "minesweeper")
                else "2000 epochs, " + ("masked" if r["task"] == "interval" else "learned") + " RPE."
            )
        result.append(
            dict(
                **r,
                pdf_protocol_pages=page,
                pdf_common=common,
                pdf_task=protocol,
                attribution=attribution,
                evidence=evidence,
                note=note,
                earlier_mean=a,
                earlier_sample_sd=b,
                earlier_campaigns=" ".join(RUN_NAMES[i] for i, group in enumerate(studies) if group),
                earlier_common=details if earlier else "",
                earlier_protocol=history_protocol(r) if earlier else "",
                earlier_solved_in_seed_order=" ".join(x["solved"] for x in earlier),
                earlier_total_per_seed=earlier[0]["total"] if earlier else "",
                earlier_selected_epochs=" ".join(x["selected_epoch"] for x in earlier),
                export_lines=ref.get("dec11_seed_export_lines", ""),
                sudoku_run_lines="2 3 4 5 6" if source is paired else ref.get("sudoku_study_lines", ""),
                nll_run_lines=ref.get("nll_study_lines", ""),
                earlier_records="original_id.csv"
                if source is paired
                else (PRIOR + "existing_per_seed.csv" if earlier else ""),
                separate_replay_mean=f,
                separate_replay_sd=g,
                separate_replay_protocol=comparison_note,
                separate_replay_role=ref.get("current_role", ""),
                separate_replay_lines=ref.get("current_lines", ""),
                separate_replay_file=ref.get("current_records", ""),
            )
        )
    count = Counter(r["evidence"] for r in result)
    print(count)
    assert count == {
        "Mean and SD match": 14,
        "Mean only matches": 2,
        "Different aggregate": 5,
        "No linked earlier runs": 51,
        "Earlier table only": 4,
        "Solver reference only": 13,
        "No separate score": 13,
    }
    return result


def controls():
    checks = csv_rows(BASE / "constraints.csv")
    out = []
    for name in dict.fromkeys(x["constraint"] for x in checks):
        rows = [(i, r) for i, r in enumerate(checks, 2) if r["constraint"] == name]
        assert len(rows) == 3 and {r["method"] for i, r in rows} == {"godel", "lukasiewicz", "product"}
        assert all(
            float(r["density"]) < 0.01
            and r["all_solutions_passed"] == "True"
            and float(r["additional_min_invalid"]) > 0
            for i, r in rows
        )
        out.append(
            dict(
                pdf_page=15,
                claim="20 supported global constraints and functions",
                constraint=name,
                check="CP-SAT solutions and sampled invalid assignments across all three relaxations",
                solutions_per_method=rows[0][1]["solutions"],
                additional_invalid_per_method=rows[0][1]["additional_invalid_draws"],
                result="Passed on checked assignments",
                lines=" ".join(str(i) for i, r in rows),
                source=FRESH + "constraints.csv",
            )
        )
    assert len(out) == 20
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, default=PDF)
    p.add_argument("--workspace", type=Path)
    p.add_argument("--write", action="store_true")
    opts = p.parse_args()
    subprocess.run([sys.executable, "-B", str(HERE.parent / "build.py")], check=True)
    output("results.csv", build(opts.pdf, opts.workspace), opts.write)
    output("controls.csv", controls(), opts.write)
