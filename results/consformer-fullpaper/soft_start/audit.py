"""Map soft-start evidence to the December 14 manuscript, independent of later studies."""

import argparse
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance/dec14"))
from map_pdf import PDF, RUN_NAMES, csv_rows, extract, sha  # noqa: E402

SEEDS = list(range(1479, 1484))
METHODS = ("product", "lukasiewicz", "godel")


def save(name, rows, write):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if write:
        (HERE / name).write_text(buf.getvalue())
    else:
        assert (HERE / name).read_text() == buf.getvalue(), name


def records():
    path = HERE / "records.csv"
    assert (
        sha(path) == "def10295dade2351062669e8e3ffeca743b9a4a8a7b82432cbd001053443cbb4"
    )
    runs = csv_rows(path)
    assert len(runs) == 45 and len({r["checkpoint_sha256"] for r in runs}) == 40
    groups = defaultdict(dict)
    repeats = {}
    for line, r in enumerate(runs, 2):
        assert r["init"] == "soft" and r["release"] in RUN_NAMES
        assert 0 <= int(r["rrn_solved"]) <= int(r["rrn_total"]) == 18000
        seed = int(r["seed"])
        key = (r["method"], r["objective"], "ood")
        if key == ("product", "nll", "ood") and r["release"] == RUN_NAMES[1]:
            repeats[seed] = r
            continue
        assert seed not in groups[key]
        groups[key][seed] = dict(
            r, line=line, solved=r["rrn_solved"], total=r["rrn_total"]
        )
    assert sorted(repeats) == SEEDS
    for seed, r in repeats.items():
        first = groups["product", "nll", "ood"][seed]
        assert first["job_id"] != r["job_id"]
        assert all(
            r[f] == first[f]
            for f in ("rrn_solved", "selected_epoch", "checkpoint_sha256")
        )
    path = HERE.parent / "provenance/dec14/original_id.csv"
    assert (
        sha(path) == "3643af4afdacd9ca2d2854f859f3b856567f2b89504786c6a2192472b5d15558"
    )
    for line, r in enumerate(csv_rows(path), 2):
        seed = int(r["seed"])
        first = groups["original", "standard", "ood"][seed]
        assert all(
            r[f] == first[f]
            for f in (
                "job_id",
                "evaluation_sha256",
                "checkpoint_sha256",
                "selected_epoch",
            )
        )
        assert r["paired_rrn_solved"] == first["rrn_solved"] and r["total"] == "1000"
        groups["original", "standard", "id"][seed] = dict(
            r, line=line, release=RUN_NAMES[0]
        )
    assert len(groups) == 9 and all(sorted(g) == SEEDS for g in groups.values())
    return groups


def map_cells(pdf, groups):
    rows = []
    for r in extract(pdf):
        task, method, obj, split = (
            r[f] for f in ("task", "method", "objective", "split")
        )
        g = groups.get((method, obj, split)) if task == "sudoku" else None
        mu = sd = source = lines = release = ""
        if not r["pdf_pct"]:
            status = "dash"
        elif method == "cpsat":
            status = "solver reference"
        elif g:
            rates = [100 * int(g[i]["solved"]) / int(g[i]["total"]) for i in SEEDS]
            mu, sd = f"{mean(rates):.2f}", f"{stdev(rates):.2f}"
            (release,) = {v["release"] for v in g.values()}
            source = (
                "records.csv"
                if split == "ood"
                else "../provenance/dec14/original_id.csv"
            )
            lines = " ".join(str(g[i]["line"]) for i in SEEDS)
            status = "different"
            if float(mu) == float(r["pdf_pct"]):
                if not r["pdf_sd"]:
                    status = "mean matches, SD omitted"
                elif float(sd) == float(r["pdf_sd"]):
                    status = "mean and SD match"
        elif task in ("color5", "color10") and obj == "nll" and method in METHODS:
            status = "earlier candidate excluded by initialization"
        else:
            status = "no verified soft score"
        rows.append(
            dict(
                **r,
                status=status,
                soft_mean=mu,
                soft_sample_sd=sd,
                release=release,
                records=source,
                seed_lines=lines,
            )
        )
    counts = Counter(r["status"] for r in rows)
    assert counts == {
        "dash": 13,
        "solver reference": 17,
        "different": 5,
        "mean matches, SD omitted": 2,
        "mean and SD match": 2,
        "earlier candidate excluded by initialization": 12,
        "no verified soft score": 51,
    }, counts
    return rows


def differences(groups):
    rows = []
    for m in METHODS:
        a, b = (groups[m, o, "ood"] for o in ("standard", "nll"))
        ds = [(int(b[i]["solved"]) - int(a[i]["solved"])) / 180 for i in SEEDS]
        rows.append(
            dict(
                method=m,
                standard_release=a[1479]["release"],
                nll_release=b[1479]["release"],
                **{f"seed_{i}_pp": f"{x:.6f}" for i, x in zip(SEEDS, ds, strict=True)},
                mean_pp=f"{mean(ds):.2f}",
                sample_sd_pp=f"{stdev(ds):.2f}",
                wins=sum(x > 0 for x in ds),
                seeds=len(ds),
            )
        )
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=PDF)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    groups = records()
    save("cells.csv", map_cells(args.pdf, groups), args.write)
    save("paired.csv", differences(groups), args.write)
    print(
        "Verified 102 PDF positions, 9 soft-start estimates from 40 checkpoints, and 3 paired Sudoku comparisons."
    )
