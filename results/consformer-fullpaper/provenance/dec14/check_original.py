"""Recover the paired SATNet score omitted by the original Sudoku summary writer."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from map_pdf import HISTORY, RUN_NAMES, output


def read_metadata(*args):
    return subprocess.check_output(
        ["eai", "data", *args], env=dict(os.environ, EAI_PROFILE="yul201"), timeout=40
    )


def collect(workspace):
    folder = workspace / "receipts" / HISTORY[0]
    mount = "snow.home.leo_boisvert"
    planned = []
    for path in sorted(folder.glob("lane*_results.json")):
        for a in json.loads(path.read_text())["arms"]:
            if a["arm"] != "original":
                continue
            remote = Path(a["evaluation"].removeprefix("/mnt/home"))
            assert (
                remote.parent
                == Path("/generic_consformer")
                / RUN_NAMES[0]
                / "runs"
                / ("v" + str(a["replicate"]))
                / "original/results"
            )
            listing = read_metadata(
                "content",
                "ls",
                mount,
                "--path",
                str(remote.parent),
                "--max-depth",
                "1",
                "--fields",
                "name,size",
                "--format",
                "json",
            )
            (size,) = [i["size"] for i in map(json.loads, listing.splitlines()) if i["name"] == remote.name]
            job = json.loads(path.with_name(path.name.replace("results", "job")).read_text())["id"]
            planned.append((a["seed"], a, remote, size, job))
    assert len(planned) == 5 and sum(q[3] for q in planned) < 10000
    results = []
    for seed, a, remote, size, job in sorted(planned):
        with tempfile.TemporaryDirectory(prefix="consformer-paired-id-") as temp:
            read_metadata("pull", mount, str(remote) + ":scores.csv", temp)
            raw = (Path(temp) / "scores.csv").read_bytes()
        assert not Path(temp).exists() and len(raw) == size
        assert hashlib.sha256(raw).hexdigest() == a["evaluation_sha256"]
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        assert len(rows) == 2 and all(
            r["model_name"] == remote.name and int(r["test_iter"]) == 2000 for r in rows
        )
        acc = {r["dataset_name"]: float(r["instance_accuracy"]) for r in rows}
        assert round(acc["sudoku_47_64"] * 18000) == a["solved"]
        results.append(
            dict(
                task="sudoku",
                size=9,
                method="original",
                objective="standard",
                split="id",
                seed=seed,
                solved=round(acc["sudoku_39_50"] * 1000),
                total=1000,
                paired_rrn_solved=a["solved"],
                selected_epoch=a["selection"]["best_epoch"],
                checkpoint_sha256=a["best_sha256"],
                evaluation_sha256=a["evaluation_sha256"],
                job_id=job,
            )
        )
    output("original_id.csv", results, True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    collect(Path(sys.argv[1]).resolve())
