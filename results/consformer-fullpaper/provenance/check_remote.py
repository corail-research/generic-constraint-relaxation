"""Check small remote run records against the frozen plan and worker summaries. No weights."""

import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "receipts/paper_full_v1"


def eai(*args):
    for attempt in range(3):
        try:
            return subprocess.check_output(
                ["eai", "data", *args],
                timeout=60,
                env=dict(os.environ, EAI_PROFILE="yul201"),
                stderr=subprocess.PIPE,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def audit():
    plan = json.loads((BASE / "neural/plan.json").read_text())
    mount = plan["mount"]
    prefix = plan["base"].removeprefix("/mnt/home")
    assert prefix == "/generic_consformer/fullpaper_neural_20261213_234927"
    listing = eai(
        "content",
        "ls",
        mount,
        "--path",
        prefix,
        "--max-depth",
        "3",
        "--fields",
        "name,size,kind",
        "--format",
        "json",
    )
    sizes = {r["name"]: r["size"] for r in map(json.loads, listing.splitlines()) if r["kind"] == "file"}
    cases = []
    needed = []
    for i, lane in enumerate(plan["lanes"], 1):
        worker = json.loads((BASE / f"neural/lane{i}_results.json").read_text())
        for spec, saved in zip(lane, worker["runs"], strict=True):
            path = f"lane{i}/{spec['tag']}"
            assert spec["tag"] == saved["tag"] and sizes[path + "/selected.pt"] > 0
            cases.append((path, spec, worker, saved))
            needed.append(path + "/result.json")
            if spec["phase"] == 1:
                needed.append(path + "/validation.json")
    assert len(cases) == 240 and len(set(needed)) == len(needed) == 360
    assert all(0 < sizes[p] < 50000 for p in needed)
    total = sum(sizes[p] for p in needed)
    assert total < 4_000_000
    print("Reading", len(needed), "metadata files totaling", total, "bytes", flush=True)

    def get(path):
        with tempfile.TemporaryDirectory(prefix="consformer-ledger-") as tmp:
            eai("pull", mount, f"{prefix}/{path}:record.json", tmp)
            raw = (Path(tmp) / "record.json").read_bytes()
        assert not Path(tmp).exists() and len(raw) == sizes[path]
        return json.loads(raw), hashlib.sha256(raw).hexdigest()

    def verify(case):
        path, spec, worker, saved = case
        record, digest = get(path + "/result.json")
        assert digest == saved["result_sha256"] and record["case"] == spec and not record["smoke"], path
        assert worker["device"] == record["device"] and worker["job_id"] == record["job_id"]
        assert record["params"] == saved["params"] and record["scores"] == saved["scores"]
        lock, train = record["locked"], record["train"]
        assert lock["updates"] == saved["steps"] and lock["sha256"] == saved["sha256"]
        assert lock["checkpoint"] == plan["base"] + "/" + path + "/selected.pt"
        assert lock["epoch"] == saved["epoch"]
        if spec["phase"] == 1:
            assert lock["selection"] == "validation" and train["training"] == spec["train_count"]
            assert train["validation"] == (1000 if spec["task"] == "sudoku" else 500)
            trace, trace_sha = get(path + "/validation.json")
            assert len(trace) == lock["validation_checks"] == 500
            assert [e for e, _ in trace] == list(range(10, 5001, 10))
            assert all(math.isfinite(loss) for _, loss in trace)
            assert min(trace, key=lambda r: r[1])[0] == lock["epoch"], path
            training_hash = train["train_sha256"]
        else:
            assert lock["selection"] == "final" and lock["epoch"] == spec["epochs"]
            assert lock["validation_checks"] == 0 and lock["final_sha256"] == lock["sha256"]
            assert train["count"] == spec["train_count"]
            training_hash, trace_sha = train["sha256"], ""
        return dict(
            tag=spec["tag"],
            result_sha256=digest,
            train_sha256=training_hash,
            validation_sha256=train.get("validation_sha256", ""),
            trace_sha256=trace_sha,
            selection=lock["selection"],
            checks=lock["validation_checks"],
            epoch=lock["epoch"],
            parameters=record["params"],
            device=record["device"],
            torch=record["torch"],
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(verify, cases))
    print("Validated", len(rows), "production records and 120 validation traces.")
    with (HERE / "runtime_checks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    audit()
