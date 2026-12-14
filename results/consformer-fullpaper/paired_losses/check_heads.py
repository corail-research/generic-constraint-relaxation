"""Optional EAI refresh of output-head hashes. Reads small metadata records only."""

import csv
import hashlib
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
from check_remote import BASE, eai  # noqa: E402


def collect():
    plan = json.loads((BASE / "neural/plan.json").read_text())
    prefix = plan["base"].removeprefix("/mnt/home")
    mount = plan["mount"]
    assert prefix == "/generic_consformer/fullpaper_neural_20261213_234927"
    assert mount == "snow.home.leo_boisvert"
    pending = {}
    for i, lane in enumerate(plan["lanes"], 1):
        worker = json.loads((BASE / f"neural/lane{i}_results.json").read_text())
        for case, saved in zip(lane, worker["runs"], strict=True):
            if case["task"] not in ("sudoku", "color5", "color10", "golfers") or case[
                "method"
            ] not in ("product", "lukasiewicz", "godel"):
                continue
            assert case["tag"] == saved["tag"] and re.fullmatch(
                "[a-z0-9_]+", case["tag"]
            )
            path = f"lane{i}/{case['tag']}/result.json"
            pending[path] = (case, saved, worker["job_id"])
    assert len(pending) == 110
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
    sizes = {
        r["name"]: r["size"]
        for r in map(json.loads, listing.splitlines())
        if r["kind"] == "file"
    }
    total = sum(sizes[p] for p in pending)
    assert all(0 < sizes[p] < 50000 for p in pending) and total < 1000000
    print(
        "Reading", len(pending), "metadata records totaling", total, "bytes", flush=True
    )

    def get(path):
        case, saved, job = pending[path]
        with tempfile.TemporaryDirectory(prefix="consformer-pair-") as tmp:
            eai("pull", mount, f"{prefix}/{path}:record.json", tmp)
            raw = (Path(tmp) / "record.json").read_bytes()
        assert not Path(tmp).exists() and len(raw) == sizes[path]
        record = json.loads(raw)
        assert hashlib.sha256(raw).hexdigest() == saved["result_sha256"]
        assert (
            record["case"] == case and record["job_id"] == job and not record["smoke"]
        )
        assert (
            record["locked"]["sha256"] == saved["sha256"]
            and record["scores"] == saved["scores"]
        )
        assert re.fullmatch("[0-9a-f]{64}", record["initial_head"])
        return dict(
            tag=case["tag"],
            result_sha256=saved["result_sha256"],
            initial_head_sha256=record["initial_head"],
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(get, sorted(pending)))
    with (HERE / "heads.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified all result hashes and temporary directory cleanup.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    collect()
