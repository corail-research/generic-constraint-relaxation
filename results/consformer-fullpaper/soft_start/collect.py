"""Refresh the small historical Sudoku manifest from the two original releases and EAI."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance/dec14"))
from check_original import read_metadata  # noqa: E402
from map_pdf import HISTORY, RUN_NAMES, sha, csv_rows  # noqa: E402
from audit import save  # noqa: E402

DIGESTS = (
    "2443cc80c2cb4129ee337a74e8c215d09ff41599eebd55db4efbe0e675c20a72",
    "a305146c635406bbd679330d412ea660fd012d3c3ac45c9c0e95cb937484b099",
)
MOUNT = "snow.home.leo_boisvert"
ARMS = ("dedicated", "godel", "lukasiewicz", "product", "product_neglog")
FORK = "f3a9a09f93127cec84e688b8a572641126bd6ff2"


def inspect(folder, i):
    plan = json.loads((folder / "plan.json").read_text())
    assert sha(folder / "release.tar.gz") == plan["sha256"] == DIGESTS[i]
    assert plan["campaign"] == RUN_NAMES[i] and plan["fork"] == FORK
    with tarfile.open(folder / "release.tar.gz") as tar:

        def get(name):
            return tar.extractfile(name).read().decode()

        settings = json.loads(get("settings.json"))
        assert len(settings) == 5 and all(
            s["hard_random_init"] is False for s in settings
        )
        assert "params = entry.HYPERPARAMS[index].copy()" in get("worker.py")
        assert ('params["log_loss"] = True' in get("worker.py")) == bool(i)
        assert "entry.main((train_problem, train_problem)" in get("worker.py")
        assert "entry.main((train_problem, final_problem)" in get("worker.py")
        assert "torch.softmax(noise, dim=-1)" in get(
            "fork/cpmpy/consformer/model/solvers.py"
        )
        assert (
            'random_assignment(batched_inputs, batched_domain_mask, self.hyperparams.get("hard_random_init", False))'
            in get("fork/cpmpy/consformer/model/trainer.py")
        )
        solver = get("fork/cpmpy/solvers/consformer.py")
        assert (
            'hard_random_init=get_hyperparameters(D, hyperparams)["hard_random_init"]'
            in solver
        )
        assert (
            "random_assignment(one_hot_values, domain_mask, hard_random_init)" in solver
        )
        assert (
            get("official/consformer/trainer.py").count(
                "torch.softmax(torch.rand(inputs[unfilled_inds].size()), dim=-1)"
            )
            >= 2
        )
        if i:
            assert "return random_assignment(zeros,zeros,hard_random_init=True)" in get(
                "color.py"
            )
        data = get("data.json")
    return plan, settings, data


def plan_records(workspace):
    todo = {}
    for i, study in enumerate(HISTORY):
        folder = workspace / "receipts" / study
        plan, settings, data = inspect(folder, i)
        if not i:
            common = (settings, data)
        assert common == (settings, data)
        prefix = "/generic_consformer/" + RUN_NAMES[i]
        listing = read_metadata(
            "content",
            "ls",
            MOUNT,
            "--path",
            prefix,
            "--max-depth",
            str(4 - i),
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
        for lane, tasks in enumerate(plan["lanes"], 1):

            def lane_file(name):
                return json.loads((folder / f"lane{lane}_{name}.json").read_text())

            job, status, result = map(lane_file, ("job", "status", "results"))
            assert (
                job["id"] == status["job_id"]
                and status["status"] == "done"
                and status["exit_code"] == 0
            )
            assert (
                DIGESTS[i] in str(job["command"])
                and job["resources"]["gpuModel"] == "H100"
            )
            assert result["completed"] == len(tasks)
            for a in result["arms"]:
                if i and (a["task"] != "sudoku" or a["method"] not in ARMS[1:4]):
                    continue
                arm = a["method" if i else "arm"]
                seed = a["seed"]
                assert (["sudoku", arm, seed] if i else [arm, seed - 1478]) in tasks
                sub = (
                    f"cases/sudoku_{arm}_{seed}" if i else f"runs/v{seed - 1478}/{arm}"
                )
                base = prefix + "/" + sub
                assert "/mnt/home" + base == (
                    str(Path(a["result"]).parent) if i else a["folder"]
                )
                assert base not in todo
                todo[base] = (
                    i,
                    arm,
                    seed,
                    a,
                    job["id"],
                    settings,
                    {n: sizes[sub + "/" + n + ".json"] for n in ("runtime", "result")},
                )
    assert len(todo) == 45
    sizes = [size for item in todo.values() for size in item[-1].values()]
    assert all(0 < s < 10000 for s in sizes) and sum(sizes) < 200000
    print(
        "Reading",
        len(sizes),
        "metadata files totaling",
        sum(sizes),
        "bytes",
        flush=True,
    )
    return todo


def verify(item):
    base, (i, arm, seed, a, job, settings, sizes) = item

    def read(name):
        with tempfile.TemporaryDirectory(prefix="soft-sudoku-") as temp:
            read_metadata("pull", MOUNT, f"{base}/{name}.json:record.json", temp)
            raw = (Path(temp) / "record.json").read_bytes()
        assert not Path(temp).exists() and len(raw) == sizes[name]
        return json.loads(raw), hashlib.sha256(raw).hexdigest()

    cfg, cfg_digest = read("runtime")
    score, score_digest = read("result")
    for obj in (cfg, score):
        assert obj["seed"] == seed and obj["arm"] == arm and not obj["smoke"]
    assert cfg["source"] == score["source"] and "H100" in cfg["gpu"]
    nll = bool(i) or arm == "product_neglog"
    if arm != "original":
        hp = cfg["args"]
        assert hp == dict(settings[ARMS.index(arm)], log_loss=nll)
        assert hp["hard_random_init"] is False and "hrinit-False_" in score["best"]
        assert (
            hp["epochs"] == 5000 and hp["layer_count"] == 7 and hp["batch_size"] == 512
        )
        assert cfg["source"] == FORK
    else:
        assert cfg["args"] == dict(epochs=5000, threshold=0.5)
        assert cfg["source"] == "1479d0e1c01666d5ed395e0071a367aca536788c"
    sel = score["selection"]
    assert (sel["training_rows"], sel["selection_rows"], sel["validation_calls"]) == (
        9000,
        1000,
        500,
    )
    assert (
        sel["selection_file"] == "sudoku_39_50_test.pt"
        and score["budget"] == 2000
        and score["total"] == 18000
    )
    assert sel["best_sha256"] == score["best_sha256"]
    assert math.isclose(score["accuracy"] * 18000, score["solved"], abs_tol=0.002)
    if i:
        assert a["negative_log"] and a["scores"]["ood"]["solved"] == score["solved"]
        assert (
            a["sha256"] == score["best_sha256"]
            and a["selected_epoch"] == sel["best_epoch"]
        )
    else:
        assert a == score
    return dict(
        release=RUN_NAMES[i],
        method=arm.removesuffix("_neglog"),
        objective="nll" if nll else "standard",
        seed=seed,
        init="soft",
        rrn_solved=score["solved"],
        rrn_total=score["total"],
        selected_epoch=sel["best_epoch"],
        job_id=job,
        checkpoint_sha256=score["best_sha256"],
        evaluation_sha256=score["evaluation_sha256"],
        runtime_sha256=cfg_digest,
        result_sha256=score_digest,
    )


def collect(workspace):
    todo = plan_records(workspace)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(verify, sorted(todo.items())))
    print(
        "Verified 45 pairs of configuration and score records, including temporary directory cleanup."
    )
    path = workspace / "publication-checkout/results/sudoku-rrn/results.json"
    raw = path.read_bytes()
    assert (
        hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        == "54622f668e3e3b034336051b2ee716f9f7791aa1"
    )
    published = json.loads(raw)["runs"]
    export = (
        workspace / "outputs/consformer-loss-uncertainty-20261211/seed_uncertainty.csv"
    )
    assert (
        sha(export)
        == "05add4b38803873a8eaf755bbf39aeaad40671b24bf3f584937882e5bbacce86"
    )
    table = csv_rows(export)
    for r in rows:
        if r["release"] == RUN_NAMES[0]:
            (v,) = [
                v
                for v in published
                if v["checkpoint"]["sha256"] == r["checkpoint_sha256"]
            ]
            assert (
                v["seed"] == r["seed"]
                and v["rrn_solved"] == r["rrn_solved"]
                and v["evaluation_sha256"] == r["evaluation_sha256"]
            )
        line = {
            "dedicated": 2,
            "original": 5,
            "product": 14,
            "godel": 8,
            "lukasiewicz": 11,
        }[r["method"]]
        if r["objective"] == "nll":
            line += 3 if r["release"] == RUN_NAMES[0] else 1
        assert (
            round(float(table[line - 2]["seed_" + str(r["seed"])]) * 180)
            == r["rrn_solved"]
        )
        r["export_line"] = line
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rows = collect(args.workspace)
    save("records.csv", rows, args.write)
