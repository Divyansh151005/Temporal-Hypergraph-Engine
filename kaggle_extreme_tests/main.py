"""Kaggle Track 0 entrypoint: configurable SOURCE_REF, dual v2.0.1 vs current SHA,
10M batched vs bulk ingest, competitor/concurrency, compaction soak, SIGKILL."""

import base64
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_URL = "https://github.com/Divyansh151005/Temporal-Hypergraph-Engine.git"
REPO_TAG = os.environ.get("SOURCE_REF") or os.environ.get("REPO_TAG") or "v2.0.1"
MODE = os.environ.get("PHASE3_MODE", "full")
COMPARE_REF = os.environ.get("COMPARE_REF", "")
DRY_RUN = os.environ.get("PHASE3_CAPABILITY_DRY_RUN", "") in {"1", "true", "TRUE"}
# Outside /kaggle/working so the source and Rust target/ are not saved as kernel output.
REPO_DIR = "/tmp/Temporal-Hypergraph-Engine"
OUT = os.environ.get("OUT_DIR") or (
    "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("kaggle_working")
)

# scripts/kaggle_job.sh replaces these lines with {filename: source} for the
# job's other *.py files and a base64 tar.gz of the repo (the GitHub repo is private).
EMBEDDED_FILES = None
SOURCE_ARCHIVE = None
SOURCE_SHA = None

EDGES = {"smoke": 200_000, "dev": 1_000_000, "full": 10_000_000}[MODE]
COMP_ENTITIES = {"smoke": 2_000, "dev": 20_000, "full": 100_000}[MODE]
SOAK_ITERS = {"smoke": 20, "dev": 100, "full": 500}[MODE]


def run(cmd, cwd=None, shell=False):
    print(f"\n===== {cmd if shell else ' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, shell=shell, check=True)


def git_sha(cwd):
    sha = (SOURCE_SHA or os.environ.get("SOURCE_SHA") or "").strip()
    if not sha:
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            sha = ""
    if not sha:
        raise RuntimeError("git_sha is empty; refusing to write Track 0 results")
    return sha


def bootstrap():
    run("nvidia-smi", shell=True)
    run("free -h && nproc", shell=True)

    run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal", shell=True)
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + os.pathsep + os.environ["PATH"]
    run(["cargo", "--version"])

    if os.path.isdir(REPO_DIR):
        pass
    elif SOURCE_ARCHIVE is not None:
        print(f"\n===== extracting embedded {REPO_TAG} source to {REPO_DIR}", flush=True)
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCE_ARCHIVE)), mode="r:gz") as tar:
            tar.extractall(REPO_DIR, filter="data")
    else:
        run(["git", "clone", "--depth", "1", "--branch", REPO_TAG, REPO_URL, REPO_DIR])

    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("soak_test.py", "capability.py"):
        path = os.path.join(REPO_DIR, name)
        if EMBEDDED_FILES is not None:
            with open(path, "w") as f:
                f.write(EMBEDDED_FILES[name])
        else:
            shutil.copy(os.path.join(here, name), path)

    pip = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
    run(pip + ["maturin", "vllm", "torch", "transformers",
               "networkx", "faiss-cpu", "tiktoken", "psutil", "nvidia-ml-py"], cwd=REPO_DIR)

    bindings = os.path.join(REPO_DIR, "crates", "pyo3-bindings")
    run([sys.executable, "-m", "maturin", "build", "--release", "--interpreter", sys.executable], cwd=bindings)
    wheels = sorted(glob.glob(os.path.join(REPO_DIR, "target", "wheels", "hypergraph_engine_native-*.whl")))
    if not wheels:
        raise RuntimeError("maturin produced no wheel")
    run(pip + ["--force-reinstall", "--no-deps", wheels[-1]])
    run(pip + ["--no-deps", "-e", os.path.join(REPO_DIR, "python")])
    run(pip + ["-e", os.path.join(REPO_DIR, "python", "evaluation")])
    run(pip + ["-e", os.path.join(REPO_DIR, "integrations", "python-client")])
    run(["cargo", "build", "--release", "-p", "grpc-server"], cwd=REPO_DIR)
    run(["cargo", "build", "--release", "-p", "engine-core", "--example", "chaos_verify"], cwd=REPO_DIR)


def execute(name, cmd, env=None, log_path=None):
    """Runs one execution without raising; output is echoed to the kernel log
    and, when log_path is set, also written there."""
    print(f"\n########## {name}\n===== {' '.join(cmd)}", flush=True)
    start = time.time()
    proc = subprocess.Popen(cmd, cwd=REPO_DIR, env={**os.environ, **(env or {})},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    log = open(log_path, "w") if log_path else None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log:
                log.write(line)
                log.flush()
    finally:
        if log:
            log.close()
    code = proc.wait()
    result = {"name": name, "command": cmd, "exit_code": code, "passed": code == 0,
              "duration_secs": round(time.time() - start, 1), "git_sha": git_sha(REPO_DIR)}
    print(f"########## {name}: {'PASSED' if code == 0 else f'FAILED (exit {code})'} "
          f"in {result['duration_secs']}s", flush=True)
    resume = {"last_stage": name, "passed": result["passed"], "git_sha": git_sha(REPO_DIR)}
    with open(f"{OUT}/resume.json", "w") as f:
        json.dump(resume, f, indent=2)
    return result


def _not_supported(name, reason, sha):
    result = {
        "name": name,
        "command": [],
        "exit_code": 0,
        "passed": True,
        "duration_secs": 0.0,
        "status": "not_supported_on_ref",
        "reason": reason,
        "git_sha": sha,
    }
    print(f"########## {name}: NOT_SUPPORTED_ON_REF ({reason})", flush=True)
    return result


def main():
    os.makedirs(OUT, exist_ok=True)
    if DRY_RUN:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from capability import dry_run

        payload = dry_run(Path(__file__).resolve().parents[1], REPO_TAG)
        payload["git_sha"] = payload["capability"]["git_sha"]
        with open(f"{OUT}/capability_dry_run.json", "w") as f:
            json.dump(payload, f, indent=2)
        print(json.dumps(payload, indent=2))
        print("CAPABILITY DRY RUN PASSED")
        return

    bootstrap()
    sha = git_sha(REPO_DIR)
    sys.path.insert(0, REPO_DIR)
    from capability import planned_commands, probe_built_tree

    caps = probe_built_tree(__import__("pathlib").Path(REPO_DIR))
    plan = planned_commands(caps, edges=EDGES, mode=MODE)
    with open(f"{OUT}/fingerprint.json", "w") as f:
        json.dump({
            "git_sha": sha,
            "source_ref": REPO_TAG,
            "source_sha": sha,
            "mode": MODE,
            "compare_ref": COMPARE_REF,
            "capability": caps,
        }, f, indent=2)

    scale_cmd = [
        "cargo", "bench", "-p", "thg-benchmarks", "--bench", "scale_stress", "--",
        "--edges", str(EDGES), "--modes", plan["scale_modes"],
        "--out", f"{OUT}/scale_10m.json",
    ]
    results = [
        execute("Execution 1: batched vs bulk ingest", scale_cmd),
        execute("Execution 2: competitor bench", [
            sys.executable, "-m", "hypergraph_evaluation.competitor_bench",
            "--entities", str(COMP_ENTITIES), "--facts", str(COMP_ENTITIES * 5), "--queries", "1000" if MODE == "full" else "100",
            "--hops", "3", "--embedder", "hashing", "--out", f"{OUT}/competitor_100k.json", "--cache-dir", "/tmp/thg-cache",
        ]),
        execute("Execution 3: concurrency 1-64 readers", [
            "cargo", "bench", "-p", "thg-benchmarks", "--bench", "concurrency_scaling", "--",
            "--readers", "1,8,16,32,64" if MODE == "full" else "1,8",
            "--preload", str(min(EDGES, 500_000 if MODE == "full" else 50_000)),
            "--duration-secs", "10" if MODE == "full" else "2",
            "--writer-rate", "0",
            "--out", f"{OUT}/concurrency.json",
        ]),
    ]
    if plan["scale_bulk_status"] != "ok":
        results[0]["status"] = "ok_without_bulk"
        results[0]["bulk"] = "not_supported_on_ref"
        scale_path = f"{OUT}/scale_10m.json"
        if os.path.exists(scale_path):
            with open(scale_path) as f:
                scale = json.load(f)
            scale["bulk"] = "not_supported_on_ref"
            scale["git_sha"] = sha
            with open(scale_path, "w") as f:
                json.dump(scale, f, indent=2)
    soak_env = {
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "COMPACT_MODE": "auto" if caps.get("compact") else "off",
        "SOAK_ITERATIONS": str(SOAK_ITERS),
        "SOURCE_SHA": sha,
    }
    soak = execute("Execution 4: vLLM soak with compaction", [sys.executable, "soak_test.py"],
                   env=soak_env, log_path=f"{OUT}/soak_test_logs.txt")
    if not caps.get("compact"):
        soak["compaction"] = "not_supported_on_ref"
    results.append(soak)
    chaos = execute("Execution 5: SIGKILL THG3 + bulk + compact", plan["chaos_cmd"])
    if plan["chaos_phase2_status"] != "ok":
        chaos["phase2_flags"] = "not_supported_on_ref"
    results.append(chaos)

    with open(f"{OUT}/run_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + "\n".join(f"{'PASS' if r['passed'] else 'FAIL'}  {r['duration_secs']:8.1f}s  {r['name']}"
                           for r in results))
    if all(r["passed"] for r in results):
        print("ALL EXECUTIONS PASSED")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
