"""Capability probes for Track 0 jobs against older SOURCE_REF builds such as v2.0.1."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def git_sha_for_ref(repo: Path, source_ref: str) -> str:
    proc = _run(["git", "-C", str(repo), "rev-parse", source_ref])
    sha = (proc.stdout or "").strip()
    if proc.returncode != 0 or not sha:
        raise RuntimeError(f"git_sha is empty for SOURCE_REF={source_ref}; refusing to continue")
    return sha


def ref_file(repo: Path, source_ref: str, path: str) -> str:
    proc = _run(["git", "-C", str(repo), "show", f"{source_ref}:{path}"])
    return proc.stdout if proc.returncode == 0 else ""


def probe_source_ref(repo: Path, source_ref: str) -> dict[str, Any]:
    sha = git_sha_for_ref(repo, source_ref)
    scale = ref_file(repo, source_ref, "benchmarks/scale_stress.rs")
    pyo3 = ref_file(repo, source_ref, "crates/pyo3-bindings/src/lib.rs")
    chaos = ref_file(repo, source_ref, "tests/chaos_sigkill_harness.py")
    return {
        "source_ref": source_ref,
        "git_sha": sha,
        "memory_bulk": "memory-bulk" in scale,
        "compact": "fn compact" in pyo3,
        "begin_bulk": "fn begin_bulk" in pyo3,
        "bulk_kill": "--bulk-kill" in chaos,
        "kv_compact_kill": "--kv-compact-kill" in chaos,
    }


def probe_built_tree(repo_dir: Path) -> dict[str, Any]:
    """Probe a checked-out / extracted tree after the native engine is built."""
    scale_help = ""
    try:
        proc = _run(
            ["cargo", "bench", "-p", "thg-benchmarks", "--bench", "scale_stress", "--", "--help"],
            cwd=repo_dir,
        )
        if proc.returncode == 0:
            scale_help = (proc.stdout or "") + (proc.stderr or "")
        else:
            scale_help = ""
    except OSError:
        scale_help = ""
    chaos_help = ""
    chaos = repo_dir / "tests" / "chaos_sigkill_harness.py"
    if chaos.exists():
        proc = _run([sys.executable, str(chaos), "--help"], cwd=repo_dir)
        chaos_help = (proc.stdout or "") + (proc.stderr or "")
    engine_compact = False
    engine_begin_bulk = False
    try:
        import hypergraph_engine_native as native

        engine_compact = hasattr(native.NativeHypergraphEngine, "compact")
        engine_begin_bulk = hasattr(native.NativeHypergraphEngine, "begin_bulk")
    except Exception:
        engine_compact = False
        engine_begin_bulk = False
    return {
        "memory_bulk": "memory-bulk" in scale_help,
        "compact": engine_compact,
        "begin_bulk": engine_begin_bulk,
        "bulk_kill": "--bulk-kill" in chaos_help,
        "kv_compact_kill": "--kv-compact-kill" in chaos_help,
        "scale_help_excerpt": scale_help[:2000],
        "chaos_help_excerpt": chaos_help[:400],
    }


def planned_commands(caps: dict[str, Any], *, edges: int, mode: str) -> dict[str, Any]:
    modes = "memory,wal-buffered"
    status_bulk = "ok"
    if caps.get("memory_bulk"):
        modes = "memory,memory-bulk,wal-buffered,wal-buffered-bulk"
    else:
        status_bulk = "not_supported_on_ref"
    chaos = [sys.executable, "tests/chaos_sigkill_harness.py", "--edges", "20000" if mode == "smoke" else "100000", "--runs", "1"]
    chaos_status = "ok"
    if caps.get("bulk_kill"):
        chaos.append("--bulk-kill")
    if caps.get("kv_compact_kill"):
        chaos.append("--kv-compact-kill")
    if not caps.get("bulk_kill") or not caps.get("kv_compact_kill"):
        chaos_status = "not_supported_on_ref"
    compact = "auto" if caps.get("compact") else "not_supported_on_ref"
    return {
        "scale_modes": modes,
        "scale_bulk_status": status_bulk,
        "soak_compaction": compact,
        "chaos_cmd": chaos,
        "chaos_phase2_status": chaos_status,
        "edges": edges,
    }


def dry_run(repo: Path, source_ref: str) -> dict[str, Any]:
    caps = probe_source_ref(repo, source_ref)
    plan = planned_commands(caps, edges=200_000, mode="smoke")
    if not caps["git_sha"]:
        raise RuntimeError("git_sha is empty")
    return {"capability": caps, "plan": plan, "dry_run": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-ref", default=os.environ.get("SOURCE_REF", "v2.0.1"))
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args(argv)
    payload = dry_run(Path(args.repo), args.source_ref)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
