# Isolated competitor environments

The main `.venv` stays clean. Graphiti, Cognee, Mem0 and Falkor never install into it.

| Env | Python | Notes |
|---|---|---|
| `graphiti` | 3.12 | `falkordblite` requires `>=3.12` |
| `falkor` | 3.12 | Track 6 embedded Cypher |
| `cognee` | 3.11 or 3.12 | isolate litellm / LanceDB |
| `mem0` | 3.11 or 3.12 | isolate qdrant / sqlalchemy |

```bash
uv run --project benchmarks/envs/graphiti python benchmarks/envs/graphiti/worker.py --self-test
```

Workers speak JSON on stdout. Core latency is measured inside the worker with `time.perf_counter_ns()`. Missing installs return `"status": "not_run"` with a reason. CI does not install competitors; adapter tests use a mock worker.
