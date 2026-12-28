"""MemoryAgentBench loader. Metrics follow the repo table, not a generic F1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

METRIC_BY_TASK = {
    "eventqa": "substring_exact_match",
    "ruler_qa": "substring_exact_match",
    "factconsolidation": "substring_exact_match",
    "detectiveqa": "exact_match",
    "icl": "exact_match",
    "recsys": "recall_at_5",
    "longmemeval": "llm_judge",
    "infbench_sum": "helmet_f1",
}


def metric_for(task: str) -> str:
    key = task.lower().replace("-", "").replace(" ", "")
    for name, metric in METRIC_BY_TASK.items():
        if name.replace("_", "") in key:
            return metric
    return "substring_exact_match"


def load_mabench(path: Path, *, split: str = "smoke") -> dict[str, Any]:
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else data.get("items") or data.get("data") or []
    items = []
    for i, row in enumerate(rows):
        task = str(row.get("task") or row.get("source") or "")
        questions = row.get("questions")
        answers = row.get("answers")
        if isinstance(questions, list) and questions:
            for j, question in enumerate(questions):
                gold = ""
                if isinstance(answers, list) and j < len(answers):
                    gold = answers[j]
                    if isinstance(gold, list):
                        gold = " ".join(str(part) for part in gold)
                items.append({
                    "id": str(row.get("id") or i) + f"-{j}",
                    "task": task,
                    "competency": row.get("competency") or "",
                    "question": str(question or ""),
                    "gold": str(gold or ""),
                    "metric": metric_for(task),
                    "context": row.get("context") or row.get("haystack") or [],
                })
            continue
        items.append({
            "id": str(row.get("id") or i),
            "task": task,
            "competency": row.get("competency") or "",
            "question": row.get("question") or row.get("query") or "",
            "gold": row.get("answer") or "",
            "metric": metric_for(task),
            "context": row.get("context") or row.get("haystack") or [],
        })
    if split == "smoke":
        items = items[:20]
    elif split == "dev":
        items = items[: max(1, len(items) // 5)]
    return {"name": "memoryagentbench", "split": split, "items": items, "n_items": len(items)}
