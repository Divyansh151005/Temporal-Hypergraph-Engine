"""Phase 3 scoring formulas: F1/EM, abstention, recall@k, stale/phantom, bootstrap CIs."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .metrics_compat import normalize as _normalize

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 7


def normalize(text: str) -> str:
    return _normalize(text)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def substring_exact_match(pred: str, gold: str) -> float:
    p, g = normalize(pred), normalize(gold)
    if not g:
        return 1.0 if not p else 0.0
    return 1.0 if g in p or p in g else 0.0


def token_f1(pred: str, gold: str) -> float:
    p, g = tokens(pred), tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    overlap = 0
    remaining = list(g)
    for tok in p:
        if tok in remaining:
            remaining.remove(tok)
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


_ABSTENTION_PHRASES = (
    "does not mention",
    "no information",
    "not mentioned",
    "cannot be answered",
    "does not contain",
    "not enough information",
    "insufficient information",
    "no mention",
    "does not specify",
    "doesn't specify",
    "does not say",
    "doesn't say",
    "not specified",
    "does not state",
    "doesn't state",
    "does not indicate",
    "doesn't indicate",
)
_APOSTROPHE_FOLD = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201b": "'",
    "\u2032": "'",
    "`": "'",
})


def _abstention_text(pred: str) -> str:
    return (pred or "").translate(_APOSTROPHE_FOLD).lower()


def is_abstention(pred: str) -> bool:
    normalized = normalize(pred)
    if normalized in {"", "unknown", "unanswerable", "i dont know", "idk", "none"}:
        return True
    lowered = _abstention_text(pred)
    return any(phrase in lowered for phrase in _ABSTENTION_PHRASES)


def abstention_correct(pred: str, *, unanswerable: bool) -> float:
    abstained = is_abstention(pred)
    if unanswerable:
        return 1.0 if abstained else 0.0
    return 0.0 if abstained else 1.0


def recall_at_k(retrieved: Sequence[str], gold: Sequence[str], k: int) -> float:
    if not gold:
        return 1.0
    top = set(retrieved[:k])
    return len(top & set(gold)) / len(set(gold))


def precision_recall_f1(retrieved: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    r, g = set(retrieved), set(gold)
    if not r and not g:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = len(r & g)
    precision = tp / len(r) if r else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def stale_leakage(mentioned_ids: Sequence[str], stale_ids: Sequence[str]) -> float:
    if not mentioned_ids:
        return 0.0
    stale = set(stale_ids)
    return sum(1 for i in mentioned_ids if i in stale) / len(mentioned_ids)


def phantom_belief(recorded_at_ns: Sequence[int | None], known_at_ns: int | None) -> float:
    if known_at_ns is None or not recorded_at_ns:
        return 0.0
    leaked = [t for t in recorded_at_ns if t is not None and t > known_at_ns]
    return len(leaked) / len(recorded_at_ns)


def phantom_leaked(recorded_at_ns: Sequence[int | None], known_at_ns: int | None) -> float:
    """1.0 when any returned fact was recorded after ``known_at_ns``."""
    if known_at_ns is None:
        return 0.0
    return 1.0 if any(t is not None and int(t) > int(known_at_ns) for t in recorded_at_ns) else 0.0


def context_token_count(texts: Sequence[str], *, encoding: str = "o200k_base") -> int:
    blob = "\n".join(texts)
    if not blob:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding(encoding)
        return len(enc.encode(blob, disallowed_special=()))
    except Exception:
        return max(1, len(blob.split()))


def nary_preserved(retrieved_units: Sequence[Sequence[str]], gold_participants: Sequence[str]) -> float:
    """1.0 when every gold participant of an arity>=3 fact appears in one retrieved unit."""
    gold = set(gold_participants)
    if len(gold) < 3:
        return 1.0
    for unit in retrieved_units:
        if gold <= set(unit):
            return 1.0
    return 0.0


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if len(arr) == 1:
        return float(arr[0])
    idx = min(len(arr) - 1, max(0, int(math.ceil(q / 100.0 * len(arr)) - 1)))
    return float(arr[idx])


def latency_summary_ns(samples_ns: Sequence[int]) -> dict[str, float]:
    values = [float(v) for v in samples_ns]
    return {
        "count": float(len(values)),
        "mean_ns": float(np.mean(values)) if values else 0.0,
        "p50_ns": percentile(values, 50),
        "p90_ns": percentile(values, 90),
        "p95_ns": percentile(values, 95),
        "p99_ns": percentile(values, 99),
        "p999_ns": percentile(values, 99.9),
        "max_ns": float(max(values)) if values else 0.0,
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
    statistic: Callable[[np.ndarray], float] | None = None,
) -> dict[str, float]:
    """Percentile bootstrap 95% CI of the mean (or ``statistic``)."""
    arr = np.asarray(list(values), dtype=np.float64)
    stat = statistic or (lambda a: float(np.mean(a)) if len(a) else 0.0)
    point = stat(arr) if len(arr) else 0.0
    if len(arr) == 0:
        return {"point": 0.0, "low": 0.0, "high": 0.0, "n": 0, "resamples": resamples, "seed": seed}
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    n = len(arr)
    for i in range(resamples):
        sample = arr[rng.integers(0, n, size=n)]
        draws[i] = stat(sample)
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "point": float(point),
        "low": float(low),
        "high": float(high),
        "n": int(n),
        "resamples": int(resamples),
        "seed": int(seed),
    }


def mean_metric(rows: Sequence[dict[str, Any]], key: str, **kwargs: Any) -> dict[str, float]:
    return bootstrap_ci([float(r[key]) for r in rows], **kwargs)


# silence unused import if tests import random for other helpers
_ = random
