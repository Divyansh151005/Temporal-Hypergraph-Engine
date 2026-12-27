"""Thin re-export so Phase 3 metrics can share the existing normalizer without a circular import."""

from __future__ import annotations

import re


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))
