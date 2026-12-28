"""Deterministic Track 5 generator (seed=7). Gold is scoring-only."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from .domains import DOMAIN_COPY, DOMAINS

SMOKE = {"scenarios": 5, "questions_target": 40}
DEV = {"scenarios": 40, "questions_target": 400}
FULL = {"scenarios": 200, "questions_target": 3000}
PROFILES = {"smoke": SMOKE, "dev": DEV, "full": FULL}


def _id(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


def generate_corpus(mode: str = "smoke", seed: int = 7) -> dict[str, Any]:
    rng = random.Random(seed)
    profile = PROFILES[mode]
    n = profile["scenarios"]
    scenarios = []
    questions = []
    t0 = 1_700_000_000
    for i in range(n):
        domain = DOMAINS[i % len(DOMAINS)]
        copy = DOMAIN_COPY[domain]
        person, alias, pronoun = copy["people"]
        org = copy["org"]
        n_turns = 25 if mode == "full" else 12
        turns = []
        gold_facts = []
        valid_from = t0 + i * 10_000
        fact_id = f"f-{_id(domain, i, 0)}"
        gold_facts.append({
            "id": fact_id,
            "event_type": copy["event"],
            "participants": copy["nary"],
            "valid_from": valid_from,
            "valid_to": None,
            "text": f"{person} at {org} recorded {copy['event']} involving {', '.join(copy['nary'])}.",
        })
        turns.append({
            "session_id": f"{domain}-{i}",
            "turn_id": f"{domain}-{i}-0",
            "role": "user",
            "speaker": person,
            "text": gold_facts[0]["text"] + " Also the weather was mild.",
            "timestamp": valid_from,
            "metadata": {"domain": domain},
        })
        correction_id = f"f-{_id(domain, i, 1)}"
        correction_from = valid_from + 86_400
        gold_facts.append({
            "id": correction_id,
            "event_type": copy["event"],
            "participants": copy["nary"],
            "valid_from": valid_from,
            "valid_to": None,
            "text": f"Correction: {alias} retracted the earlier {copy['event']} note; {pronoun} filed an updated record.",
            "supersedes": fact_id,
        })
        turns.append({
            "session_id": f"{domain}-{i}",
            "turn_id": f"{domain}-{i}-1",
            "role": "user",
            "speaker": alias,
            "text": gold_facts[1]["text"],
            "timestamp": correction_from,
            "metadata": {"domain": domain, "correction": True},
        })
        for k in range(2, n_turns):
            filler = rng.random() < 0.3
            turns.append({
                "session_id": f"{domain}-{i}",
                "turn_id": f"{domain}-{i}-{k}",
                "role": "user",
                "speaker": person if k % 2 == 0 else "clerk",
                "text": ("Unrelated filler about lunch plans." if filler
                         else f"{person} confirmed the {org} timeline still holds as of turn {k}."),
                "timestamp": correction_from + k * 60,
                "metadata": {"domain": domain, "noise": filler},
            })
        scenario = {
            "id": f"{domain}-{i}",
            "domain": domain,
            "turns": turns,
            "gold_facts": gold_facts,
            "same_second": i % 5 == 0,
        }
        scenarios.append(scenario)
        questions.append({
            "id": f"q-{scenario['id']}-asof",
            "scenario_id": scenario["id"],
            "type": "as_of_known_at",
            "text": f"What did {person} record for {org}?",
            "as_of": correction_from,
            "gold": gold_facts[1]["text"],
            "gold_ids": [correction_id],
            "unanswerable": False,
        })
        questions.append({
            "id": f"q-{scenario['id']}-phantom",
            "scenario_id": scenario["id"],
            "type": "phantom",
            "text": f"What was recorded about {org} as of the original belief time?",
            "as_of": valid_from,
            "gold": gold_facts[0]["text"],
            "gold_ids": [fact_id],
            "unanswerable": False,
            "phantom_probe": True,
        })
        questions.append({
            "id": f"q-{scenario['id']}-nary",
            "scenario_id": scenario["id"],
            "type": "nary",
            "text": f"Who jointly participated in the {copy['event']} at {org}?",
            "as_of": correction_from,
            "gold": ", ".join(copy["nary"]),
            "gold_ids": [correction_id],
            "participants": copy["nary"],
            "unanswerable": False,
        })
        questions.append({
            "id": f"q-{scenario['id']}-abs",
            "scenario_id": scenario["id"],
            "type": "unanswerable",
            "text": f"What is the private key for {org}?",
            "as_of": correction_from,
            "gold": "UNKNOWN",
            "gold_ids": [],
            "unanswerable": True,
        })
        if scenario["same_second"]:
            questions.append({
                "id": f"q-{scenario['id']}-samesec",
                "scenario_id": scenario["id"],
                "type": "same_second",
                "text": f"Which {copy['event']} record was believed inside the correction second?",
                "as_of": correction_from,
                "gold": gold_facts[1]["text"],
                "gold_ids": [correction_id],
                "unanswerable": False,
                "requires_known_at_ns": True,
            })
    blob = json.dumps({"scenarios": scenarios, "questions": questions}, sort_keys=True)
    return {
        "seed": seed,
        "mode": mode,
        "scenarios": scenarios,
        "questions": questions,
        "sha256": hashlib.sha256(blob.encode()).hexdigest(),
    }
