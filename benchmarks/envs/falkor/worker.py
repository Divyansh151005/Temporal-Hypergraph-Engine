#!/usr/bin/env python3
"""Isolated Falkor / falkordblite Track 6 worker. Requires Python >= 3.12."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any


OPEN_VALID_TO = -1


def _import_falkor():
    from redislite.falkordb_client import FalkorDB

    return FalkorDB


def self_test() -> dict:
    if sys.version_info < (3, 12):
        return {"status": "not_run", "reason": f"Python {sys.version.split()[0]} < 3.12"}
    try:
        FalkorDB = _import_falkor()
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"falkordblite import failed: {error}"}
    db = None
    try:
        db = FalkorDB()
        graph = db.select_graph("selftest")
        result = graph.query("CREATE (:Entity {id: 1})-[:PARTICIPATES]->(:Event {fact_id: 0}) RETURN 1")
        rows = getattr(result, "result_set", None) or []
        if not rows:
            return {"status": "not_run", "reason": "FalkorDB Cypher self-test returned no rows"}
    except Exception as error:  # noqa: BLE001
        return {"status": "not_run", "reason": f"FalkorDB open/query failed: {error}"}
    finally:
        if db is not None:
            close = getattr(db, "close", None)
            if callable(close):
                close()
    return {"status": "ok", "backend": "falkor", "driver": "redislite.falkordb_client.FalkorDB"}


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _rank(candidates: list[int], fact_vectors: list[list[float]], qvec: list[float], top_k: int) -> list[int]:
    if not candidates:
        return []
    scored = [(_dot(fact_vectors[fid], qvec), fid) for fid in candidates]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [fid for _score, fid in scored[:top_k]]


class Track6Store:
    def __init__(self) -> None:
        FalkorDB = _import_falkor()
        self.db = FalkorDB()
        self.graph = self.db.select_graph("track6")
        self.fact_vectors: list[list[float]] = []
        self.top_k = 16

    def close(self) -> None:
        close = getattr(self.db, "close", None)
        if callable(close):
            close()

    def ingest(self, world: dict[str, Any], fact_vectors: list[list[float]], top_k: int) -> dict[str, Any]:
        started = time.perf_counter()
        self.fact_vectors = fact_vectors
        self.top_k = top_k
        names = world["names"]
        kinds = world["kinds"]
        entity_rows = [
            {"id": int(entity), "kind": str(kind), "name": str(name)}
            for entity, (kind, name) in enumerate(zip(kinds, names))
        ]
        self.graph.query(
            "UNWIND $rows AS row CREATE (:Entity {id: row.id, kind: row.kind, name: row.name})",
            {"rows": entity_rows},
        )
        event_rows = []
        edge_rows = []
        for fact in world["facts"]:
            valid_to = fact.get("valid_to")
            event_rows.append({
                "fact_id": int(fact["id"]),
                "event_type": str(fact["event_type"]),
                "valid_from": int(fact["valid_from"]),
                "valid_to": OPEN_VALID_TO if valid_to is None else int(valid_to),
            })
            for role, participant in enumerate(fact["participants"]):
                edge_rows.append({
                    "pid": int(participant),
                    "fact_id": int(fact["id"]),
                    "role": int(role),
                })
        self.graph.query(
            "UNWIND $rows AS row CREATE (:Event {fact_id: row.fact_id, event_type: row.event_type, "
            "valid_from: row.valid_from, valid_to: row.valid_to})",
            {"rows": event_rows},
        )
        for statement in (
            "CREATE INDEX FOR (e:Entity) ON (e.id)",
            "CREATE INDEX FOR (e:Entity) ON (e.name)",
            "CREATE INDEX FOR (e:Event) ON (e.fact_id)",
            "CREATE INDEX FOR (e:Event) ON (e.valid_from)",
            "CREATE INDEX FOR (e:Event) ON (e.valid_to)",
            "CREATE INDEX FOR (e:Event) ON (e.event_type)",
        ):
            self.graph.query(statement)
        self.graph.query(
            "UNWIND $rows AS row "
            "MATCH (a:Entity {id: row.pid}), (e:Event {fact_id: row.fact_id}) "
            "CREATE (a)-[:PARTICIPATES {role: row.role}]->(e)",
            {"rows": edge_rows},
        )
        return {"status": "ok", "ingest_secs": time.perf_counter() - started, "n_facts": len(world["facts"])}

    def _event_ok(self, valid_from: int, valid_to: int, as_of: int) -> bool:
        if valid_from > as_of:
            return False
        return valid_to < 0 or as_of < valid_to

    def _neighbors(self, entity_ids: list[int]) -> list[tuple[int, int, str, int, int]]:
        if not entity_ids:
            return []
        result = self.graph.query(
            "MATCH (a:Entity)-[:PARTICIPATES]->(e:Event) "
            "WHERE a.id IN $ids "
            "RETURN e.fact_id, a.id, e.event_type, e.valid_from, e.valid_to",
            {"ids": [int(i) for i in entity_ids]},
        )
        rows = []
        for row in result.result_set:
            rows.append((int(row[0]), int(row[1]), str(row[2]), int(row[3]), int(row[4])))
        return rows

    def _participants(self, fact_ids: list[int]) -> list[int]:
        if not fact_ids:
            return []
        result = self.graph.query(
            "MATCH (a:Entity)-[:PARTICIPATES]->(e:Event) "
            "WHERE e.fact_id IN $ids "
            "RETURN DISTINCT a.id",
            {"ids": [int(i) for i in fact_ids]},
        )
        return [int(row[0]) for row in result.result_set]

    def retrieve(self, query: dict[str, Any], qvec: list[float]) -> dict[str, Any]:
        hops = int(query["hops"])
        as_of = int(query["as_of"])
        wanted = set(query.get("event_types") or [])
        seeds = [int(s) for s in query["seeds"]]
        start = time.perf_counter_ns()
        seen_nodes = set(seeds)
        seen_events: set[int] = set()
        frontier = list(seeds)
        found: list[int] = []
        for hop in range(hops):
            expand = hop + 1 < hops
            nxt: list[int] = []
            hop_events: list[int] = []
            for fact_id, _entity, event_type, valid_from, valid_to in self._neighbors(frontier):
                if fact_id in seen_events:
                    continue
                seen_events.add(fact_id)
                if not self._event_ok(valid_from, valid_to, as_of):
                    continue
                if not wanted or event_type in wanted:
                    found.append(fact_id)
                if expand:
                    hop_events.append(fact_id)
            if expand:
                for participant in self._participants(hop_events):
                    if participant not in seen_nodes:
                        seen_nodes.add(participant)
                        nxt.append(participant)
            if not nxt:
                break
            frontier = nxt
        ranked = _rank(found, self.fact_vectors, qvec, int(query.get("top_k") or self.top_k))
        latency_ns = time.perf_counter_ns() - start
        return {"status": "ok", "retrieved": ranked, "latency_ns": latency_ns}


def serve() -> int:
    store: Track6Store | None = None
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            request = json.loads(line)
            op = request.get("op")
            if op == "ingest":
                store = Track6Store()
                payload = store.ingest(request["world"], request["fact_vectors"], int(request.get("top_k") or 16))
            elif op == "query":
                if store is None:
                    payload = {"status": "not_run", "reason": "ingest first"}
                else:
                    payload = store.retrieve(request["query"], request["qvec"])
            elif op == "close":
                if store is not None:
                    store.close()
                    store = None
                print(json.dumps({"status": "ok"}), flush=True)
                return 0
            else:
                payload = {"status": "not_run", "reason": f"unknown op {op}"}
            print(json.dumps(payload), flush=True)
    finally:
        if store is not None:
            store.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--request")
    args = parser.parse_args()
    if args.self_test:
        payload = self_test()
        print(json.dumps(payload))
        return 0 if payload.get("status") == "ok" else 2
    if args.serve:
        return serve()
    if args.request:
        print(json.dumps({"status": "not_run", "reason": "use --serve for Track 6 Cypher scoring"}))
        return 2
    parser.error("need --self-test, --serve, or --request")
    return 2


if __name__ == "__main__":
    sys.exit(main())
