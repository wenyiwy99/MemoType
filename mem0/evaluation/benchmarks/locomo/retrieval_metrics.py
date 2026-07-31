"""Turn-level retrieval metrics for LOCOMO.

``recall@{1,3,5,10}`` and ``ndcg@{1,3,5,10}`` under the definitions shared by
every system in the comparison. Two of those definitions are easy to get wrong:

``recall@k`` is **not** a coverage ratio — it is an any-hit rate. A question
scores 1.0 if *any* gold evidence turn appears in the top-k, else 0.0, and the
reported figure is the macro mean over every question. Questions whose
``evidence`` list is empty (4 open-domain ones in LOCOMO) stay in the
denominator and score 0.

``ndcg@k`` uses binary relevance with an unusual discount: position 0 is
undiscounted and position ``i >= 1`` is divided by ``log2(i + 1)``. The ideal
DCG puts ``min(len(gold), k)`` ones at the front.

One caveat applies specifically to mem0, because of what it ranks. Systems that
index raw dialogue rank turns directly; mem0 ranks *facts* extracted from turns,
so a single turn can yield several memories and a turn can yield none. Facts are
what mem0 actually puts in the answer context, so they are what gets ranked here
and ``@k`` keeps its meaning as "k items of context"; each fact is resolved back
to its source turn via ``metadata.dia_id``. For nDCG a gold turn is credited only
at its first occurrence in the ranking, so repeated facts from the same turn
cannot push the score above 1. ``recall@k``, being an any-hit rate, is unaffected
by this.

Provenance is approximate in one respect worth stating alongside any numbers:
mem0's ``add()`` deduplicates and updates facts, so a memory rewritten by a later
turn carries that later turn's ``dia_id`` and its original source is lost.
"""

from __future__ import annotations

import math
from collections import defaultdict

K_VALUES = (1, 3, 5, 10)


def _dcg(relevances: list[int], k: int) -> float:
    """DCG: first position undiscounted, position i>=1 over log2(i+1)."""
    rels = [float(r) for r in relevances[:k]]
    if not rels:
        return 0.0
    return rels[0] + sum(r / math.log2(i + 1) for i, r in enumerate(rels) if i >= 1)


def ranked_dia_ids(evaluation: dict) -> list[list[str]]:
    """Per retrieved memory, the turn ids it was extracted from, in rank order."""
    ranked = []
    for item in evaluation.get("retrieval", {}).get("search_results", []) or []:
        raw = (item.get("metadata") or {}).get("dia_id") or ""
        ranked.append([d for d in (part.strip() for part in raw.split(",")) if d])
    return ranked


def recall_at_k(ranked: list[list[str]], gold: set[str], k: int) -> float:
    """Any-hit: 1.0 when any gold turn is represented in the top-k memories."""
    if not gold:
        return 0.0
    for dia_ids in ranked[:k]:
        if gold.intersection(dia_ids):
            return 1.0
    return 0.0


def ndcg_at_k(ranked: list[list[str]], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    relevances: list[int] = []
    credited: set[str] = set()
    for dia_ids in ranked[:k]:
        hit = gold.intersection(dia_ids) - credited
        if hit:
            credited.update(hit)
            relevances.append(1)
        else:
            relevances.append(0)
    ideal = _dcg([1] * min(len(gold), k), k)
    if ideal == 0:
        return 0.0
    return _dcg(relevances, k) / ideal


def compute_retrieval_metrics(
    evaluations: list[dict], k_values: tuple[int, ...] = K_VALUES
) -> dict:
    """Macro-mean recall@k / ndcg@k overall and per question category.

    Returns percentages (already multiplied by 100), matching how the reference
    implementation reports these columns.
    """
    if not evaluations:
        return {}

    per_question: list[dict] = []
    depth_shortfall: dict[int, int] = defaultdict(int)

    for ev in evaluations:
        gold = {e for e in (ev.get("evidence") or []) if e}
        ranked = ranked_dia_ids(ev)
        for k in k_values:
            if len(ranked) < k:
                depth_shortfall[k] += 1
        scores = {"category_name": ev.get("category_name", "unknown")}
        for k in k_values:
            scores[f"recall@{k}"] = recall_at_k(ranked, gold, k)
            scores[f"ndcg@{k}"] = ndcg_at_k(ranked, gold, k)
        per_question.append(scores)

    def _mean(rows: list[dict], key: str) -> float:
        return round(100 * sum(r[key] for r in rows) / len(rows), 2)

    metric_keys = [f"{m}@{k}" for m in ("recall", "ndcg") for k in k_values]
    overall = {key: _mean(per_question, key) for key in metric_keys}
    overall["total"] = len(per_question)

    by_category: dict[str, dict] = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in per_question:
        grouped[row["category_name"]].append(row)
    for name, rows in sorted(grouped.items()):
        by_category[name] = {key: _mean(rows, key) for key in metric_keys}
        by_category[name]["total"] = len(rows)

    result = {"overall": overall, "by_category": by_category}

    # Retrieval depth below k makes recall@k a lower bound rather than the real
    # value, so surface it instead of silently reporting a deflated number.
    missing = {k: n for k, n in sorted(depth_shortfall.items()) if n}
    if missing:
        result["questions_with_fewer_than_k_memories"] = missing

    return result


def missing_provenance_count(evaluations: list[dict]) -> int:
    """Retrieved memories with no ``dia_id`` — these can never count as a hit."""
    missing = 0
    for ev in evaluations:
        for dia_ids in ranked_dia_ids(ev):
            if not dia_ids:
                missing += 1
    return missing


def display_retrieval_metrics(metrics: dict) -> None:
    if not metrics:
        return
    overall = metrics["overall"]
    print(f"\nRetrieval (turn-level, n={overall['total']}):")
    for metric in ("recall", "ndcg"):
        cells = "  ".join(f"@{k}={overall[f'{metric}@{k}']:.2f}" for k in K_VALUES)
        print(f"  {metric:>6}: {cells}")
    for name, row in metrics.get("by_category", {}).items():
        cells = "  ".join(f"r@{k}={row[f'recall@{k}']:.2f}" for k in K_VALUES)
        print(f"  {name:<24} n={row['total']:<5} {cells}")
    shortfall = metrics.get("questions_with_fewer_than_k_memories")
    if shortfall:
        print(f"  note: fewer than k memories retrieved for {shortfall}")
