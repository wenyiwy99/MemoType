"""
Answer generation metrics
=========================

Reports eight columns in a fixed order:

    GPT4Judge, F1, BLEU, Rouge1, Rouge2, RougeL, RougeLsum, BERTScore

Everything is computed on the untruncated generated answer, so the strings
scored here are exactly the ones the judge saw.

Requires ``evaluate``, ``bert_score``, ``rouge_score`` and ``nltk`` (see
evaluation/requirements.txt).
"""

from __future__ import annotations

import re
import string
from collections import Counter

import evaluate

METRIC_ORDER = [
    "GPT4Judge",
    "F1",
    "BLEU",
    "Rouge1",
    "Rouge2",
    "RougeL",
    "RougeLsum",
    "BERTScore",
]


# ---------------------------------------------------------------------------
# Token-level F1 (SQuAD-style normalisation)
# ---------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(prediction_tokens: list[str], ground_truth_tokens: list[str]) -> float:
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    return f1_score(
        normalize_answer(prediction).split(),
        normalize_answer(ground_truth).split(),
    )


def evaluate_match(pred_list: list[str], gt_list: list[str]) -> dict[str, float]:
    total = 0.0
    for pred, gt in zip(pred_list, gt_list):
        gts = [gt] if isinstance(gt, str) else gt
        total += max(qa_f1_score(pred, g) for g in gts)
    return {"qa_f1_score": total * 100 / len(pred_list) if pred_list else 0.0}


# ---------------------------------------------------------------------------
# BLEU / BERTScore / ROUGE via HuggingFace evaluate
# ---------------------------------------------------------------------------


def evaluate_sim(pred_list: list[str], gt_list: list[str]) -> dict[str, float]:
    bleu = evaluate.load("bleu")
    bertscore = evaluate.load("bertscore")
    bleu_results = bleu.compute(predictions=pred_list, references=gt_list)
    bert_f1 = bertscore.compute(predictions=pred_list, references=gt_list, lang="en")["f1"]
    return {
        "Bleu": bleu_results["bleu"] * 100,
        "Bertscore": sum(bert_f1) / len(bert_f1) * 100,
    }


def evaluate_rouge_all(pred_list: list[str], gt_list: list[str]) -> dict[str, float]:
    rouge = evaluate.load("rouge")
    res = rouge.compute(predictions=pred_list, references=gt_list, use_stemmer=True)
    out = {}
    for k_in, k_out in [
        ("rouge1", "Rouge1"),
        ("rouge2", "Rouge2"),
        ("rougeL", "RougeL"),
        ("rougeLsum", "RougeLsum"),
    ]:
        try:
            out[k_out] = float(res.get(k_in, 0.0)) * 100
        except (TypeError, ValueError):
            out[k_out] = 0.0
    return out


def compute_all_metrics(
    pred_list: list[str], gt_list: list[str], llm_results: list[int],
) -> dict[str, float]:
    metrics = {k: 0.0 for k in METRIC_ORDER}
    if not pred_list:
        return metrics
    sim = evaluate_sim(pred_list, gt_list)
    rouge = evaluate_rouge_all(pred_list, gt_list)
    f1 = evaluate_match(pred_list, gt_list)
    metrics["GPT4Judge"] = sum(llm_results) / len(llm_results) * 100
    metrics["F1"] = f1["qa_f1_score"]
    metrics["BLEU"] = sim["Bleu"]
    metrics["Rouge1"] = rouge["Rouge1"]
    metrics["Rouge2"] = rouge["Rouge2"]
    metrics["RougeL"] = rouge["RougeL"]
    metrics["RougeLsum"] = rouge["RougeLsum"]
    metrics["BERTScore"] = sim["Bertscore"]
    return metrics


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def metrics_by_qtype(
    pred_all: list[str],
    answer_all: list[str],
    llm_results: list[int],
    qtype_all: list[str | None],
) -> dict[str, dict] | None:
    """The same eight columns per question type, plus an ``ALL`` entry."""
    if not qtype_all or all(qt is None for qt in qtype_all):
        return None

    groups: dict[str, dict[str, list]] = {}
    for pred, gt, llm, qt in zip(pred_all, answer_all, llm_results, qtype_all):
        qt = qt or "unknown"
        groups.setdefault(qt, {"pred": [], "gt": [], "llm": []})
        groups[qt]["pred"].append(pred)
        groups[qt]["gt"].append(gt)
        groups[qt]["llm"].append(llm)

    out: dict[str, dict] = {}
    for qt, bucket in groups.items():
        out[qt] = {
            "count": len(bucket["pred"]),
            **compute_all_metrics(bucket["pred"], bucket["gt"], bucket["llm"]),
        }
    out["ALL"] = {
        "count": len(pred_all),
        **compute_all_metrics(pred_all, answer_all, llm_results),
    }
    return out


def display_metrics(label: str, metrics: dict[str, float], n: int) -> None:
    print(f"\n--- Generation metrics ({label}, n={n}) ---")
    print("  " + "  ".join(f"{k}={metrics[k]:.2f}" for k in METRIC_ORDER))


# ---------------------------------------------------------------------------
# Benchmark glue
# ---------------------------------------------------------------------------


def compute_generation_metrics(
    evaluations: list[dict], cutoff_labels: list[str],
) -> dict[str, dict]:
    """The generation metric tables for every cutoff.

    Returns ``{cutoff_label: {"overall": {...}, "by_question_type": {...}}}``.
    Nothing is written to disk: the caller embeds this in the single unified
    result JSON, which keeps one file as the source of truth. Questions whose
    cutoff has no generated answer are skipped for that cutoff.
    """
    summary: dict[str, dict] = {}

    for label in cutoff_labels:
        pred_all, answer_all, llm_results, qtype_all = [], [], [], []
        for e in evaluations:
            cr = (e.get("cutoff_results") or {}).get(label)
            if cr is None:
                continue
            pred_all.append(cr.get("generated_answer", ""))
            answer_all.append(str(e.get("ground_truth_answer", "")))
            llm_results.append(1 if cr.get("score", 0.0) >= 0.5 else 0)
            qtype_all.append(e.get("category_name"))

        if not pred_all:
            continue

        overall = compute_all_metrics(pred_all, answer_all, llm_results)
        display_metrics(label, overall, len(pred_all))
        summary[label] = {
            "overall": overall,
            "by_question_type": metrics_by_qtype(
                pred_all, answer_all, llm_results, qtype_all
            ),
        }

    return summary
