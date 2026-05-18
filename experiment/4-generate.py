"""Answer generation with the Query-Conditioned Memory Pruning module
(Section 2.5 of the paper) realized as a two-stage prompt:

  Stage 1: the LLM produces a draft answer plus the indices of the
           memories it relied on (the pruning judgment J_LLM(m_i, q)).
  Stage 2: the LLM re-answers using only the selected memories.

GPT-5.2 then judges the final response against the gold answer.
"""

import argparse
import asyncio
import json
import os
import re
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from async_llm import run_async  # noqa: E402
from data_utils import get_answer, load_data, load_gen_corpus_with_sid  # noqa: E402
from gen_eval_utils import gen_res_save  # noqa: E402
from model.prompt_registry import prompts  # noqa: E402


def default_topk(data_name: str) -> int:
    return 10 if data_name == "locomo" else 3


def build_session_date_map(sample) -> dict:
    """Return ``{sid: session_date}``; perltqa has no dates."""
    sess_keys = list(sample["sessions"].keys())
    dates = sample.get("sessions_dates")
    if not isinstance(dates, list) or len(dates) < len(sess_keys):
        return {sid: "N/A" for sid in sess_keys}
    return {sid: dates[i] for i, sid in enumerate(sess_keys)}


def render_memory_block_with_idx(corpus, sids, sess_date_map, retrieval_res, topk):
    """Numbered memory list for Stage 1 (each item is a candidate for J_LLM)."""
    lines = []
    for i in range(min(topk, len(retrieval_res))):
        idx = retrieval_res[i]
        if 0 <= idx < len(corpus):
            sid = sids[idx] if idx < len(sids) else None
            date = sess_date_map.get(sid, "N/A") if sid else "N/A"
            lines.append(f"[Memory {i + 1}] (session_date={date}) {corpus[idx]}")
    return "\n\n".join(lines)


REF_LINE_RE = re.compile(r"References?\s*[:：]\s*\[([^\]]*)\]", re.IGNORECASE)
ANSWER_LINE_RE = re.compile(
    r"Answer\s*[:：]\s*(.*?)(?=\n\s*References?\s*[:：]|$)",
    re.IGNORECASE | re.DOTALL,
)


def parse_answer_with_ref(raw: str):
    """Parse a Stage-1 response into ``(answer, refs)``. ``refs`` is a list
    of unique 1-based memory indices preserving order; ``None`` means the
    response was unparseable and the caller should fall back to top-k."""
    if not raw:
        return "", None
    refs_match = REF_LINE_RE.search(raw)
    ans_match = ANSWER_LINE_RE.search(raw)
    answer = ans_match.group(1).strip() if ans_match else raw.strip()
    if not refs_match:
        return answer, None
    refs_str = refs_match.group(1).strip()
    if not refs_str:
        return answer, []
    seen, uniq = set(), []
    for tok in re.split(r"[,\s]+", refs_str):
        tok = tok.strip().strip("'\"")
        if not tok:
            continue
        try:
            r = int(tok)
        except ValueError:
            continue
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return answer, uniq


def render_selected_memories(corpus, sids, sess_date_map, retrieval_res, refs, topk):
    """Render only memories cited by Stage 1; fall back to the full top-k
    when parsing failed or every cited index is out of range."""
    chosen = []
    if refs:
        for r in refs:
            i = r - 1
            if 0 <= i < min(topk, len(retrieval_res)):
                chosen.append(i)
    if not chosen:
        chosen = list(range(min(topk, len(retrieval_res))))
    lines = []
    for i in chosen:
        idx = retrieval_res[i]
        if 0 <= idx < len(corpus):
            sid = sids[idx] if idx < len(sids) else None
            date = sess_date_map.get(sid, "N/A") if sid else "N/A"
            lines.append(f"(session_date={date})\n{corpus[idx]}")
    return "\n\n".join(lines)


def get_query_date(qa, data_name: str) -> str:
    if data_name.startswith("longmemeval"):
        return str(qa.get("question_date", "N/A"))
    return "N/A"


def main(data_name, retriever, topk, judge_model, gen_model):
    load_path = f"result/retrieval/{data_name}/{data_name}_{retriever}.json"
    out_root = f"result/generation/{data_name}"
    csv_root = "result/generation"
    save_path = f"{out_root}/{data_name}_{retriever}_top{topk}.json"
    csv_path = f"{csv_root}/{data_name}_generation.csv"
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(csv_root, exist_ok=True)

    if not os.path.exists(load_path):
        raise FileNotFoundError(
            f"retrieval json not found: {load_path}. "
            f"Run experiment/3-retrieve.py for {data_name} first."
        )

    PROMPT_ANSWER_WITH_REF = prompts.memory_answer_with_ref()
    PROMPT_G_DATED = prompts.response_generation_dated()
    PROMPT_J = prompts.llm_judge()

    data = load_data(load_path)

    # Flatten qa records with everything Stage 1/2 need to render memories.
    qa_records = []
    for sample in data:
        corpus, sids = load_gen_corpus_with_sid(sample, data_name=data_name)
        sess_date_map = build_session_date_map(sample)
        for qa in sample["qa"]:
            qa_records.append({
                "qa": qa,
                "corpus": corpus,
                "sids": sids,
                "sess_date_map": sess_date_map,
                "retrieval_res": qa.get("retrieval_res", []),
                "query_date": get_query_date(qa, data_name),
            })

    # Stage 1: answer + reference selection.
    stage1_prompts = [
        PROMPT_ANSWER_WITH_REF.format(
            context=render_memory_block_with_idx(
                rec["corpus"], rec["sids"], rec["sess_date_map"],
                rec["retrieval_res"], topk,
            ),
            question=rec["qa"]["question"],
            query_date=rec["query_date"],
        )
        for rec in qa_records
    ]
    stage1_outputs = asyncio.run(run_async(stage1_prompts, model=gen_model))

    # Stage 2: re-answer from selected memories only.
    parsed_refs_log = []
    stage2_prompts = []
    for rec, out in zip(qa_records, stage1_outputs):
        answer, refs = parse_answer_with_ref(out)
        parsed_refs_log.append({"answer": answer, "refs": refs})
        stage2_prompts.append(
            PROMPT_G_DATED.format(
                context=render_selected_memories(
                    rec["corpus"], rec["sids"], rec["sess_date_map"],
                    rec["retrieval_res"], refs, topk,
                ),
                question=rec["qa"]["question"],
                query_date=rec["query_date"],
            )
        )
    stage2_outputs = asyncio.run(run_async(stage2_prompts, model=gen_model))

    # Judge each (question, gold, prediction) triple with GPT-5.2.
    pred_all, answer_all, judge_prompts = [], [], []
    cursor = 0
    for sample in data:
        for qa in sample["qa"]:
            response_raw = stage2_outputs[cursor]
            ans = get_answer(response_raw)
            qa["response"] = response_raw
            qa["stage1_raw"] = stage1_outputs[cursor]
            qa["answer_refs_parsed"] = parsed_refs_log[cursor]["refs"]
            qa["answer_refs_first_answer"] = parsed_refs_log[cursor]["answer"]
            pred_all.append(ans)
            answer_all.append(str(qa["answer"]))
            judge_prompts.append(
                PROMPT_J.format(
                    question=qa["question"],
                    answer=str(qa["answer"]),
                    response=ans,
                )
            )
            cursor += 1

    judge_outputs = asyncio.run(run_async(judge_prompts, temp=0, model=judge_model))

    llm_results = []
    cursor = 0
    for sample in data:
        for qa in sample["qa"]:
            ok = "yes" in (judge_outputs[cursor] or "").lower()
            qa["g5j"] = 1 if ok else 0
            llm_results.append(qa["g5j"])
            cursor += 1

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    gen_res_save(pred_all, answer_all, llm_results, csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-stage answer generation.")
    parser.add_argument("--data", default="locomo",
                        choices=["locomo", "longmemeval_s", "longmemeval_m", "perltqa"])
    parser.add_argument("--retriever", default="contriever",
                        choices=["contriever", "mpnet", "minilm", "qaminilm"])
    parser.add_argument("--topk", type=int, default=None,
                        help="default: locomo=10, others=3")
    parser.add_argument("--judge-model", default="gpt-5.2")
    parser.add_argument("--gen-model", default="gpt-4o-mini")
    args = parser.parse_args()

    if args.topk is None:
        args.topk = default_topk(args.data)

    main(
        data_name=args.data,
        retriever=args.retriever,
        topk=args.topk,
        judge_model=args.judge_model,
        gen_model=args.gen_model,
    )
