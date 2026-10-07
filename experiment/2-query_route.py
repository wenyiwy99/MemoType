"""Query routing: generate K=5 hypothetical memories per question, classify
each with the Memory Type Router, and take the dominant prediction as
the query's type (Type-Aware Memory Filtering in the paper). For queries
classified as Episodic Memory, also extract the (Time, Person, Location,
Event) elements used by the EM retrieval strategy.
"""

import argparse
import asyncio
import json
import os
import re
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from async_llm import run_async  # noqa: E402
from data_utils import extract_event_query, load_data, memory_setup  # noqa: E402
from model.prompt_registry import prompts  # noqa: E402

MEM_TYPES = ["EM", "PM", "GM"]
ELEMENTS = ["T", "P", "L"]
K_HYPOTHETICAL = 5  # K in Section 2.3 (number of hypothetical memories per query).


SYSTEM_PROMPT = (
    "You are a memory router. Classify the dialogue below into zero or more of these "
    "three memory categories:\n\n"
    "- EM (Episodic Memory): a specific event/episode anchored in time, place, "
    "participants or actions (incl. future plans with concrete details). Habits "
    "or general patterns do NOT count.\n"
    "- PM (Personal Semantic Memory): facts tied to a specific person -- preferences, "
    "habits, background, identity, emotions, intentions or plans without concrete details.\n"
    "- GM (General Semantic Memory): non-personalized world knowledge -- facts, concepts, "
    "objective descriptions of places/objects, broadly applicable advice.\n\n"
    "A text may belong to multiple categories. Output only the matching tags joined by "
    "\", \" (e.g. \"EM, PM\"). If none apply, output \"None\". No explanation."
)


def build_router_prompt(text: str) -> str:
    return f"{SYSTEM_PROMPT}\n\nDialogue:\n{text}\n\nTags:"


_TAG_RE = re.compile(r"\b(EM|PM|GM|None)\b", flags=re.IGNORECASE)


def parse_tags(generated: str):
    found = [t.upper() for t in _TAG_RE.findall(generated)]
    out = [0, 0, 0]
    if "EM" in found:
        out[0] = 1
    if "PM" in found:
        out[1] = 1
    if "GM" in found:
        out[2] = 1
    return out


def load_router(adapter_path: str, base_path: str, device: torch.device):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.to(device)
    model.eval()
    return model, tok


@torch.no_grad()
def classify_batch(texts, model, tok, device, max_new_tokens=8, max_input_len=480):
    enc = tok(
        [build_router_prompt(t) for t in texts],
        return_tensors="pt", padding=True, truncation=True, max_length=max_input_len,
    ).to(device)
    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    gen = out_ids[:, enc["input_ids"].shape[1]:]
    return [parse_tags(d) for d in tok.batch_decode(gen, skip_special_tokens=True)]


def gen_hypothetical_memories(query_list, data_name: str, k: int = K_HYPOTHETICAL):
    """Generate ``k`` hypothetical memories per query (Eq. 1 in the paper)."""
    template = prompts.hyde_memory_gen(data_name)
    flat_prompts = []
    for q in query_list:
        flat_prompts.extend([template.format(query_to_be_answered=q)] * k)
    answers = asyncio.run(
        run_async(flat_prompts, model="gpt-4o-mini", temp=2, topp=0.9)
    )
    return [answers[i:i + k] for i in range(0, len(answers), k)]


def extract_em_query_events(data, data_name: str):
    """Decompose EM queries into (Time, Person, Location, Event) so the EM
    retrieval strategy can score element-wise alignment."""
    template = prompts.query_event_extract(data_name)
    em_jobs, em_prompts = [], []
    for sample in data:
        for qa in sample["qa"]:
            if qa.get("retrieval_type") == "EM":
                em_jobs.append(qa)
                em_prompts.append(template.format(
                    question_date=qa.get("question_date") or "unknown date",
                    text_to_be_processed=qa["question"],
                ))
    if not em_prompts:
        return
    parsed = extract_event_query(asyncio.run(run_async(em_prompts)))
    for qa, ev in zip(em_jobs, parsed):
        qa["query_event"] = ev if ev else {"key": [], "val": []}
    for sample in data:
        for qa in sample["qa"]:
            if qa.get("retrieval_type") == "EM" and "query_event" not in qa:
                qa["query_event"] = {"key": [], "val": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="locomo",
                    choices=["locomo", "longmemeval_s", "longmemeval_m", "perltqa"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--adapter", required=True,
                    help="LoRA adapter directory saved by 0-router_training.py.")
    ap.add_argument("--qwen3-base", default="Qwen/Qwen3-1.7B",
                    help="HF id (auto-downloaded) or local path to Qwen3-1.7B.")
    args = ap.parse_args()

    data_path = f"data/process_data/{args.data}.json"
    out_dir = f"data/process_data/{args.data}"
    mem_routed_path = f"{out_dir}/{args.data}_memory_routed.json"
    save_path = f"{out_dir}/{args.data}_routed.json"
    os.makedirs(out_dir, exist_ok=True)

    data = load_data(data_path)
    mem_route_dict = load_data(mem_routed_path)

    # K hypothetical memories per query (HyDE-style; chunked to keep async
    # batches small enough).
    query_list = [qa["question"] for sample in data for qa in sample["qa"]]
    memory_list = []
    for i in tqdm(range(0, len(query_list), 100), desc="hypothetical_mem"):
        memory_list.extend(gen_hypothetical_memories(query_list[i:i + 100], args.data))

    # Classify each hypothetical memory; the dominant type is the query type.
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, tok = load_router(args.adapter, args.qwen3_base, device)

    fm_idx = 0
    for sample in tqdm(data, desc="route"):
        sample.update(memory_setup())
        # Flatten the per-session route into sample-level lists; the schema
        # matches _memory_routed.json so it can be merged in place.
        for sid in sample["sessions"].keys():
            if sid in mem_route_dict:
                sess_route = mem_route_dict[sid]
                sample["EM"].extend(sess_route.get("EM", []))
                sample["PM"].extend(sess_route.get("PM", []))
                sample["GM"].extend(sess_route.get("GM", []))
                sample["EM_Index"].extend(sess_route.get("EM_Index", []))
                for ele in ELEMENTS:
                    sample["EM_Info"][ele].extend(
                        sess_route.get("EM_Info", {}).get(ele, [])
                    )
        for qa in sample["qa"]:
            qa["fake_memory"] = memory_list[fm_idx]
            fm_idx += 1
            preds = []
            for j in range(0, len(qa["fake_memory"]), args.batch):
                preds.extend(
                    classify_batch(qa["fake_memory"][j:j + args.batch],
                                   model, tok, device)
                )
            counts = np.sum(np.stack(preds, axis=0), axis=0)
            qa["retrieval_scope"] = [
                MEM_TYPES[i] for i in range(len(counts)) if counts[i] > 0
            ]
            qa["retrieval_type"] = MEM_TYPES[int(np.argmax(counts))]

    del model
    torch.cuda.empty_cache()

    extract_em_query_events(data, args.data)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
