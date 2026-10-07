"""Memory routing: classify each turn into {EM, PM, GM} with the trained
Memory Type Router, then extract (Time, Person, Location) elements from
turns labeled as Episodic Memory.

Outputs ``data/process_data/<data>/<data>_memory_routed.json`` whose
per-session schema is consumed by every downstream stage.
"""

import argparse
import json
import os
import re
import sys

import torch
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_session, load_session_dates, process_em  # noqa: E402

MEM_TYPES = ["EM", "PM", "GM"]
ELEMENTS = ["T", "P", "L"]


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


def build_prompt(text: str) -> str:
    return f"{SYSTEM_PROMPT}\n\nDialogue:\n{text}\n\nTags:"


_TAG_RE = re.compile(r"\b(EM|PM|GM|None)\b", flags=re.IGNORECASE)


def parse_tags(generated: str):
    """Decode the router's tag string into a binary [EM, PM, GM] vector."""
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
    """Load Qwen3-1.7B + LoRA adapter for inference."""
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
        [build_prompt(t) for t in texts],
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


def run_router(session_dicts, session_ids, model, tok, device, batch):
    """Apply the router to every turn; return ``{sid: [[em,pm,gm], ...]}``."""
    flat = [(sid, ti, txt)
            for sid in session_ids
            for ti, txt in enumerate(session_dicts[sid])]
    out_map = {sid: [None] * len(session_dicts[sid]) for sid in session_ids}
    for i in tqdm(range(0, len(flat), batch), desc="memory_route"):
        chunk = flat[i:i + batch]
        preds = classify_batch([c[2] for c in chunk], model, tok, device)
        for (sid, ti, _), pred in zip(chunk, preds):
            out_map[sid][ti] = pred
    return out_map


def assemble(session_dicts, session_ids, route_map, data_name, session_dates,
             em_batch=200):
    """Run EM event extraction on EM turns and build the final per-session
    schema with EM_Info / EM_Index."""
    em_jobs = [
        (sid, ti, session_dicts[sid][ti])
        for sid in session_ids
        for ti, cls in enumerate(route_map[sid])
        if cls is not None and cls[0] == 1
    ]

    em_event_map, em_index_map = {}, {}
    for i in tqdm(range(0, len(em_jobs), em_batch), desc="em_extract"):
        chunk = em_jobs[i:i + em_batch]
        ev_list, ev_idx_list = process_em(
            [c[2] for c in chunk],
            [[1, 0, 0]] * len(chunk),
            data_name,
            dates=[session_dates.get(c[0]) for c in chunk],
        )
        for (sid, ti, _), ev, n in zip(chunk, ev_list, ev_idx_list):
            em_event_map[(sid, ti)] = ev
            em_index_map[(sid, ti)] = n

    sess_res = {}
    for sid in session_ids:
        route = {
            "EM": [], "PM": [], "GM": [],
            "EM_Info": {ele: [] for ele in ELEMENTS},
            "EM_Index": [],
        }
        for ti, cls in enumerate(route_map[sid]):
            if cls is None:
                continue
            tid = f"{sid}-turn_{ti}"
            if cls[0] == 1:
                route["EM"].append(tid)
                ev = em_event_map.get((sid, ti), {ele: [] for ele in ELEMENTS})
                n_ev = em_index_map.get((sid, ti), 0)
                for ele in ELEMENTS:
                    route["EM_Info"][ele].extend(ev.get(ele, []))
                # EM_Index is a flat list[str] where each tid repeats n_events
                # times -- downstream code relies on EM_Index.count(tid).
                route["EM_Index"].extend([tid] * n_ev)
            if cls[1] == 1:
                route["PM"].append(tid)
            if cls[2] == 1:
                route["GM"].append(tid)
        sess_res[sid] = route
    return sess_res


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
    save_path = f"{out_dir}/{args.data}_memory_routed.json"
    os.makedirs(out_dir, exist_ok=True)

    session_dicts, session_ids = load_session(data_path)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # PerLTQA: every answer lives in dialogues_* sessions, so they are routed
    # to all three memory types; profile / social / events go through the router.
    forced = [sid for sid in session_ids
              if args.data == "perltqa" and sid.startswith("dialogues")]
    forced_set = set(forced)
    routed = [sid for sid in session_ids if sid not in forced_set]

    model, tok = load_router(args.adapter, args.qwen3_base, device)
    route_map = run_router(session_dicts, routed, model, tok, device, args.batch)
    route_map.update({sid: [[1, 1, 1]] * len(session_dicts[sid]) for sid in forced})
    # Free GPU before launching the async LLM stage for EM event extraction.
    del model
    torch.cuda.empty_cache()

    sess_res = assemble(session_dicts, session_ids, route_map, args.data,
                        load_session_dates(data_path))
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(sess_res, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
