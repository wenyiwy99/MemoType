"""Shared helpers: data loading, route schemas, EM event extraction
(via prompt_registry), corpus / routed-corpus assembly, and RRF."""

import asyncio
import copy
import json
import os
import re
import sys

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from async_llm import run_async  # noqa: E402
from model.prompt_registry import prompts  # noqa: E402


MEM_TYPES = ["EM", "PM", "GM"]
ELEMENTS = ["T", "P", "L"]


def load_data(load_path):
    ext = os.path.splitext(os.path.basename(load_path))[1]
    if ext == ".jsonl":
        data = []
        with open(load_path, "r") as f:
            for line in f.readlines():
                data.append(json.loads(line.strip()))
    elif ext == ".json":
        data = json.load(open(load_path))
    else:
        raise ValueError(f"unsupported file extension: {ext}")
    return data


def memory_setup():
    class_res = {mem_type: [] for mem_type in MEM_TYPES}
    class_res["EM_Info"] = {element: [] for element in ELEMENTS}
    class_res["EM_Index"] = []
    return class_res


def load_session(load_path):
    """Return ``({sid: turns}, [sid, ...])`` from a processed-data JSON."""
    session_dicts, session_ids = {}, []
    for entry in load_data(load_path):
        for sid, session in entry["sessions"].items():
            if sid not in session_dicts:
                session_dicts[sid] = session
                session_ids.append(sid)
    return session_dicts, session_ids


def load_session_dates(load_path):
    """Return ``{sid: session_date}``; ``sessions_dates`` is aligned with
    ``sessions.keys()`` order and is absent for perltqa."""
    sid_to_date = {}
    for entry in load_data(load_path):
        sids = list(entry["sessions"].keys())
        dates = entry.get("sessions_dates") or [None] * len(sids)
        for sid, date in zip(sids, dates):
            sid_to_date.setdefault(sid, date)
    return sid_to_date


def extract_event(text_list):
    event_pattern = re.compile(
        r"Time: ([^\n]*)\s*(?=Person\(s\)|\Z)"
        r"Person\(s\): ([^\n]*)\s*(?=Location|\Z)"
        r"Location: ([^\n]*)\s*(?=\[Event\]|\Z)",
        re.MULTILINE,
    )
    event_list = []
    event_index_list = []
    for text in text_list:
        events = {ele: [] for ele in ELEMENTS}
        if text:
            event_blocks = re.split(r"\[Event \d+\]", text)[1:]
            for block in event_blocks:
                ev_match = event_pattern.match(block.strip())
                if not ev_match:
                    continue
                event_data = [ev_match[1].strip(), ev_match[2].strip(), ev_match[3].strip()]
                if all("N/A" in t for t in event_data):
                    continue
                for i, element in enumerate(ELEMENTS):
                    if "N/A" in event_data[i]:
                        events[element].append("N/A")
                    else:
                        events[element].append(re.sub(r"[,\[\]]", "", event_data[i]))
        event_list.append(events)
        event_index_list.append(len(events["T"]))
    return event_list, event_index_list


def extract_event_query(text_list):
    query_elements = ["T", "P", "L", "E"]
    event_pattern = re.compile(
        r"Time: ([^\n]*)\s*(?=Person\(s\)|\Z)"
        r"Person\(s\): ([^\n]*)\s*(?=Location|\Z)"
        r"Location: ([^\n]*)\s*(?=Event|\Z)"
        r"Event: ([^\n]*)\s*(?=Summary|\Z)",
        re.MULTILINE,
    )
    events_list = []
    for text in text_list:
        events = {"key": [], "val": []}
        if text:
            match = event_pattern.match(text.strip())
            if match is not None:
                event_data = {
                    "T": match[1].strip(),
                    "P": match[2].strip(),
                    "L": match[3].strip(),
                    "E": match[4].strip(),
                }
                for element in query_elements:
                    if "N/A" not in event_data[element]:
                        if element != "E":
                            events["key"].append(element)
                        events["val"].append(re.sub(r"[,\[\]]", "", event_data[element]))
        events_list.append(events)
    return events_list


def store_route(sample, sess_route):
    for tag, turn_ids in sess_route.items():
        if tag in MEM_TYPES:
            sample[tag].extend(turn_ids)
        elif tag == "EM_Info":
            for element in ELEMENTS:
                for temp_ele in turn_ids[element]:
                    if "N/A" in temp_ele:
                        sample[tag][element].append("N/A")
                    else:
                        sample[tag][element].append(temp_ele.replace(",", ""))
    for i, turn_id in enumerate(sess_route["EM"]):
        sample["EM_Index"].extend([turn_id] * sess_route["EM_Index"][i])


def process_em(data, types, data_name: str, dates=None):
    """Run the dataset-specific EM event-element extraction prompt on
    texts whose ``types[i][0] == 1``. ``dates[i]`` is the session date of
    ``data[i]``, used to resolve relative time expressions."""
    em_prompt = prompts.event_extract(data_name)
    dates = dates or [None] * len(data)
    prompt_list = [
        em_prompt.format(
            session_date=dates[i] or "unknown date",
            text_to_be_processed=data[i],
        )
        for i in range(len(types)) if types[i][0] == 1
    ]
    return extract_event(asyncio.run(run_async(prompt_list)))


def retrieval_res_setup():
    retrieval_res = {}
    for k in [1, 3, 5, 10]:
        retrieval_res[f"recall@{k}"] = []
        retrieval_res[f"ndcg@{k}"] = []
    return retrieval_res


def corpus_process(sample, emb_dict):
    corpus, corpus_ids, corpus_embs = [], [], {}
    for cur_sess_id, sess in sample["sessions"].items():
        sess_emb = emb_dict[cur_sess_id]
        for key, value in sess_emb.items():
            if key not in corpus_embs:
                corpus_embs[key] = []
            corpus_embs[key].append(value)
        for turn_id, turn in enumerate(sess):
            corpus.append(turn)
            corpus_ids.append(f"{cur_sess_id}-turn_{turn_id}")

    for key, value in corpus_embs.items():
        corpus_embs[key] = torch.cat(corpus_embs[key], dim=0)
    return corpus, corpus_ids, corpus_embs


def routed_corpus_process(qa, sample, corpus_ids, corpus_embs, corpus):
    routed_ids, routed_embs = [], copy.deepcopy(corpus_embs)
    for corpus_id in corpus_ids:
        for key in qa["retrieval_scope"]:
            if corpus_id in sample[key]:
                routed_ids.append(corpus_id)
                break
    indices = [corpus_ids.index(turn_id) for turn_id in routed_ids]
    routed_corpus = [corpus[i] for i in indices]
    routed_embs["sess"] = corpus_embs["sess"][indices]
    return routed_ids, routed_embs, routed_corpus


def full_rank_restore(routed_ids, corpus_ids, routed_ranks):
    full_ranks = [None] * len(routed_ids)
    unsorted_indices = list(range(len(corpus_ids)))
    for rk, idx in enumerate(routed_ranks):
        full_index = corpus_ids.index(routed_ids[idx])
        full_ranks[rk] = full_index
        unsorted_indices.remove(full_index)
    if unsorted_indices:
        full_ranks.extend(unsorted_indices)
    return full_ranks


def get_answer(ans):
    strip_word_list = [
        "\nDialogs:",
        "\n[bot]:",
        "\nAssistant:",
        "\nReview:",
        "\n",
        "[bot]:",
    ]
    cut_word_list = ["\n[human]:", "\nQuestion:", "\nQ:"]

    for strip_word in strip_word_list:
        ans = ans.strip(strip_word)
    for cut_word in cut_word_list:
        if cut_word in ans:
            ans = ans.split(cut_word)[0]
    return ans


def load_gen_corpus(sample, data_name=None):
    """Per-turn-aligned corpus for generation. locomo pairs adjacent
    user/bot turns into one block (duplicated so per-turn retrieval
    indices still map to the pair); other datasets keep one turn = one
    entry."""
    corpus = []
    if data_name == "locomo":
        for sess in sample["sessions"].values():
            for i in range(0, len(sess), 2):
                if i + 1 < len(sess):
                    combined = sess[i] + "\n" + sess[i + 1]
                    corpus.append(combined)
                    corpus.append(combined)
                else:
                    corpus.append(sess[i])
    else:
        for sess in sample["sessions"].values():
            for turn in sess:
                corpus.append(turn)
    return corpus


def load_gen_corpus_with_sid(sample, data_name=None):
    """Like :func:`load_gen_corpus`, but also returns the session id for
    each corpus row (needed to look up session dates)."""
    corpus, sids = [], []
    sess_keys = list(sample["sessions"].keys())
    if data_name == "locomo":
        for sid in sess_keys:
            sess = sample["sessions"][sid]
            for i in range(0, len(sess), 2):
                if i + 1 < len(sess):
                    combined = sess[i] + "\n" + sess[i + 1]
                    corpus.append(combined)
                    sids.append(sid)
                    corpus.append(combined)
                    sids.append(sid)
                else:
                    corpus.append(sess[i])
                    sids.append(sid)
    else:
        for sid in sess_keys:
            for turn in sample["sessions"][sid]:
                corpus.append(turn)
                sids.append(sid)
    return corpus, sids


def reciprocal_rank_fusion(rank_lists, k=60):
    """Reciprocal Rank Fusion: ``score(d) = sum_l 1 / (k + rank_l(d) + 1)``."""
    rrf_scores = {}
    for rank_list in rank_lists:
        for rank, doc_id in enumerate(rank_list):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1 / (k + rank + 1)
    return [
        doc_id for doc_id, _ in sorted(
            rrf_scores.items(), key=lambda item: (item[1], item[0]), reverse=True,
        )
    ]
