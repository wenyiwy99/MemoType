"""Type-aware retrieval.

For every query, restrict the candidate corpus to its predicted memory
type (Eq. 2 in the paper), then score with the type-specific strategy
implemented in :class:`model.memotype.MemoType`:

  * EM -- decompose-then-align (Eq. 3): base similarity + element-wise
    matches on extracted (T, P, L, Event) elements.
  * PM -- reverse expansion (Eq. 4): score = max similarity over K
    hypothetical *queries* generated per memory.
  * GM -- HyDE: original query + hypothetical memory, fused with RRF.
"""

import argparse
import asyncio
import gc
import json
import os
import sys

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from async_llm import run_async_with_validate  # noqa: E402
from data_utils import (  # noqa: E402
    corpus_process,
    full_rank_restore,
    load_data,
    retrieval_res_setup,
    routed_corpus_process,
)
from ret_eval_utils import evaluate_retrieval, retrieval_res_save  # noqa: E402
from model.memotype import MemoType  # noqa: E402
from model.prompt_registry import prompts  # noqa: E402


PM_N = 3  # K in Eq. 4: number of hypothetical queries per PM memory.
DEFAULT_CONCURRENCY = 100
DEFAULT_CHUNK_SIZE = 20000


_RETRIEVER_TO_ST = {
    "mpnet": "sentence-transformers/multi-qa-mpnet-base-cos-v1",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "qaminilm": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
}
_DEFAULT_DIM = {"contriever": 768, "mpnet": 768, "minilm": 384, "qaminilm": 384}


def _looks_like_doc2query(s: str) -> bool:
    return bool(s) and any(ln.strip() for ln in s.strip().splitlines())


def chunked_run_with_validate(prompt_list, validator, concurrency, desc,
                              checkpoint_path=None, chunk_size=DEFAULT_CHUNK_SIZE):
    """Run prompts in chunks of ``chunk_size`` and checkpoint after each
    chunk so we can resume on OOM/kill."""
    n = len(prompt_list)
    outs = [None] * n

    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("n") == n and len(saved.get("outs", [])) == n:
                outs = list(saved["outs"])
        except Exception:
            pass

    todo = [i for i, o in enumerate(outs) if o is None]
    for chunk_start in range(0, len(todo), chunk_size):
        chunk_idx = todo[chunk_start:chunk_start + chunk_size]
        chunk_outs = asyncio.run(
            run_async_with_validate(
                [prompt_list[i] for i in chunk_idx],
                validator=validator,
                concurrency=concurrency,
                max_validate_retry=2,
                desc=f"{desc}[{chunk_start}:{chunk_start + len(chunk_idx)}]",
            )
        )
        for i, o in zip(chunk_idx, chunk_outs):
            outs[i] = o if o is not None else ""
        if checkpoint_path:
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump({"n": n, "outs": outs}, f, ensure_ascii=False)
    return outs


def _build_encoder(retriever: str):
    """Return ``(encode_fn, underlying_model)`` for PM augQ encoding."""
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if retriever == "contriever":
        model = AutoModel.from_pretrained("facebook/contriever").to(device)
        tok = AutoTokenizer.from_pretrained("facebook/contriever")

        def mean_pooling(token_embeddings, mask):
            token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
            return token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]

        def encode(texts, batch_size=64):
            if not texts:
                return torch.zeros(0, _DEFAULT_DIM[retriever])
            chunks = []
            with torch.no_grad():
                for batch in DataLoader(texts, batch_size=batch_size, shuffle=False):
                    inputs = tok(batch, padding=True, truncation=True,
                                 return_tensors="pt", max_length=512)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    out = model(**inputs)
                    chunks.append(mean_pooling(out[0], inputs["attention_mask"]).detach().cpu())
            return torch.cat(chunks, dim=0)

        return encode, model

    if retriever in _RETRIEVER_TO_ST:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(_RETRIEVER_TO_ST[retriever], device=str(device))
        dim = st_model.get_sentence_embedding_dimension() or _DEFAULT_DIM[retriever]

        def encode(texts, batch_size=64):
            if not texts:
                return torch.zeros(0, dim)
            with torch.no_grad():
                emb = st_model.encode(
                    list(texts), batch_size=batch_size,
                    convert_to_tensor=True, show_progress_bar=False,
                ).cpu()
            return emb

        return encode, st_model

    raise ValueError(f"Unsupported retriever: {retriever}")


def build_pm_augq(data_path, mem_route_dict, data_name, concurrency,
                  ckpt_path=None, chunk_size=DEFAULT_CHUNK_SIZE):
    """Generate ``PM_N`` hypothetical queries per PM-routed turn (the
    reverse-expansion step from Section 2.4)."""
    template = prompts.pm_doc2query(data_name)
    data = load_data(data_path)
    sid_to_session = {
        sid: sess for sample in data for sid, sess in sample["sessions"].items()
    }
    del data
    gc.collect()

    jobs = []
    for sid, route in mem_route_dict.items():
        sess = sid_to_session.get(sid)
        if not sess:
            continue
        for tid in route.get("PM", []):
            try:
                ti = int(tid.rsplit("-turn_", 1)[1])
            except Exception:
                continue
            if ti < len(sess):
                jobs.append((sid, tid, sess[ti]))

    if not jobs:
        return {}

    outs = chunked_run_with_validate(
        [template.format(text=t, n=PM_N) for _, _, t in jobs],
        validator=_looks_like_doc2query,
        concurrency=concurrency,
        desc="pm_doc2query",
        checkpoint_path=ckpt_path,
        chunk_size=chunk_size,
    )

    by_sid = {}
    for (sid, tid, original_text), out in zip(jobs, outs):
        lines = [ln.lstrip("0123456789.- )(]:[ \t").strip()
                 for ln in (out or "").strip().splitlines()
                 if ln.strip()]
        cleaned = [ln for ln in lines if ln] or [original_text]
        # Pad or trim to exactly PM_N entries.
        cleaned = (cleaned + [cleaned[-1]] * PM_N)[:PM_N]
        rec = by_sid.setdefault(sid, {"tids": [], "aug": []})
        rec["tids"].append(tid)
        rec["aug"].append(cleaned)
    return by_sid


def encode_pm_augq(pm_aug_dict, mem_route_dict, base_emb_path, out_path, retriever):
    """Encode ``PM_q_flat`` per session while preserving the ``sess`` /
    T / P / L tensors produced by 2-construct_emb.py."""
    base = torch.load(base_emb_path, weights_only=True)
    emb_dicts = {}
    for sid, sub in base.items():
        if not isinstance(sub, dict):
            continue
        out_sub = {}
        if "sess" in sub:
            out_sub["sess"] = sub["sess"]
        for ele in ("T", "P", "L"):
            if ele in sub:
                out_sub[ele] = sub[ele]
        emb_dicts[sid] = out_sub
    del base
    gc.collect()

    encode, model = _build_encoder(retriever)
    dim = _DEFAULT_DIM.get(retriever, 768)

    for sid in tqdm(list(emb_dicts.keys()), desc=f"encode PM augQ [{retriever}]"):
        ordered_tids = list(mem_route_dict.get(sid, {}).get("PM", []))
        rec = pm_aug_dict.get(sid, {"tids": [], "aug": []})
        rec_lookup = {tid: aug for tid, aug in zip(rec["tids"], rec["aug"])}

        if not ordered_tids:
            emb_dicts[sid]["PM_q_flat"] = torch.zeros(0, dim)
            continue

        flat_texts = []
        for tid in ordered_tids:
            aug_list = list(rec_lookup.get(tid, [])) + [""] * PM_N
            aug_list = aug_list[:PM_N]
            # Empty strings get encoded as a single space so the retriever
            # still produces a stable (low-information) vector.
            flat_texts.extend(t if t else " " for t in aug_list)
        emb_dicts[sid]["PM_q_flat"] = encode(flat_texts)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(emb_dicts, out_path)
    del model
    torch.cuda.empty_cache()


def run_retrieve(data, emb_path, save_dir, data_name, retriever, memo):
    emb_dict = torch.load(emb_path, weights_only=True)
    retrieval_res = retrieval_res_setup()

    for sample in tqdm(data, desc=f"{data_name}/retrieve"):
        corpus, corpus_ids, corpus_embs = corpus_process(sample, emb_dict)
        for qa in sample["qa"]:
            routed_ids, routed_embs, _ = routed_corpus_process(
                qa, sample, corpus_ids, corpus_embs, corpus
            )
            ranks = memo.retrieve(qa, sample, routed_ids, routed_embs)
            full_ranks = full_rank_restore(routed_ids, corpus_ids, ranks)
            qa["retrieval_res"] = full_ranks
            # Abstention questions in longmemeval (`*_abs`) have no answer
            # ids; skip metric accumulation but still write retrieval_res.
            if not data_name.startswith("longmemeval") or not qa.get("question_id", "").endswith("_abs"):
                for k in (1, 3, 5, 10):
                    rec, nd = evaluate_retrieval(
                        full_ranks, qa["answer_ids"], corpus_ids, k
                    )
                    retrieval_res[f"recall@{k}"].append(rec)
                    retrieval_res[f"ndcg@{k}"].append(nd)

    os.makedirs(save_dir, exist_ok=True)
    json_path = f"{save_dir}/{data_name}_{retriever}.json"
    csv_path = f"{save_dir}/{data_name}_{retriever}.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    retrieval_res_save(csv_path, retrieval_res)

    summary = {
        f"{m}@{k}": (sum(retrieval_res[f"{m}@{k}"])
                     / max(1, len(retrieval_res[f"{m}@{k}"]))) * 100
        for m in ("recall", "ndcg") for k in (1, 3, 5, 10)
    }
    print({k: round(v, 4) for k, v in summary.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    choices=["locomo", "longmemeval_s", "longmemeval_m", "perltqa"])
    ap.add_argument("--retriever", default="contriever",
                    choices=["contriever", "mpnet", "minilm", "qaminilm"])
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    args = ap.parse_args()

    data_path = f"data/process_data/{args.data}.json"
    routed_path = f"data/process_data/{args.data}/{args.data}_routed.json"
    mem_routed_path = f"data/process_data/{args.data}/{args.data}_memory_routed.json"
    base_emb_path = f"data/data_emb/{args.data}/{args.data}_{args.retriever}.pt"

    out_data_dir = f"data/process_data/{args.data}"
    out_emb_dir = f"data/data_emb/{args.data}"
    augq_json_path = f"{out_data_dir}/{args.data}_pm_augq.json"
    augq_ckpt_path = f"{out_data_dir}/{args.data}_pm_doc2query.ckpt.json"
    final_emb_path = f"{out_emb_dir}/{args.data}_pm_{args.retriever}.pt"
    save_dir = f"result/retrieval/{args.data}"

    for path in (routed_path, mem_routed_path, base_emb_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing required input: {path}")

    mem_route_dict = load_data(mem_routed_path)

    # 1. PM reverse expansion: generate K hypothetical queries per PM turn.
    if os.path.exists(augq_json_path):
        pm_aug_dict = load_data(augq_json_path)
    else:
        pm_aug_dict = build_pm_augq(
            data_path, mem_route_dict, args.data,
            concurrency=args.concurrency,
            ckpt_path=augq_ckpt_path, chunk_size=args.chunk_size,
        )
        os.makedirs(out_data_dir, exist_ok=True)
        with open(augq_json_path, "w", encoding="utf-8") as f:
            json.dump(pm_aug_dict, f, ensure_ascii=False)

    # 2. Encode PM hypothetical queries (PM_q_flat) into the emb file used at retrieval.
    if not os.path.exists(final_emb_path):
        encode_pm_augq(
            pm_aug_dict, mem_route_dict, base_emb_path, final_emb_path,
            retriever=args.retriever,
        )

    # 3. Type-aware retrieval.
    data = load_data(routed_path)
    memo = MemoType(retriever=args.retriever, pm_n=PM_N)
    run_retrieve(data, final_emb_path, save_dir, args.data, args.retriever, memo)


if __name__ == "__main__":
    main()
