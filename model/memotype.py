# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]
"""Type-specific retrieval strategies (Section 2.4 of the paper).

A single ``retrieve(qa, sample, routed_ids, routed_embs)`` entry point
dispatches by ``qa['retrieval_type']``:

  * EM -- decompose-then-align (Eq. 3): base similarity + element-wise
    matches on extracted (T, P, L, Event) elements, fused via RRF with
    the HyDE rank.
  * PM -- reverse expansion (Eq. 4): max similarity over K hypothetical
    queries generated per memory, fused with HyDE and the base
    query-vs-session rank.
  * GM -- HyDE + base query-vs-session, fused via RRF.
  * Otherwise -- plain query-vs-session similarity.
"""

import os
import sys
import asyncio

import torch
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiment.async_llm import run_async  # noqa: E402
from experiment.data_utils import reciprocal_rank_fusion  # noqa: E402
from model.prompt_registry import prompts  # noqa: E402


CATEGORIES = ["EM", "PM", "GM"]


class MemoType:
    """Type-aware retriever.

    Parameters
    ----------
    retriever : str
        ``contriever`` (default), ``mpnet``, ``minilm``, or ``qaminilm``.
    pm_n : int
        K in Eq. 4 -- hypothetical queries per PM memory (default 3).
    """

    def __init__(self, retriever: str = "contriever", pm_n: int = 3):
        self.retriever = retriever
        self.pm_n = pm_n
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if retriever == "contriever":
            self.model = AutoModel.from_pretrained("facebook/contriever").to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained("facebook/contriever")
        elif retriever == "mpnet":
            self.model = SentenceTransformer(
                "sentence-transformers/multi-qa-mpnet-base-cos-v1"
            )
        elif retriever == "minilm":
            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        elif retriever == "qaminilm":
            self.model = SentenceTransformer(
                "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
            )
        else:
            raise ValueError(f"Unsupported retriever: {retriever}")

    def get_score(self, query: str, corpus_emb: torch.Tensor) -> torch.Tensor:
        """Dot-product scores of ``query`` against each row of ``corpus_emb``."""
        if self.retriever == "contriever":
            def mean_pooling(token_embeddings, mask):
                token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
                return token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]

            with torch.no_grad():
                inputs = self.tokenizer(
                    [query], padding=True, truncation=True, return_tensors="pt"
                )
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                qv = mean_pooling(outputs[0], inputs["attention_mask"]).detach().cpu()
                return (qv @ corpus_emb.T).squeeze()

        with torch.no_grad():
            qv = self.model.encode(
                query, convert_to_tensor=True, show_progress_bar=False,
            ).detach().cpu()
        return (qv @ corpus_emb.T).squeeze()

    def memory_gen(self, query_list, data_name: str, num: int = 5):
        """HyDE: ``num`` hypothetical memories per query (Eq. 1)."""
        template = prompts.hyde_memory_gen(data_name)
        prompt_list = []
        for q in query_list:
            prompt_list.extend([template.format(query_to_be_answered=q)] * num)
        answers = asyncio.run(
            run_async(prompt_list, model="gpt-4o-mini", temp=2, topp=0.9)
        )
        return [answers[i:i + num] for i in range(0, len(answers), num)]

    @staticmethod
    def _to_rank_list(scores):
        if isinstance(scores, torch.Tensor):
            if scores.dim() == 0:
                return [0]
            return scores.argsort(descending=True).tolist()
        return list(scores)

    @staticmethod
    def _scatter_to_routed(scores_sub, sub_idx_in_routed, n_routed,
                           fill=float("-inf")):
        """Place ``scores_sub`` into a full-length tensor at the given
        indices; positions outside ``sub_idx_in_routed`` get ``fill``."""
        out = torch.full((n_routed,), fill, dtype=torch.float32)
        if isinstance(scores_sub, torch.Tensor):
            scores_sub = scores_sub.detach().to(torch.float32).cpu()
            if scores_sub.dim() == 0:
                scores_sub = scores_sub.view(1)
        elif isinstance(scores_sub, (int, float)):
            scores_sub = [float(scores_sub)]
        if hasattr(scores_sub, "numel") and scores_sub.numel() < len(sub_idx_in_routed):
            return out
        for j, idx in enumerate(sub_idx_in_routed):
            out[idx] = float(scores_sub[j])
        return out

    def _em_retrieve(self, qa, sample, routed_ids, routed_embs):
        """EM channel (Eq. 3): RRF of HyDE rank and a base rank that's
        augmented with element-wise (T, P, L) alignment plus the event
        description vs. session rank."""
        rank_list = [self._to_rank_list(
            self.get_score(qa["fake_memory"][0], routed_embs["sess"])
        )]
        base = self.get_score(qa["question"], routed_embs["sess"])

        em_set = set(sample.get("EM", []))
        em_index_list = [i for i, tid in enumerate(routed_ids) if tid in em_set]
        qe = qa.get("query_event", {"key": [], "val": []})
        keys, vals = qe.get("key", []), qe.get("val", [])

        if keys:
            for k, v in zip(keys, vals):
                if k in ("L", "P", "T") and k in routed_embs:
                    scores_e = self.get_score(v, routed_embs[k])
                    if scores_e.dim() == 0:
                        scores_e = scores_e.view(1)
                    # Aggregate element scores back to per-EM-turn by
                    # taking the max across that turn's events.
                    full = torch.zeros_like(base)
                    pos = 0
                    for em_idx in em_index_list:
                        em_len = sample["EM_Index"].count(routed_ids[em_idx])
                        if em_len > 0:
                            full[em_idx] = max(scores_e[pos:pos + em_len])
                            pos += em_len
                    base = base + 0.5 * full
            # Last val is the event description (E in Eq. 3).
            base = base + 0.5 * self.get_score(vals[-1], routed_embs["sess"])
        rank_list.append(self._to_rank_list(base))
        return list(reciprocal_rank_fusion(rank_list))

    def _pm_rank_augq(self, qa, sample, routed_ids, routed_embs):
        """PM main scorer (Eq. 4): ``max_j sim(q, augQ_j)`` per memory."""
        n_routed = len(routed_ids)
        pm_set = set(sample.get("PM", []))
        pm_idx_in_routed = [i for i, tid in enumerate(routed_ids) if tid in pm_set]
        if not pm_idx_in_routed or "PM_q_flat" not in routed_embs:
            return self._to_rank_list(self.get_score(qa["question"], routed_embs["sess"]))

        pm_q_flat = routed_embs["PM_q_flat"]
        n_pm_max = pm_q_flat.shape[0] // self.pm_n
        pm_pos_in_sample = {tid: j for j, tid in enumerate(sample["PM"])}

        valid_idx, valid_pos = [], []
        for i in pm_idx_in_routed:
            j = pm_pos_in_sample.get(routed_ids[i])
            if j is not None and j < n_pm_max:
                valid_idx.append(i)
                valid_pos.append(j)
        if not valid_idx:
            return self._to_rank_list(self.get_score(qa["question"], routed_embs["sess"]))

        sel_rows = []
        for j in valid_pos:
            sel_rows.extend(range(j * self.pm_n, (j + 1) * self.pm_n))
        scores = self.get_score(qa["question"], pm_q_flat[sel_rows])
        if scores.dim() == 0:
            scores = scores.view(1)
        pm_scores = scores.view(len(valid_idx), self.pm_n).max(dim=1).values
        full = self._scatter_to_routed(pm_scores, valid_idx, n_routed)
        return self._to_rank_list(full)

    def _pm_retrieve(self, qa, sample, routed_ids, routed_embs):
        """PM channel: RRF of HyDE, the augQ-max score (Eq. 4), and the
        plain query-vs-session rank."""
        ranks = [
            self._to_rank_list(self.get_score(qa["fake_memory"][0], routed_embs["sess"])),
            self._pm_rank_augq(qa, sample, routed_ids, routed_embs),
            self._to_rank_list(self.get_score(qa["question"], routed_embs["sess"])),
        ]
        return list(reciprocal_rank_fusion(ranks))

    def _gm_retrieve(self, qa, routed_embs):
        """GM channel: HyDE + query-vs-session, fused via RRF."""
        ranks = [
            self._to_rank_list(self.get_score(qa["fake_memory"][0], routed_embs["sess"])),
            self._to_rank_list(self.get_score(qa["question"], routed_embs["sess"])),
        ]
        return list(reciprocal_rank_fusion(ranks))

    def retrieve(self, qa, sample, routed_ids, routed_embs):
        """Dispatch to the type-specific channel; default to plain
        query-vs-session if the type is missing/unknown."""
        rt = qa.get("retrieval_type")
        if rt == "EM":
            return self._em_retrieve(qa, sample, routed_ids, routed_embs)
        if rt == "PM":
            return self._pm_retrieve(qa, sample, routed_ids, routed_embs)
        if rt == "GM":
            return self._gm_retrieve(qa, routed_embs)
        return self._to_rank_list(self.get_score(qa["question"], routed_embs["sess"]))
