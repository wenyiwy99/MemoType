"""Build per-session embeddings:
  * ``sess`` -- every turn of the session.
  * ``T`` / ``P`` / ``L`` -- embeddings of the (Time, Person, Location)
    strings extracted from EM turns (used by the EM retrieval strategy).
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_data, load_session  # noqa: E402

ELEMENTS = ["T", "P", "L"]


class EmbeddingModel:
    """Wraps a retriever (contriever / mpnet / minilm / qaminilm) behind a
    single ``get_emb(texts) -> Tensor`` API. ``"N/A"`` strings are encoded
    as zero vectors so they don't bias element-wise EM scoring."""

    def __init__(self, retriever: str):
        self.retriever = retriever
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        if retriever == "contriever":
            self.model = AutoModel.from_pretrained("facebook/contriever").to(device)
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

    def get_emb(self, texts):
        def mean_pooling(token_embeddings, mask):
            token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
            return token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]

        if self.retriever == "contriever":
            with torch.no_grad():
                chunks = []
                for batch in DataLoader(texts, batch_size=64, shuffle=False):
                    inputs = self.tokenizer(
                        batch, padding=True, truncation=True, return_tensors="pt"
                    )
                    inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                    out = self.model(**inputs)
                    chunks.append(
                        mean_pooling(out[0], inputs["attention_mask"]).detach().cpu()
                    )
                emb = torch.cat(chunks, dim=0)
        else:
            emb = self.model.encode(texts)
            emb = emb.cpu() if isinstance(emb, torch.Tensor) else torch.tensor(emb)

        for i, text in enumerate(texts):
            if text == "N/A":
                emb[i] = torch.zeros(emb.size(1))
        return emb


def main(args):
    data_path = f"data/process_data/{args.data}.json"
    route_path = f"data/process_data/{args.data}/{args.data}_memory_routed.json"
    save_path = f"data/data_emb/{args.data}/{args.data}_{args.retriever}.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if not os.path.exists(route_path):
        raise FileNotFoundError(
            f"Memory route file not found: {route_path}. "
            f"Run experiment/1-memory_route.py first."
        )

    session_dicts, _ = load_session(data_path)
    mem_route = load_data(route_path)
    model = EmbeddingModel(args.retriever)

    emb_dicts = {}
    for sid in tqdm(session_dicts.keys(), desc="encode"):
        sess = session_dicts[sid]
        emb_dicts[sid] = {}
        if sess:
            emb_dicts[sid]["sess"] = model.get_emb(sess)
        em_info = mem_route.get(sid, {}).get("EM_Info", {ele: [] for ele in ELEMENTS})
        for ele in ELEMENTS:
            if em_info.get(ele):
                emb_dicts[sid][ele] = model.get_emb(em_info[ele])

    torch.save(emb_dicts, save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construct memory embeddings.")
    parser.add_argument("--data", default="locomo",
                        choices=["locomo", "longmemeval_s", "longmemeval_m", "perltqa"])
    parser.add_argument("--retriever", default="contriever",
                        choices=["contriever", "mpnet", "minilm", "qaminilm"])
    args = parser.parse_args()
    main(args)
