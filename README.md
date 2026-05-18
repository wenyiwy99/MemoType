# MemoType

![MemoType Framework](Fig/memotype.png)

Official implementation of the paper **"Memory Type Varies: Empowering LLM Agents for Long-Term Memory with Diverse Strategies"**.

---

## Table of Contents

- [Overview](#overview)
- [TriMEM Benchmark](#trimem-benchmark)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Usage](#usage)
  - [Step 0: Router Training](#step-0-router-training)
  - [Step 1: Memory Routing](#step-1-memory-routing)
  - [Step 2: Embedding Construction & Query Routing](#step-2-embedding-construction--query-routing)
  - [Step 3: Retrieval](#step-3-retrieval)
  - [Step 4: Generation](#step-4-generation)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---

## Overview

Inspired by Tulving's distinction between episodic and semantic memory, **MemoType** partitions long-term memory into three types and applies a tailored retrieval strategy to each:

| Memory Type | Description | Retrieval Strategy |
|-------------|-------------|--------------------|
| **Episodic Memory (EM)** | Events anchored in time/place/participants (*"George and I climbed Mount Tai last month"*) | Decompose-then-align: extract (Time, Person, Location, Event) elements and add element-wise similarity to the base score. |
| **Personal Semantic Memory (PM)** | User-related facts/preferences (*"I studied mathematics at NYU"*) | Reverse expansion: generate K hypothetical *queries* per memory; relevance = max similarity over them. |
| **General Semantic Memory (GM)** | World knowledge (*"Water boils at 100°C"*) | HyDE: generate hypothetical memories from the query and fuse with the original query. |

A lightweight **Memory Type Router** (Qwen3-1.7B + LoRA, trained on TriMEM) classifies every memory turn. A symmetric **Query Type Router** classifies queries by generating K=5 hypothetical memories and voting on their predicted types. Channel rankings are fused with **Reciprocal Rank Fusion**.

---

## TriMEM Benchmark

We construct **TriMEM**, a memory multi-classification benchmark for evaluating memory type classification. Each memory entry is labeled with binary indicators (0 or 1) for the three memory types.

| Dataset | Format | Labels |
|---------|--------|--------|
| TriMEM | CSV | Episodic Memory, Personal Semantic Memory, General Semantic Memory |

📁 **Location**: `TriMEM/TriMEM.csv`

---

## Installation

Create the conda environment with all dependencies:

```bash
conda env create -f environment.yml
conda activate memotype
```

<details>
<summary>📦 Key Dependencies</summary>

- Python 3.9
- PyTorch 2.5.1
- Transformers 4.51.3 (required for Qwen3)
- Tokenizers 0.21.0
- PEFT 0.13.2 (LoRA fine-tuning for the router)
- Accelerate 1.1.1 (multi-GPU launcher for router training)
- Sentence-Transformers 4.0.1
- aiohttp 3.10.10 (async OpenAI-compatible client)
- HuggingFace `evaluate` 0.4.3 + `rouge_score` 0.1.2 + `bert-score` 0.3.13

</details>

---

## Data Preparation

### Datasets

| Dataset | Source | Description |
|---------|--------|-------------|
| LoCoMo | Pre-included | Multi-turn conversation dataset |
| LongMemEval-S | [GitHub](https://github.com/xiaowu0162/LongMemEval) | Short-context evaluation |
| LongMemEval-M | [GitHub](https://github.com/xiaowu0162/LongMemEval) | Medium-context evaluation |
| PerLTQA | [GitHub](https://github.com/Elvin-Yiming-Du/PerLTQA) | Personal long-term QA |

### Processing Steps

1. Download LongMemEval-S and LongMemEval-M datasets from the [official repository](https://github.com/xiaowu0162/LongMemEval)

2. Place the datasets in the origin data folder:
   ```bash
   mv LongMemEval-S.json data/origin_data/
   mv LongMemEval-M.json data/origin_data/
   ```

3. Run the preprocessing script:
   ```bash
   python data/data_init_process.py
   ```

4. Processed data will be available in `data/process_data/`

---

## Usage

### Configuration

**⚠️ Important**: Before running experiments, configure your API credentials in `experiment/async_llm.py`:

```python
API_KEY = 'your-api-key'
BASE_URL = 'your-base-url'
```

> All commands below assume the working directory is the repo root.
>
> The base model `Qwen/Qwen3-1.7B` is auto-downloaded from the Hugging Face
> Hub on first use by `transformers`. To use a local copy, pass
> `--qwen3-base /path/to/Qwen3-1.7B` to Steps 0 / 1 / 2.

### Step 0: Router Training

Fine-tune Qwen3-1.7B on TriMEM with LoRA for the Memory Type Router.
The adapter is saved to `model/qwen3-1.7b/`.

```bash
accelerate launch --num_processes 2 --mixed_precision bf16 \
    experiment/0-router_training.py
```

### Step 1: Memory Routing

Run the router over every dialogue turn (multi-label EM / PM / GM
classification), then extract the (Time, Person, Location) elements for
EM turns.

```bash
ADAPTER=model/qwen3-1.7b
python experiment/1-memory_route.py --data locomo --adapter $ADAPTER
```

### Step 2: Embedding Construction & Query Routing

Encode session turns (and EM T/P/L elements) into embeddings, then route
queries via the Query Type Router: K=5 hypothetical memories are
generated per query, classified by the same router, and the dominant
type is taken as the query type.

```bash
python experiment/2-construct_emb.py --data locomo --retriever contriever
python experiment/2-query_route.py   --data locomo --adapter $ADAPTER
```

### Step 3: Retrieval

Type-aware retrieval: each query is restricted to its predicted type's
subspace, then a tailored strategy is applied (event-element alignment
for EM, doc2query expansion for PM, HyDE for GM). Channel rankings are
fused with Reciprocal Rank Fusion.

```bash
python experiment/3-retrieve.py --data locomo --retriever contriever
```

### Step 4: Generation

Query-conditioned pruning + answer generation: the LLM first drafts an
answer while citing the memory references it relied on, then re-answers
using only the cited memories. GPT-5.2 judges the final response.

```bash
python experiment/4-generate.py --data locomo --retriever contriever
```

Outputs:

- `result/generation/<data>/<data>_<retriever>_top<T>.json` -- per-qa
  intermediates (Stage-1 draft, parsed refs, Stage-2 response, judge
  verdict).
- `result/generation/<data>_generation.csv` -- 8-column main table:
  `GPT5Judge / F1 / BLEU / Rouge1 / Rouge2 / RougeL / RougeLsum /
  BERTScore`.

### Quick Start

Run all steps sequentially:

```bash
# Replace 'locomo' with your dataset name: locomo, longmemeval_s, longmemeval_m, perltqa
DATA=locomo
ADAPTER=model/qwen3-1.7b

accelerate launch --num_processes 2 --mixed_precision bf16 \
    experiment/0-router_training.py
python experiment/1-memory_route.py  --data $DATA --adapter $ADAPTER
python experiment/2-construct_emb.py --data $DATA --retriever contriever
python experiment/2-query_route.py   --data $DATA --adapter $ADAPTER
python experiment/3-retrieve.py      --data $DATA --retriever contriever
python experiment/4-generate.py      --data $DATA --retriever contriever
```

---

## Project Structure

```
MemoType/
├── data/
│   ├── origin_data/                 # Raw datasets
│   ├── process_data/                # Processed datasets
│   └── data_init_process.py         # Data preprocessing script
├── experiment/
│   ├── 0-router_training.py         # Qwen3-1.7B + LoRA SFT (Memory Type Router)
│   ├── 1-memory_route.py            # Per-turn EM/PM/GM routing + EM event element extraction
│   ├── 2-construct_emb.py           # Session + EM T/P/L embeddings
│   ├── 2-query_route.py             # Query Type Router (K=5 hypothetical memories)
│   ├── 3-retrieve.py                # Type-aware retrieval with RRF
│   ├── 4-generate.py                # Query-conditioned pruning + answer generation
│   ├── async_llm.py                 # Async LLM client
│   ├── data_utils.py                # Shared loaders / routers / extractors
│   ├── gen_eval_utils.py            # F1 / BLEU / ROUGE / BERTScore
│   └── ret_eval_utils.py            # Recall@k / NDCG@k
├── model/
│   ├── memotype.py                  # Type-specific retrieval strategies
│   ├── prompt_registry.py           # Dataset-aware prompt lookup
│   └── instructions/
│       ├── locomo/                  # EM doc-side, EM query-side, PM doc2query
│       ├── longmemeval/             # EM doc-side, EM query-side, PM doc2query
│       ├── perltqa/                 # EM doc-side, EM query-side, PM doc2query
│       └── common/                  # answer-with-refs, re-answer, llm judge, HyDE
├── TriMEM/
│   └── TriMEM.csv                   # Benchmark dataset
├── Fig/
│   └── memotype.png                 # Framework diagram
├── environment.yml                  # Conda environment
└── README.md
```

### Adding a new dataset

Drop a new sub-directory `model/instructions/<my_data>/` with `event_extract.md`,
`query_event_extract.md`, and `pm_doc2query.md`, then add a branch to
`_ds_tag` in `model/prompt_registry.py`. All pipeline scripts will pick up
the new prompts automatically -- no other edits required.

---

## Acknowledgements

We thank the creators of the following resources:

- [LoCoMo](https://github.com/snap-research/locomo) - Long-context conversation dataset
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) - Long-term memory evaluation benchmark
- [Contriever](https://github.com/facebookresearch/contriever) - Dense retriever

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{memotype,
  title={Memory Type Varies: Empowering LLM Agents for Long-Term Memory with Diverse Strategies},
  author={},
  journal={},
  year={2026}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
