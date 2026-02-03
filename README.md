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

MemoType is a novel framework that categorizes long-term memory into three distinct types based on cognitive science principles, enabling LLM agents to adopt **diverse retrieval strategies** tailored to each memory type:

| Memory Type | Description | Example |
|-------------|-------------|---------|
| **Episodic Memory (EM)** | Specific events with temporal-spatial context | *"George and I climbed Mount Tai last month"* → *"Where did George go four weeks ago?"* |
| **Personal Semantic Memory (PM)** | Personal facts and preferences | *"I studied mathematics at NYU"* → *"What is my major?"* |
| **General Semantic Memory (GM)** | World knowledge and general facts | General knowledge queries |

Our approach introduces a **Memory Type Router** that classifies both memories and queries, then applies type-specific retrieval strategies to improve answer accuracy.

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

- Python 3.9+
- PyTorch 2.5.1
- Transformers 4.45.2
- Sentence-Transformers 4.0.1
- BERTScore 0.3.13

</details>

---

## Data Preparation

### Datasets

| Dataset | Source | Description |
|---------|--------|-------------|
| LoCoMo | Pre-included | Multi-turn conversation dataset |
| LongMemEval-S | [GitHub](https://github.com/xiaowu0162/LongMemEval) | Short-context evaluation |
| LongMemEval-M | [GitHub](https://github.com/xiaowu0162/LongMemEval) | Medium-context evaluation |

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

### Step 0: Router Training

Train the memory type classification router:

```bash
python experiment/0-router_training.py
```

### Step 1: Memory Routing

Route memories to their corresponding types:

```bash
python experiment/1-memory_route.py --data locomo
```

### Step 2: Embedding Construction & Query Routing

Construct embeddings for retrieval and route queries:

```bash
python experiment/2-construct_emb.py --data locomo
python experiment/2-query_route.py --data locomo
```

### Step 3: Retrieval

Retrieve relevant memories based on routed queries:

```bash
python experiment/3-retrieve.py --data locomo
```

### Step 4: Generation

Generate final answers:

```bash
python experiment/4-generate.py --data locomo
```

### Quick Start

Run all steps sequentially:

```bash
# Replace 'locomo' with your dataset name: locomo, longmemeval_s, longmemeval_m
DATA=locomo

python experiment/0-router_training.py
python experiment/1-memory_route.py --data $DATA
python experiment/2-construct_emb.py --data $DATA
python experiment/2-query_route.py --data $DATA
python experiment/3-retrieve.py --data $DATA
python experiment/4-generate.py --data $DATA
```

---

## Project Structure

```
MemoType/
├── data/
│   ├── origin_data/          # Raw datasets
│   ├── process_data/         # Processed datasets
│   └── data_init_process.py  # Data preprocessing script
├── experiment/
│   ├── 0-router_training.py  # Router training
│   ├── 1-memory_route.py     # Memory classification
│   ├── 2-construct_emb.py    # Embedding construction
│   ├── 2-query_route.py      # Query classification
│   ├── 3-retrieve.py         # Memory retrieval
│   ├── 4-generate.py         # Answer generation
│   └── async_llm.py          # LLM API utilities
├── model/
│   ├── memotype.py           # Core MemoType model
│   └── instructions/         # Prompt templates
├── TriMEM/
│   └── TriMEM.csv            # Benchmark dataset
├── Fig/
│   └── memotype.png          # Framework diagram
├── environment.yml           # Conda environment
└── README.md
```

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
@article{memotype2024,
  title={Memory Type Varies: Empowering LLM Agents for Long-Term Memory with Diverse Strategies},
  author={},
  journal={},
  year={2024}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
