"""Train the Memory Type Router: Qwen3-1.7B + LoRA fine-tuned on TriMEM
as a multi-label classifier over {EM, PM, GM}.

Launch (2-GPU example):
    accelerate launch --num_processes 2 --mixed_precision bf16 \\
        experiment/0-router_training.py
"""

import argparse
import math
import random

import pandas as pd
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, default="TriMEM/TriMEM.csv")
parser.add_argument("--model_path", type=str, default="Qwen/Qwen3-1.7B",
                    help="HF id (auto-downloaded) or local path to Qwen3-1.7B.")
parser.add_argument("--save_dir", type=str, default="model/qwen3-1.7b")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--grad_accum", type=int, default=4)
parser.add_argument("--learning_rate", type=float, default=2e-4)
parser.add_argument("--max_length", type=int, default=1024)
parser.add_argument("--warmup_ratio", type=float, default=0.03)
parser.add_argument("--lora_r", type=int, default=16)
parser.add_argument("--lora_alpha", type=int, default=32)
parser.add_argument("--lora_dropout", type=float, default=0.05)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


CATEGORIES = ["Episodic Memory", "Personal Semantic Memory", "General Semantic Memory"]
TAG_NAMES = ["EM", "PM", "GM"]


# System prompt that defines the router's classification task. It is also
# saved alongside the LoRA adapter so inference scripts use an identical
# preamble.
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


def labels_to_target(labels) -> str:
    tags = [TAG_NAMES[i] for i, v in enumerate(labels) if int(v) == 1]
    return ", ".join(tags) if tags else "None"


def load_rows(csv_path: str):
    df = pd.read_csv(csv_path)
    rows = []
    for i in range(len(df)):
        text = str(df.loc[i, "Content"])
        labels = [int(df.loc[i, c]) for c in CATEGORIES]
        rows.append({"text": text, "labels": labels})
    return rows


class SFTDataset(Dataset):
    """Wraps a TriMEM row into ``(prompt + target + eos)`` ids; loss is
    only applied to the target tokens (prompt positions get -100)."""

    def __init__(self, rows, tokenizer, max_length: int):
        self.rows = rows
        self.tok = tokenizer
        self.max_length = max_length
        self.ignore = -100

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        prompt_ids = self.tok(build_prompt(row["text"]),
                              add_special_tokens=False)["input_ids"]
        target_ids = self.tok(" " + labels_to_target(row["labels"]),
                              add_special_tokens=False)["input_ids"]
        eos_id = self.tok.eos_token_id

        input_ids = prompt_ids + target_ids + [eos_id]
        labels = [self.ignore] * len(prompt_ids) + target_ids + [eos_id]
        if len(input_ids) > self.max_length:
            overflow = len(input_ids) - self.max_length
            input_ids = input_ids[overflow:]
            labels = labels[overflow:]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }


def collate_fn(batch, pad_id, ignore=-100):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids, attention_mask, labels = [], [], []
    for b in batch:
        pad = max_len - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * pad)
        attention_mask.append(b["attention_mask"] + [0] * pad)
        labels.append(b["labels"] + [ignore] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def main():
    set_seed(args.seed)
    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum)
    is_main = accelerator.is_main_process

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    rows = load_rows(args.data_path)
    random.seed(args.seed)
    random.shuffle(rows)

    loader = DataLoader(
        SFTDataset(rows, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
        drop_last=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    total_steps = max(1, math.ceil(len(loader) / args.grad_accum)) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps,
    )

    model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler
    )

    for epoch in range(args.epochs):
        model.train()
        running_loss, n_batches = 0.0, 0
        for batch in tqdm(loader, disable=not is_main, desc=f"epoch {epoch + 1}"):
            with accelerator.accumulate(model):
                outputs = model(**batch)
                accelerator.backward(outputs.loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            running_loss += outputs.loss.detach().float().item()
            n_batches += 1
        if is_main:
            print(f"epoch {epoch + 1} avg_loss {running_loss / max(1, n_batches):.4f}")

    accelerator.wait_for_everyone()
    if is_main:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(args.save_dir)
        tokenizer.save_pretrained(args.save_dir)
        with open(f"{args.save_dir}/system_prompt.txt", "w", encoding="utf-8") as f:
            f.write(SYSTEM_PROMPT)


if __name__ == "__main__":
    main()
