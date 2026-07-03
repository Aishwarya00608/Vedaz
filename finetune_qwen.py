import argparse
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from transformers import TrainingArguments
from trl import SFTTrainer


# ---------------------------------------------------------------------------
# 1. Robust loader for the messy multi-JSON-object file
# ---------------------------------------------------------------------------
def load_conversations(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        content = f.read()

    decoder = json.JSONDecoder()
    idx, n = 0, len(content)
    conversations = []
    while idx < n:
        while idx < n and content[idx] in " \t\n\r,":
            idx += 1
        if idx >= n:
            break
        obj, end = decoder.raw_decode(content, idx)
        if "messages" in obj and len(obj["messages"]) >= 2:
            conversations.append(obj)
        idx = end

    print(f"Loaded {len(conversations)} conversations from {path}")
    return conversations


# ---------------------------------------------------------------------------
# 2. Convert to a HF Dataset of {"messages": [...]}, ready for SFTTrainer's
#    built-in chat-template formatting.
# ---------------------------------------------------------------------------
def build_dataset(conversations: list[dict]) -> Dataset:
    rows = [{"messages": c["messages"]} for c in conversations]
    return Dataset.from_list(rows)


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Or Qwen/Qwen2.5-1.5B-Instruct for a lighter run, or a Qwen3 checkpoint.",
    )
    parser.add_argument("--output_dir", type=str, default="./qwen-astrology-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--use_4bit", action="store_true", default=False)
    parser.add_argument("--merge_after_training", action="store_true")
    args = parser.parse_args()

    # -- Load + split data -----------------------------------------------
    conversations = load_conversations(args.data_path)
    dataset = build_dataset(conversations)
    split = dataset.train_test_split(test_size=args.val_split, seed=42)
    train_ds, eval_ds = split["train"], split["test"]

    # -- Tokenizer ----------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token    # -- Model (CPU friendly) --------------------------------------------
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -- Training args --------------------------------------------------
    sft_config = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        evaluation_strategy="steps",
        eval_steps=20,
        save_strategy="epoch",
        bf16=False,
        report_to="none",
        gradient_checkpointing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_len,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir}")

    # -- Optional: merge LoRA weights into the base model for easy vLLM serving
    if args.merge_after_training:
        print("Merging LoRA weights into base model...")
        merged = model.merge_and_unload()
        merged_dir = args.output_dir + "-merged"
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Merged model saved to {merged_dir} (use this path directly with vLLM)")


if __name__ == "__main__":
    main()



