"""Step 6: QLoRA SFT of Qwen3.5-9B on the author's posts.

Usage: python scripts/train.py output/data output
Writes checkpoints to <output>/checkpoints/epoch-N, the best adapter to <output>/adapter,
and the loss curve to <output>/logs/train_log.jsonl.
"""
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_base import load

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MAX_LEN = 1024
SEED = 1337

# Hyperparameters (plan values unless noted in the report)
LORA = dict(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
import os

# Defaults = original plan (effective batch 16, 3 epochs). Run 2 overrides via env vars.
EPOCHS = int(os.environ.get("EPOCHS", 3))
LR = 2e-4
PER_DEVICE_BS = 1          # plan: effective batch 16; reduce bs / raise accumulation on OOM
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", 16))   # effective batch = 1 * GRAD_ACCUM
PATIENCE = int(os.environ.get("PATIENCE", 1))

model, tok = load()
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(**LORA))
model.print_trainable_parameters()


def encode(example):
    """Tokenize one chat pair; loss only on the assistant reply (prompt tokens masked)."""
    user, assistant = example["messages"][0]["content"], example["messages"][1]["content"]
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    full = prompt + assistant + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    f_ids = tok(full, add_special_tokens=False).input_ids[:MAX_LEN]
    labels = ([-100] * len(p_ids) + f_ids[len(p_ids):])[:MAX_LEN]
    return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}


raw = load_dataset("json", data_files={"train": str(DATA / "train.jsonl"), "validation": str(DATA / "val.jsonl")})
train_ds = raw["train"].map(encode, remove_columns=raw["train"].column_names)
val_ds = raw["validation"].map(encode, remove_columns=raw["validation"].column_names)
print("train", len(train_ds), "val", len(val_ds), flush=True)


class JsonLogger(TrainerCallback):
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kw):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": state.global_step, "epoch": state.epoch, **(logs or {})}) + "\n")


args = TrainingArguments(
    output_dir=str(OUT / "checkpoints"),
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=0.03,  # float < 1 is a ratio in transformers 5.x (warmup_ratio was removed)
    per_device_train_batch_size=PER_DEVICE_BS,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    gradient_checkpointing=False,  # already enabled via prepare_model_for_kbit_training
    bf16=True,
    logging_strategy="steps",
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=None,         # keep every epoch checkpoint
    load_best_model_at_end=False,
    metric_for_best_model="eval_loss",  # needed by EarlyStoppingCallback
    greater_is_better=False,  # reloading the adapter crashes on this setup; pick best epoch from logs
    seed=SEED,
    data_seed=SEED,
    report_to=[],
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
    callbacks=[JsonLogger(OUT / "logs" / "train_log.jsonl"),
               EarlyStoppingCallback(early_stopping_patience=PATIENCE)],  # stop once val loss stops improving
)
trainer.train()

(OUT / "logs" / "best.json").write_text(json.dumps({
    "best_metric_eval_loss": trainer.state.best_metric,
    "history": trainer.state.log_history,
}, indent=1), encoding="utf-8")

# Copy the best epoch's adapter (lowest eval_loss) to adapter/; the Trainer's own reload is disabled.
evals = [h for h in trainer.state.log_history if "eval_loss" in h]
best_epoch = min(evals, key=lambda h: h["eval_loss"])["epoch"]
import shutil
per_epoch_steps = trainer.state.max_steps // EPOCHS
best_ckpt = OUT / "checkpoints" / f"checkpoint-{int(round(best_epoch)) * per_epoch_steps}"
(OUT / "adapter").mkdir(parents=True, exist_ok=True)
for f in ["adapter_config.json", "adapter_model.safetensors", "README.md"]:
    shutil.copy(best_ckpt / f, OUT / "adapter" / f)
print("best epoch", best_epoch, "copied from", best_ckpt, flush=True)
print("adapter saved to", OUT / "adapter", flush=True)
