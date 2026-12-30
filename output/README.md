# Qwen3.5-9B LoRA on my X posts

## Model
- Base: `Qwen/Qwen3.5-9B` (official repo, found via Hub search; architecture `Qwen3_5ForConditionalGeneration`, loaded as the text-only `Qwen3_5ForCausalLM`).
- Adapter: `output/adapter/` (LoRA r=16, alpha=32, dropout 0.05, targets q/k/v/o/gate/up/down_proj; 29.1M trainable params).

## Library versions
- Python 3.12.4 (venv at `~/venvs/qwen-lora`, outside the repo)
- torch 2.11.0+cu128, CUDA 12.8
- transformers 5.27.1, peft 0.22.0, trl 1.21.0 (installed, not used; see deviations), datasets 5.2.0, bitsandbytes 0.51.0, accelerate 1.16.0

## Data
- Source: `account_analytics_content_2026-04-01_2026-12-29.csv` (X analytics export, "Post text" column). Not a `tweets.js` archive.
- Raw posts: 101. Retweets: 0. Replies (leading @): 2 dropped. URLs removed from text: 6. @mentions removed: 11. Empty after cleaning: 1 dropped. Near-duplicates: 0.
- Clean posts: 98 (`data/clean_posts.jsonl`). Full counts in `data/filter_report.md`.
- Sensitive-pattern scan (email, phone, street address, API key, password): no hits.
- Split: 88 train / 10 val, seed 1337 (`data/train.jsonl`, `data/val.jsonl`). No id or text overlap between splits (checked).
- Token length (chat template, Qwen tokenizer): min 25, p10 29, median 48, p90 95, max 109, mean 55.5.
- User prompts: one-sentence topic descriptions written by the base model (4-bit) from each post (`data/prompts.json`). The post is the assistant reply.

## Hyperparameters
- QLoRA: 4-bit NF4, double quant, bf16 compute.
- LoRA: r=16, alpha=32, dropout 0.05 (targets above).
- Optimizer: AdamW (transformers default), lr 2e-4, cosine schedule, warmup 3% (1 step).
- Batch: 1 per device x 16 gradient accumulation = effective 16. Max length 1024 (longest example is 109 tokens).
- Gradient checkpointing on. Seed 1337.
- Epochs: 3 (18 optimizer steps). Eval and save every epoch.

## Training result
| Epoch | Val loss |
|---|---|
| 1 | 2.832 |
| 2 | 2.744 |
| 3 | 2.724 (best) |

- Best epoch: 3 (last one). Val loss was still falling, so no early stop triggered.
- Best adapter = `checkpoint-18` (copied to `adapter/`). Epoch checkpoints: `checkpoints/checkpoint-6`, `checkpoint-12`, `checkpoint-18`.
- Loss log: `logs/train_log.jsonl`; stdout: `logs/train_stdout.log`.
- Val set is only 10 examples, so these numbers are noisy.

## Deviations from the plan
1. **GPU memory (8 GB RTX 3070).** The 248k-token vocabulary makes `embed_tokens` and `lm_head` about 2 GB each in bf16. With those on the GPU, training ran out of memory. Current setup: transformer layers (4-bit) on GPU. The embedding lookup and the lm_head matmul run on CPU (fp32, custom autograd function, frozen weights). GPU use is about 4.8 GB, but CPU load is high during training (~5 cores) because of the lm_head matmul. Training took about 14 minutes.
2. **lm_head is run in fp32 on CPU**, not 4-bit. bitsandbytes is skipped for lm_head by default, and a bf16 lm_head on GPU caused OOM in backward.
3. **trl not used.** Training uses the transformers `Trainer` with my own prompt-masked chat encoding (loss only on the reply). The custom 4-bit/CPU-head setup did not fit `SFTTrainer`.
4. **Warmup** set as `warmup_steps=0.03` (ratio). In transformers 5.x `warmup_ratio` was removed. With 18 steps this is 1 warmup step.
5. **Best-model reload failed.** `load_best_model_at_end` crashed on reloading the adapter (meta tensors with the CPU embedding/head). The best epoch was picked from the logged val losses (epoch 3), and its adapter was copied by hand. Training stopped on its own after 3 epochs.
6. **Eval prompts: 10, not 20.** The val split has only 10 examples, so I could not take 20 held-out prompts without reusing train prompts. All 10 val prompts are used.
7. **Eval adapter loading.** `PeftModel.from_pretrained` fails on this setup, so `evaluate.py` builds the same LoRA config and loads the saved weights by hand. Base and adapter outputs come from the same model (`disable_adapter()` for base).
8. **MTP tensors added back to the merged model.** Qwen3.5 has a multi-token-prediction head (15 `mtp.*` tensors). transformers' `Qwen3_5ForCausalLM` drops them on save. LM Studio's llama.cpp then tries speculative decoding with MTP and fails with `GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj")`. `scripts/merge_adapter.py` now copies those tensors unchanged from the base checkpoint (`--add-mtp`). Verified: GGUF has 4 `nextn` tensors, and `llama-cli --spec-type draft-mtp` runs.

## Evaluation
- `eval.md`: side-by-side table (10 val prompts, base vs base+adapter, temperature 0.8, top_p 0.9, seed 1337). Not scored.
- Memorization check (character similarity >80% to any training post): no flags.

## Loading the adapter with PEFT
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-9B", dtype=torch.bfloat16, device_map="auto")  # bf16 needs ~18 GB; use 4-bit to fit 8 GB
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
model = PeftModel.from_pretrained(base, "output/adapter")
```
Note: `PeftModel.from_pretrained` failed on my 4-bit/CPU-offload setup. The plain bf16 example above is untested here. For this 8 GB card, use `scripts/load_base.py` and load the adapter weights by hand as in `scripts/evaluate.py`.

## Files
- `scripts/`: `prepare_data.py`, `scan_sensitive.py`, `make_prompts.py`, `split_data.py`, `load_base.py`, `train.py`, `evaluate.py`.
- Pipeline order: `scan_sensitive.py` -> `prepare_data.py` -> `make_prompts.py` -> `split_data.py` -> `train.py` -> `evaluate.py`.

## Recreate the GGUF

Pinned versions: llama.cpp `533fce6` (2026-12-29, cloned with `git clone --depth 1 https://github.com/ggml-org/llama.cpp`). Other versions as listed above.

```bash
# 1. data (from the CSV in the repo root)
python scripts/scan_sensitive.py account_analytics_content_2026-04-01_2026-12-29.csv
python scripts/prepare_data.py account_analytics_content_2026-04-01_2026-12-29.csv output/data
python scripts/make_prompts.py output/data/clean_posts.jsonl output/data/prompts.json   # local 4-bit model
python scripts/split_data.py output/data

# 2. train (about 14 min on RTX 3070). Writes checkpoints/; copy the best epoch to adapter/ by hand
#    (checkpoint-18 = epoch 3, see "Training result")
python scripts/train.py output/data output
cp output/checkpoints/checkpoint-18/{adapter_config.json,adapter_model.safetensors} output/adapter/   # adapter weights are not in git

# 3. eval
python scripts/evaluate.py output/data output

# 4. merge + MTP tensors, full bf16 model (~18 GB, CPU, ~20 GB RAM)
python scripts/merge_adapter.py output/adapter output/merged

# 5. GGUF (needs llama.cpp at 533fce6; convert script lives in conversion/ and gguf-py/)
PYTHONPATH=$LLAMA_CPP python $LLAMA_CPP/convert_hf_to_gguf.py output/merged --outtype f16 --outfile output/qwen35-9b-lora-f16.gguf
$LLAMA_CPP/build/bin/llama-quantize output/qwen35-9b-lora-f16.gguf output/qwen35-9b-lora-Q4_K_M.gguf Q4_K_M
```

Not committed: `checkpoints/` (includes 233 MB optimizer state each), `merged/`, `*.gguf`, and `adapter/adapter_model.safetensors` (116 MB, over GitHub's 100 MB file limit). Regenerate the adapter with step 2; the adapter weights from the run are not bit-identical to the one used here unless you keep `checkpoint-18` locally.
