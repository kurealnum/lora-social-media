"""Step 8 (on request): merge the LoRA adapter into the bf16 base and save a plain HF model.

Runs on CPU (no quantization) so the result is a normal full-precision checkpoint that
llama.cpp's convert_hf_to_gguf.py can read. Needs ~20 GB RAM.

Usage:
  python scripts/merge_adapter.py output/adapter output/merged
  python scripts/merge_adapter.py --add-mtp output/merged   # add MTP tensors to an existing merge

Why --add-mtp: transformers' Qwen3_5ForCausalLM drops the 15 `mtp.*` tensors (multi-token
prediction head) from the checkpoint. llama.cpp (and LM Studio) then fail to load the GGUF
with "MTP block missing nextn.eh_proj" when they try speculative decoding. The MTP weights
are copied unchanged from the base checkpoint into an extra shard.
"""
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

MODEL_ID = "Qwen/Qwen3.5-9B"


def add_mtp(out: Path):
    index_path = out / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    if any(k.startswith("mtp.") for k in index["weight_map"]):
        sys.exit("MTP tensors already present")
    base_index = json.loads(Path(hf_hub_download(MODEL_ID, "model.safetensors.index.json")).read_text())
    mtp_keys = [k for k in base_index["weight_map"] if k.startswith("mtp.")]
    tensors = {}
    for shard in sorted({base_index["weight_map"][k] for k in mtp_keys}):
        with safe_open(hf_hub_download(MODEL_ID, shard), framework="pt", device="cpu") as f:
            for k in mtp_keys:
                if base_index["weight_map"][k] == shard:
                    tensors[k] = f.get_tensor(k).contiguous()
    name = "model-mtp.safetensors"
    save_file(tensors, str(out / name), metadata={"format": "pt"})
    for k in mtp_keys:
        index["weight_map"][k] = name
    index_path.write_text(json.dumps(index, indent=2))
    print(f"added {len(tensors)} mtp tensors to {out / name}", flush=True)


if sys.argv[1] == "--add-mtp":
    add_mtp(Path(sys.argv[2]))
    sys.exit(0)

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ADAPTER = Path(sys.argv[1])
OUT = Path(sys.argv[2])

if OUT.exists() and any(OUT.iterdir()):
    sys.exit(f"{OUT} exists and is not empty; refusing to overwrite")
OUT.mkdir(parents=True, exist_ok=True)

base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map={"": "cpu"})
model = PeftModel.from_pretrained(base, str(ADAPTER))
merged = model.merge_and_unload()
merged.save_pretrained(str(OUT), safe_serialization=True, max_shard_size="5GB")
AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained(str(OUT))
add_mtp(OUT)
print("merged model saved to", OUT, flush=True)
