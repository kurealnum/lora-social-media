"""Shared loader: Qwen3.5-9B text model, 4-bit NF4 + double quant, bf16 compute.

Fits an 8 GB GPU (RTX 3070). The model has a 248k-token vocabulary, so the two
[248320 x 4096] matrices (embed_tokens and lm_head, about 2 GB each in bf16) are
kept on the CPU; only the transformer layers (4-bit) live on the GPU:
- embedding: lookup on CPU, activations moved to the GPU;
- lm_head: matmul on CPU in fp32, with a custom autograd function so gradients
  still flow back to the GPU. (Keeping lm_head on the GPU as bf16 and letting
  bitsandbytes dequantize it for backward needs 1.9 GB temporary; OOM on 8 GB.)
Both are frozen. Deviations from plain QLoRA are recorded in output/README.md.
"""
import json

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3.5-9B"
EMBED_KEY = "model.language_model.embed_tokens.weight"  # checkpoint names
HEAD_KEY = "lm_head.weight"
DEVICE = "cuda:0"


class _CPULinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_cpu):
        ctx.weight_cpu = weight_cpu
        ctx.dtype = x.dtype
        out = x.detach().to("cpu", torch.float32) @ weight_cpu.T
        return out.to(DEVICE, ctx.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        gx = grad_out.to("cpu", torch.float32) @ ctx.weight_cpu
        return gx.to(DEVICE, ctx.dtype), None


class CPUEmbedding(nn.Module):
    """Embedding lookup on CPU; output moved to the GPU."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        # Plain attribute, not a buffer: model.to(cuda) must not move the table.
        self._cpu_weight = weight
        self.num_embeddings, self.embedding_dim = weight.shape

    @property
    def weight(self):
        return self._cpu_weight

    def forward(self, input_ids):
        out = torch.nn.functional.embedding(input_ids.cpu(), self._cpu_weight)
        return out.to(DEVICE, non_blocking=True)


class CPULMHead(nn.Module):
    """Frozen output projection computed on CPU in fp32."""

    def __init__(self, weight_bf16: torch.Tensor):
        super().__init__()
        self._cpu_weight = weight_bf16.to(torch.float32).contiguous()
        self.in_features = self._cpu_weight.shape[1]
        self.out_features = self._cpu_weight.shape[0]

    @property
    def weight(self):
        return self._cpu_weight

    def forward(self, x):
        return _CPULinearFn.apply(x, self._cpu_weight)


def _read_tensor(key: str) -> torch.Tensor:
    index = json.load(open(hf_hub_download(MODEL_ID, "model.safetensors.index.json")))
    path = hf_hub_download(MODEL_ID, index["weight_map"][key])
    with safe_open(path, framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(torch.bfloat16).contiguous()


def load():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["embed_tokens"],  # lm_head gets quantized here, then replaced below
        llm_int8_enable_fp32_cpu_offload=True,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"model.embed_tokens": "cpu", "": 0},
    )
    # The loader leaves these two as meta placeholders (offloaded); swap in real CPU tensors.
    model.model.embed_tokens = CPUEmbedding(_read_tensor(EMBED_KEY))
    model.lm_head = CPULMHead(_read_tensor(HEAD_KEY))
    torch.cuda.empty_cache()
    return model, tok
