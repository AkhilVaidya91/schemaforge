"""Load Qwen3.5-0.8B (text model only) on CPU: dtype, optional int8 dynamic quantization, threads."""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass

import torch

DEFAULT_MODEL = os.environ.get("SCHEMAFORGE_MODEL", "Qwen/Qwen3.5-0.8B")


@dataclass
class LoadedModel:
    model: torch.nn.Module  # Qwen3_5ForCausalLM
    tokenizer: object
    model_id: str
    dtype: str
    int8: bool
    threads: int

    @property
    def body(self):
        return self.model.model

    @property
    def head_weight(self) -> torch.Tensor:
        return self.model.lm_head.weight


def _quiet():
    warnings.filterwarnings("ignore")
    for name in ("transformers", "torch.distributed", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as tl

        tl.set_verbosity_error()
        tl.disable_progress_bar()
    except Exception:
        pass


def download(model_id: str = DEFAULT_MODEL) -> str:
    from huggingface_hub import snapshot_download

    # only what the text model and tokenizer need (the checkpoint also has a vision tower config)
    return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "merges.txt", "vocab.json"])


def set_threads(threads: int | None) -> int:
    if threads:
        torch.set_num_threads(int(threads))
    return torch.get_num_threads()


def load_model(model_id: str = DEFAULT_MODEL, dtype: str = "fp32", int8: bool = False, threads: int | None = None) -> LoadedModel:
    _quiet()
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    n = set_threads(threads)
    td = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = Qwen3_5ForCausalLM.from_pretrained(model_id, dtype=td)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if int8:
        try:
            from torch.ao.quantization import quantize_dynamic
        except ImportError:  # pragma: no cover
            from torch.quantization import quantize_dynamic
        if td != torch.float32:
            raise ValueError("int8 dynamic quantization needs fp32 weights")
        # quantize the transformer body; the (tied) output layer stays fp32 so sparse scoring can index it
        model.model = quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8)
    return LoadedModel(model=model, tokenizer=tok, model_id=model_id, dtype=dtype, int8=int8, threads=n)
