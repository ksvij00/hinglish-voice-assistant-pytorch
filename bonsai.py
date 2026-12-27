"""Run Bonsai-2:2b locally with PyTorch.

The official ``prism-ml/Ternary-Bonsai-2-2B-mlx-2bit`` pack stores the language
weights as rotated 2-bit ternary values. This module unpacks them into a
Qwen3.5 PyTorch model and applies the matching Hadamard rotation to activations,
so no external server or MLX runtime is needed.

Packing layout follows the Apache-2.0 reference loaders:
https://huggingface.co/marcosremar2/bonsai2-2b-ptbr-npc/blob/main/code/bonsai2_model.py
https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-mlx-2bit/tree/main/runtime
"""
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_CHAT_MODEL = "ternary-bonsai-2-2b-mlx-2bit"
DEFAULT_REPO = "prism-ml/Ternary-Bonsai-2-2B-mlx-2bit"
HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"

GROUP, BLOCK = 128, 512
SHIFTED_NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight",
                 "model.norm.weight", ".q_norm.weight", ".k_norm.weight")


def sylvester(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n**0.5


def rotate(x, signs, hadamard):
    shape = x.shape
    y = x.to(torch.float32) * signs
    y = (y.reshape(*shape[:-1], -1, BLOCK) @ hadamard).reshape(shape)
    return y.to(x.dtype)


def unrotate(x, signs, hadamard):
    shape = x.shape
    y = (x.to(torch.float32).reshape(*shape[:-1], -1, BLOCK) @ hadamard).reshape(shape)
    return y * signs


def unpack_codes(words):
    lanes = (words[..., None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    return lanes.reshape(words.shape[0], -1).astype(np.int8)


def ternary_values(words, scales, biases):
    codes = unpack_codes(words)
    if (codes == 3).any():
        raise ValueError("code 3 outside the ternary grid")
    if not np.array_equal(biases, -scales):
        raise ValueError("bias is not minus scale")
    rows = codes.shape[0]
    values = (codes.astype(np.float32) - 1).reshape(rows, -1, GROUP) * scales.astype(np.float32)[..., None]
    return values.reshape(rows, -1)


class RotatedTernary(nn.Module):
    """A packed ternary linear layer with its folded Hadamard rotation."""

    def __init__(self, weight, signs, hadamard):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("signs", signs, persistent=False)
        self.register_buffer("hadamard", hadamard, persistent=False)

    def forward(self, x):
        x = rotate(x, self.signs, self.hadamard)
        out = F.linear(x.to(self.weight.dtype), self.weight)
        return out.to(x.dtype)


def module_at(model, path):
    parent = model
    parts = path.split(".")
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def pick_device(requested="auto"):
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def pick_dtype(device, requested="auto"):
    requested = (requested or "auto").lower()
    if requested != "auto":
        return getattr(torch, requested)
    if device.startswith("cuda"):
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.bfloat16


def resolve_model_dir(name=None):
    """Finds the local Bonsai pack, falling back to the default download folder."""
    name = (name or DEFAULT_CHAT_MODEL).strip()
    p = Path(name).expanduser()
    candidates = [p]
    if not p.is_absolute():
        candidates += [HERE / p, MODELS / p]
    for candidate in candidates:
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate.resolve()
    fallback = MODELS / DEFAULT_CHAT_MODEL
    if (fallback / "config.json").is_file() and (fallback / "model.safetensors").is_file():
        logging.getLogger(__name__).warning("Chat model %r not found; using %s", name, fallback)
        return fallback
    raise FileNotFoundError(
        f"Chat model not found at {fallback}. Run Setup.bat, or download "
        f"{DEFAULT_REPO} into {fallback}."
    )


def download_model(target_dir=None):
    """Downloads the Bonsai-2:2b pack (about 1.2 GB) for offline use."""
    from huggingface_hub import snapshot_download
    target = Path(target_dir or (MODELS / DEFAULT_CHAT_MODEL))
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=DEFAULT_REPO, local_dir=str(target))
    return target


def presence_penalty(penalty=1.5, window=64):
    """Logits processor that discourages recently used tokens (Bonsai's recommended sampler)."""
    from transformers.generation.logits_process import LogitsProcessor

    class WindowPresencePenalty(LogitsProcessor):
        def __init__(self):
            self.penalty = penalty
            self.window = window

        def __call__(self, input_ids, scores):
            for row in range(input_ids.shape[0]):
                for token in set(input_ids[row, -self.window:].tolist()):
                    scores[row, token] = scores[row, token] - self.penalty
            return scores

    return WindowPresencePenalty()


def stop_when(event):
    """Stopping criterion that ends generation when a threading.Event is set."""
    from transformers.generation.stopping_criteria import StoppingCriteria

    class StopOnEvent(StoppingCriteria):
        def __init__(self):
            self.event = event

        def __call__(self, input_ids, scores, **kwargs):
            return self.event.is_set()

    return StopOnEvent()


def load(model_dir=None, device="auto", dtype="auto"):
    """Loads the ternary pack into a PyTorch Qwen3.5 model. Returns (model, tokenizer)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    pack_dir = resolve_model_dir(model_dir)
    pack_config = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
    if pack_config.get("model_type") not in ("prism_hadamard_qwen35", "prism_hadamard_qwen3_5") and "text_config" not in pack_config:
        raise ValueError(f"{pack_dir} is not a Bonsai MLX ternary pack")

    device = pick_device(device)
    dtype = pick_dtype(device, dtype)
    config = Qwen3_5TextConfig(**pack_config["text_config"])
    with torch.device(device):
        try:
            model = AutoModelForCausalLM.from_config(config, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)

    hadamard = sylvester(BLOCK).to(device=device, dtype=torch.float32)
    store = safe_open(str(pack_dir / "model.safetensors"), "np")
    prefix = "language_model."
    packed = {}
    loaded = set()

    for record in pack_config.get("modules", []):
        path = record["path"]
        key = prefix + path
        words, scales, biases = (store.get_tensor(f"{key}.{s}") for s in ("weight", "scales", "biases"))
        signs = torch.from_numpy(store.get_tensor(f"{key}.signs")).to(device=device, dtype=torch.float32)
        values = torch.from_numpy(ternary_values(words, scales, biases))
        parent, name = module_at(model, path)
        if record.get("embedding"):
            # Embedding rows are stored in the inverse-rotated basis; lm_head is tied
            # to this weight and therefore gets the matching forward rotation for free.
            weight = unrotate(values.to(device), signs, hadamard)
            getattr(parent, name).weight = nn.Parameter(weight, requires_grad=False)
        else:
            target = getattr(parent, name)
            if target.weight.shape != values.shape:
                raise ValueError(f"shape mismatch at {path}: {tuple(values.shape)} != {tuple(target.weight.shape)}")
            weight = values.to(device=device, dtype=dtype)
            setattr(parent, name, RotatedTernary(weight, signs, hadamard))
        packed[path] = record
        loaded.add(f"{path}.weight")

    for key in store.keys():
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        module_path, _, _ = name.rpartition(".")
        if module_path in packed:
            continue
        value = torch.from_numpy(store.get_tensor(key).astype(np.float32))
        if name.endswith(SHIFTED_NORMS):
            value = value - 1.0
        if name.endswith("conv1d.weight"):
            value = value.movedim(2, 1)
        parent, attr = module_at(model, name)
        target = getattr(parent, attr)
        if target.shape != value.shape:
            raise ValueError(f"shape mismatch at {name}: {tuple(value.shape)} != {tuple(target.shape)}")
        value = value.to(device=device, dtype=torch.float32)
        if isinstance(target, nn.Parameter):
            setattr(parent, attr, nn.Parameter(value, requires_grad=False))
        else:
            parent.register_buffer(attr, value)
        loaded.add(name)

    model.tie_weights()
    params = dict(model.named_parameters())
    loaded_ids = {id(params[n]) for n in loaded if n in params}
    missing = [n for n, p in params.items() if id(p) not in loaded_ids]
    if missing:
        raise ValueError(f"parameters left at random init: {missing[:8]}")

    model.requires_grad_(False)
    generation = model.generation_config
    if generation is not None:
        generation.eos_token_id = [248046, 248044]
        generation.pad_token_id = 248044
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(pack_dir), local_files_only=True)
    return model, tokenizer
