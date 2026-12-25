"""
Forge: LoRA and DoRA fine-tuning from scratch, on a frozen Glassbox transformer,
with adapter save/load and hot-swap, and perplexity evaluation. A layer of its own,
QuantizedLoRALinear, trains LoRA over an int8 base that takes about 4x less memory.
apply_lora doesn't use it.

Every forward and backward pass is hand-written, and the adapters' gradients are
checked against numerical ones. Only the tiny adapters train: the tests check that
the base weights never change.

Forge is self-contained: the transformer it fine-tunes lives in
forge.backbone, so there's nothing else to install (NumPy only).

Quick start:

    from forge.backbone.model import GPT
    from forge import apply_lora, lora_params_and_grads, count_params

    base = GPT(vocab_size=V, d_model=64, n_heads=4, n_layers=2, block_size=32)
    apply_lora(base, rank=4, alpha=8.0)      # freeze base, attach adapters
    # ... train with optimizer.step(lora_params_and_grads(base)) ...

Modern building blocks:
    from forge import DoRALinear, QuantizedLoRALinear
    from forge import save_adapters, load_adapters, perplexity
"""

from .lora import LoRALinear
from .dora import DoRALinear
from .quant import (QuantizedLoRALinear, quantize_int8, dequantize_int8,
                    quantization_error)
from .adapt import (LoRAHead, DoRAHead, apply_lora, lora_params_and_grads, count_params)
from .adapters import (save_adapters, load_adapters, adapter_nbytes, perplexity)

__version__ = "0.3.0"

__all__ = [
    "LoRALinear", "DoRALinear",
    "QuantizedLoRALinear", "quantize_int8", "dequantize_int8", "quantization_error",
    "LoRAHead", "DoRAHead", "apply_lora", "lora_params_and_grads", "count_params",
    "save_adapters", "load_adapters", "adapter_nbytes", "perplexity",
]
