#!/usr/bin/env python3
"""Smart Mixed-Precision 4-Bit (W4A16 Marlin) Quantization Recipe for 4x NVIDIA A100 / RTX PRO 6000.

Mirrors the exact verified MLX mixed-precision policy on CUDA/vLLM:
  - Quantize ONLY routed MoE expert FFNs (`*.experts.*`, ~88% of parameters) to W4A16 (INT4, group_size=64)
  - Keep ALL sensitive layers in BF16:
      * `self_attn` (Q/K/V/O — also where our LoRA adapters attach!)
      * `router` (MoE top-k expert gating)
      * shared dense `mlp`
      * `embed_tokens` / `lm_head` (exact restricted L0 legal-option readout!)
      * vision tower (if present)

Run ONCE on your A100 Linux box (~10-15 min):
  pip install llmcompressor transformers torch accelerate
  python scripts/quantize_a100_smart4bit.py \
      --model google/gemma-4-26B-A4B-it \
      --out ./models/gemma-4-26B-A4B-it-smart-w4a16
"""

from __future__ import annotations

import argparse
from pathlib import Path


# Keep every non-expert layer in full BF16 so A0 fast-pass L0 calibration stays intact
IGNORE_PATTERNS: list[str] = [
    "re:.*self_attn.*",
    "re:.*router.*",
    "re:.*\\.mlp\\..*",
    "re:.*embed_tokens.*",
    "re:.*lm_head.*",
    "re:.*vision.*",
    "re:.*multi_modal_projector.*",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize Gemma 4 26B-A4B MoE experts to W4A16 Marlin for vLLM")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it", help="HF model id or local BF16 path")
    parser.add_argument("--out", default="./models/gemma-4-26B-A4B-it-smart-w4a16", help="Output directory")
    parser.add_argument("--group-size", type=int, default=64, help="Weight quantization group size (default: 64)")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationScheme,
        QuantizationStrategy,
        QuantizationType,
    )
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    print(f"Loading {args.model} in bfloat16...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    recipe = QuantizationModifier(
        ignore=IGNORE_PATTERNS,
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(
                    num_bits=4,
                    type=QuantizationType.INT,
                    symmetric=True,
                    strategy=QuantizationStrategy.GROUP,
                    group_size=args.group_size,
                ),
            )
        },
    )
    print(f"Applying W4A16 Marlin quantization to MoE experts only (ignoring {len(IGNORE_PATTERNS)} sensitive patterns)...", flush=True)
    oneshot(model=model, recipe=recipe)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), save_compressed=True)
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved smart mixed-precision W4A16 model to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
