#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Convert a PyTorch JinaClassifier `.pth` checkpoint into a HuggingFace
`JinaBertForSequenceClassification` directory for vLLM + `tpu-inference`.

Supports both head layouts produced by `JinaClassifier` (`MLPHead`):
  1. Single linear head (`head.1.{weight,bias}`): exports standard
     `classifier.{weight,bias}` without `cls_hidden_dims`.
  2. Multi-layer MLP head (`head.layers.{4i,4i+1}.{weight,bias}` for hidden
     `Linear -> LayerNorm -> ReLU -> Dropout` blocks and
     `head.layers.{4K}.{weight,bias}` for the final `Linear`): exports
     `classifier_hidden.{i}.{linear,layer_norm}.{weight,bias}` and
     `classifier.{weight,bias}`, setting `cls_hidden_dims` in `config.json`.

The resulting directory contains `config.json` (with `auto_map` removed so
vLLM loads natively without `--trust-remote-code`), `model.safetensors`, and
the tokenizer files from `--base-model`.

Example:
    python scripts/benchmarking/jina/convert_jina_classifier_pth.py \
        --checkpoint prompt_classify.pth \
        --output-dir ./jina-prompt-classifier-hf
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

_MLP_LAYER_RE = re.compile(r"^head\.layers\.(\d+)\.(weight|bias)$")


def convert_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[int], int]:
    """Remap `JinaClassifier` state dict keys to HF `JinaBertForSequenceClassification`.

    Returns `(tensors, cls_hidden_dims, num_labels)`.
    """
    out: dict[str, torch.Tensor] = {}
    mlp_by_idx: dict[int, dict[str, torch.Tensor]] = {}
    linear_head: dict[str, torch.Tensor] = {}

    for name, tensor in state_dict.items():
        if name.startswith("head.residual_proj."):
            raise ValueError(
                f"Unsupported residual head parameter {name!r}: "
                "JinaBertForSequenceClassification MLP head assumes "
                "use_residual=False.")
        if name.startswith("encoder.pooler.") or name.startswith("pooler."):
            continue
        if name.startswith("encoder."):
            out[name[len("encoder."):]] = tensor.detach().cpu().contiguous()
            continue
        if name in ("head.1.weight", "head.1.bias"):
            linear_head[name.split(".")[-1]] = (
                tensor.detach().cpu().float().contiguous())
            continue
        m = _MLP_LAYER_RE.match(name)
        if m:
            idx = int(m.group(1))
            kind = m.group(2)
            mlp_by_idx.setdefault(idx, {})[kind] = (
                tensor.detach().cpu().float().contiguous())
            continue
        raise ValueError(f"Unrecognized checkpoint tensor key: {name!r}")

    if mlp_by_idx and linear_head:
        raise ValueError(
            "Checkpoint contains both `head.1.*` and `head.layers.*` tensors.")

    if linear_head:
        if "weight" not in linear_head or "bias" not in linear_head:
            raise ValueError(
                f"Incomplete linear head tensors: {sorted(linear_head)}")
        out["classifier.weight"] = linear_head["weight"]
        out["classifier.bias"] = linear_head["bias"]
        return out, [], int(linear_head["bias"].shape[0])

    if not mlp_by_idx:
        raise ValueError(
            "No classification head tensors found (`head.1.*` or `head.layers.*`)."
        )

    # Single-linear MLPHead(hidden_dims=None): Sequential(Dropout(0), Linear(1))
    if sorted(mlp_by_idx) == [1]:
        final_lin = mlp_by_idx[1]
        if set(final_lin) != {"weight", "bias"}:
            raise ValueError(
                f"Incomplete linear head tensors at head.layers.1: "
                f"{sorted(final_lin)}")
        out["classifier.weight"] = final_lin["weight"]
        out["classifier.bias"] = final_lin["bias"]
        return out, [], int(final_lin["bias"].shape[0])

    # MLPHead layout: each hidden stage is [Linear(4i), LayerNorm(4i+1),
    # ReLU(4i+2), Dropout(4i+3)], followed by final Linear(4K).
    max_idx = max(mlp_by_idx)
    if max_idx == 0 or max_idx % 4 != 0:
        raise ValueError(
            f"Unexpected final MLP head index {max_idx}; expected positive "
            f"multiple of 4 (found indices {sorted(mlp_by_idx)}).")
    num_hidden = max_idx // 4
    cls_hidden_dims: list[int] = []
    for stage in range(num_hidden):
        lin_idx = 4 * stage
        ln_idx = 4 * stage + 1
        if lin_idx not in mlp_by_idx or ln_idx not in mlp_by_idx:
            raise ValueError(
                f"Missing MLP stage {stage} tensors (expected indices "
                f"{lin_idx} and {ln_idx}, got {sorted(mlp_by_idx)}).")
        lin = mlp_by_idx[lin_idx]
        ln = mlp_by_idx[ln_idx]
        if set(lin) != {"weight", "bias"} or set(ln) != {"weight", "bias"}:
            raise ValueError(
                f"Incomplete MLP stage {stage}: linear={sorted(lin)}, "
                f"layer_norm={sorted(ln)}")
        out[f"classifier_hidden.{stage}.linear.weight"] = lin["weight"]
        out[f"classifier_hidden.{stage}.linear.bias"] = lin["bias"]
        out[f"classifier_hidden.{stage}.layer_norm.weight"] = ln["weight"]
        out[f"classifier_hidden.{stage}.layer_norm.bias"] = ln["bias"]
        cls_hidden_dims.append(int(lin["bias"].shape[0]))

    final_lin = mlp_by_idx[max_idx]
    if set(final_lin) != {"weight", "bias"}:
        raise ValueError(
            f"Incomplete final MLP linear layer at index {max_idx}: "
            f"{sorted(final_lin)}")
    out["classifier.weight"] = final_lin["weight"]
    out["classifier.bias"] = final_lin["bias"]
    num_labels = int(final_lin["bias"].shape[0])
    return out, cls_hidden_dims, num_labels


def convert_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    base_model: str = "jinaai/jina-embeddings-v2-small-en",
    layer_norm_eps: float = 1e-5,
) -> dict[str, Any]:
    """Load `.pth` checkpoint safely and export a full HF directory."""
    from huggingface_hub import hf_hub_download

    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "model_dict" in raw:
        state_dict = raw["model_dict"]
        val_results = raw.get("val_results") or {}
        threshold = val_results.get("threshold")
    elif isinstance(raw, dict):
        state_dict = raw
        threshold = None
    else:
        raise ValueError(
            f"Expected dict checkpoint in {checkpoint_path}, got {type(raw)}")

    tensors, cls_hidden_dims, num_labels = convert_state_dict(state_dict)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_dir / "model.safetensors"))

    base_cfg_path = hf_hub_download(base_model, "config.json")
    config = json.loads(Path(base_cfg_path).read_text(encoding="utf-8"))
    # Strip auto_map so vLLM resolves JinaBertForSequenceClassification
    # natively without --trust-remote-code.
    config.pop("auto_map", None)
    config["architectures"] = ["JinaBertForSequenceClassification"]
    config["num_labels"] = num_labels
    if num_labels == 2:
        config["id2label"] = {"0": "benign", "1": "malicious"}
        config["label2id"] = {"benign": 0, "malicious": 1}
    if cls_hidden_dims:
        config["cls_hidden_dims"] = cls_hidden_dims
        config["classifier_layer_norm_eps"] = float(layer_norm_eps)
    else:
        config.pop("cls_hidden_dims", None)
        config.pop("classifier_layer_norm_eps", None)
    if threshold is not None:
        config["classifier_threshold"] = float(threshold)

    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for tok_file in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ):
        try:
            src = Path(hf_hub_download(base_model, tok_file))
            (output_dir / tok_file).write_bytes(src.read_bytes())
        except Exception:
            pass

    return {
        "output_dir": str(output_dir),
        "num_tensors": len(tensors),
        "cls_hidden_dims": cls_hidden_dims,
        "num_labels": num_labels,
        "threshold": float(threshold) if threshold is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert JinaClassifier .pth checkpoint to HF safetensors."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-model",
        type=str,
        default="jinaai/jina-embeddings-v2-small-en",
    )
    parser.add_argument("--layer-norm-eps", type=float, default=1e-5)
    args = parser.parse_args()

    summary = convert_checkpoint(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        base_model=args.base_model,
        layer_norm_eps=args.layer_norm_eps,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
