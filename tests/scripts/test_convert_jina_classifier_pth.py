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
"""Tests for `scripts/benchmarking/jina/convert_jina_classifier_pth.py`."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SCRIPT_PATH = (Path(__file__).resolve().parents[2] / "scripts" /
                "benchmarking" / "jina" / "convert_jina_classifier_pth.py")
_SPEC = importlib.util.spec_from_file_location("convert_jina_classifier_pth",
                                               _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
convert_state_dict = _MOD.convert_state_dict


def _base_encoder_sd() -> dict[str, torch.Tensor]:
    return {
        "encoder.embeddings.word_embeddings.weight": torch.randn(16, 8),
        "encoder.pooler.dense.weight": torch.randn(8, 8),
        "encoder.pooler.dense.bias": torch.randn(8),
    }


def test_convert_mlp_head_two_hidden_stages():
    sd = _base_encoder_sd()
    sd.update({
        "head.layers.0.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "head.layers.0.bias": torch.randn(8, dtype=torch.bfloat16),
        "head.layers.1.weight": torch.ones(8),
        "head.layers.1.bias": torch.zeros(8),
        "head.layers.4.weight": torch.randn(4, 8),
        "head.layers.4.bias": torch.randn(4),
        "head.layers.5.weight": torch.ones(4),
        "head.layers.5.bias": torch.zeros(4),
        "head.layers.8.weight": torch.randn(2, 4),
        "head.layers.8.bias": torch.randn(2),
    })

    out, hidden_dims, num_labels = convert_state_dict(sd)

    assert hidden_dims == [8, 4]
    assert num_labels == 2
    assert "embeddings.word_embeddings.weight" in out
    assert not any("pooler" in k for k in out)
    expected_head_keys = {
        "classifier_hidden.0.linear.weight",
        "classifier_hidden.0.linear.bias",
        "classifier_hidden.0.layer_norm.weight",
        "classifier_hidden.0.layer_norm.bias",
        "classifier_hidden.1.linear.weight",
        "classifier_hidden.1.linear.bias",
        "classifier_hidden.1.layer_norm.weight",
        "classifier_hidden.1.layer_norm.bias",
        "classifier.weight",
        "classifier.bias",
    }
    assert expected_head_keys.issubset(out.keys())
    # All classification head tensors must be promoted to float32.
    for key in expected_head_keys:
        assert out[key].dtype == torch.float32
    assert torch.equal(out["classifier_hidden.0.linear.weight"],
                       sd["head.layers.0.weight"].float())
    assert torch.equal(out["classifier.weight"], sd["head.layers.8.weight"])


@pytest.mark.parametrize("prefix", ["head.1", "head.layers.1"])
def test_convert_single_linear_head_layouts(prefix: str):
    sd = _base_encoder_sd()
    sd[f"{prefix}.weight"] = torch.randn(2, 8)
    sd[f"{prefix}.bias"] = torch.randn(2)

    out, hidden_dims, num_labels = convert_state_dict(sd)

    assert hidden_dims == []
    assert num_labels == 2
    assert torch.equal(out["classifier.weight"], sd[f"{prefix}.weight"])
    assert torch.equal(out["classifier.bias"], sd[f"{prefix}.bias"])


def test_convert_rejects_residual_head():
    sd = _base_encoder_sd()
    sd["head.residual_proj.weight"] = torch.randn(4, 8)
    with pytest.raises(ValueError, match="use_residual=False"):
        convert_state_dict(sd)


def test_convert_rejects_missing_head_or_unknown_key():
    with pytest.raises(ValueError, match="No classification head"):
        convert_state_dict(_base_encoder_sd())

    bad = _base_encoder_sd()
    bad["unexpected.param"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Unrecognized checkpoint tensor"):
        convert_state_dict(bad)
