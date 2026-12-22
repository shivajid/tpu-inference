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
"""Device sequence classification (mean pool + linear head + activation) vs
vLLM's CPU classify pooler. Runs anywhere (CPU is fine)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh
from vllm.model_executor.layers.pooler.activations import PoolerClassify
from vllm.model_executor.layers.pooler.seqwise.heads import \
    ClassifierPoolerHead
from vllm.model_executor.layers.pooler.seqwise.methods import MeanPool
from vllm.model_executor.layers.pooler.seqwise.poolers import SequencePooler
from vllm.model_executor.layers.pooler.special import DispatchPooler
from vllm.pooling_params import PoolingParams
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

from tpu_inference.models.common.pooling import (DeviceSeqClassifier,
                                                 classify_from_seq_lens,
                                                 pool_on_host)

HIDDEN = 64
LABELS = 2


def _head(seed=1, num_labels=LABELS):
    rng = np.random.default_rng(seed)
    kernel = rng.standard_normal((HIDDEN, num_labels)).astype(np.float32) * 0.3
    bias = rng.standard_normal((num_labels, )).astype(np.float32)
    lin = torch.nn.Linear(HIDDEN, num_labels)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(kernel.T.copy()))
        lin.bias.copy_(torch.from_numpy(bias))
    return jnp.asarray(kernel), jnp.asarray(bias), lin


def _cpu_pooler(lin):
    head = ClassifierPoolerHead(classifier=lin,
                                head_dtype=torch.float32,
                                activation=PoolerClassify())
    return DispatchPooler({"classify": SequencePooler(MeanPool(), head)})


def _metadata(prompt_lens, use_activation=None, tasks=None):
    if not isinstance(use_activation, list):
        use_activation = [use_activation] * len(prompt_lens)
    tasks = tasks or ["classify"] * len(prompt_lens)
    params = [
        PoolingParams(task=t, use_activation=a)
        for t, a in zip(tasks, use_activation)
    ]
    return PoolingMetadata(
        prompt_lens=torch.from_numpy(np.array(prompt_lens, np.int32)),
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=params,
        pooling_states=[PoolingStates() for _ in prompt_lens])


def _step(lens, num_tokens, seed=0):
    rng = np.random.default_rng(seed)
    hidden = rng.standard_normal((num_tokens, HIDDEN)).astype(np.float32)
    hidden[sum(lens):] = np.nan  # Padding rows: unspecified contents.
    return jnp.asarray(hidden), np.array(lens, np.int32)


@pytest.fixture(scope="module")
def mesh():
    return Mesh(np.array(jax.devices()[:1]), ("x", ))


CASES = [([5], 16), ([1024], 1024), ([1000, 1000], 2048), ([7, 1, 30, 2], 64)]


@pytest.mark.parametrize("lens,num_tokens", CASES)
@pytest.mark.parametrize("use_activation", [None, True, False, "mixed"])
def test_device_classifier_matches_cpu_pooler(mesh, lens, num_tokens,
                                              use_activation):
    kernel, bias, lin = _head()
    act = ([i % 2 == 0 for i in range(len(lens))]
           if use_activation == "mixed" else use_activation)
    hidden, nst = _step(lens, num_tokens)
    want = pool_on_host(_cpu_pooler(lin), hidden, _metadata(lens, act), nst,
                        nst)
    clf = DeviceSeqClassifier.maybe_create(kernel, bias, mesh, 256)
    got = clf(hidden, _metadata(lens, act), nst)
    assert got is not None and len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == (LABELS, ) and g.dtype == torch.float32
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("lens,num_tokens", CASES)
def test_fused_outputs_match_standalone(mesh, lens, num_tokens):
    kernel, bias, lin = _head()
    hidden, nst = _step(lens, num_tokens)
    seq_lens = jnp.asarray(np.pad(nst, (0, 32 - len(nst))))
    aux = classify_from_seq_lens(hidden, seq_lens, kernel, bias, 32)
    assert aux[0].shape == (32, LABELS) and aux[1].shape == (32, LABELS)
    clf = DeviceSeqClassifier.maybe_create(kernel,
                                           bias,
                                           mesh,
                                           256,
                                           fused_max_reqs=32)
    want = clf(hidden, _metadata(lens, True), nst)
    got = clf(hidden, _metadata(lens, True), nst, aux_hidden_states=list(aux))
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=1e-6, atol=1e-6)

    # Sentinel aux tensors verify the fused path reads aux_hidden_states rather
    # than recomputing from `hidden`.
    sentinel_logits = jnp.full((32, LABELS), 11.25, dtype=jnp.float32)
    sentinel_probs = jnp.full((32, LABELS), 0.375, dtype=jnp.float32)
    got_probs = clf(hidden,
                    _metadata(lens, True),
                    nst,
                    aux_hidden_states=[sentinel_logits, sentinel_probs])
    got_logits = clf(hidden,
                     _metadata(lens, False),
                     nst,
                     aux_hidden_states=[sentinel_logits, sentinel_probs])
    for gp, gl in zip(got_probs, got_logits):
        torch.testing.assert_close(gp,
                                   torch.full((LABELS, ), 0.375),
                                   rtol=0,
                                   atol=0)
        torch.testing.assert_close(gl,
                                   torch.full((LABELS, ), 11.25),
                                   rtol=0,
                                   atol=0)


def test_declines_other_tasks_and_partial_prefill(mesh):
    kernel, bias, _ = _head()
    clf = DeviceSeqClassifier.maybe_create(kernel, bias, mesh, 256)
    hidden, nst = _step([5, 3], 16)
    assert clf(hidden, _metadata([5, 3], tasks=["embed", "classify"]),
               nst) is None
    # Partial prefill: scheduled tokens != prompt length.
    assert clf(hidden, _metadata([9, 3]), nst) is None


def test_calibrated_pooler_config_falls_back(mesh):
    kernel, bias, _ = _head()
    assert DeviceSeqClassifier.maybe_create(kernel,
                                            bias,
                                            mesh,
                                            256,
                                            calibrated=True) is None


def test_non_pooler_classify_activation_falls_back(mesh):
    """Multi-label or regression classify heads (non-PoolerClassify activation)
    must fall back to vLLM's CPU pooler."""
    from vllm.model_executor.layers.pooler.activations import PoolerIdentity

    kernel, bias, lin = _head()
    # Standard PoolerClassify is accepted.
    assert DeviceSeqClassifier.maybe_create(
        kernel, bias, mesh, 256, pooler=_cpu_pooler(lin)) is not None

    # Regression / identity activation must fall back to CPU pooler.
    head = ClassifierPoolerHead(classifier=lin,
                                head_dtype=torch.float32,
                                activation=PoolerIdentity())
    reg_pooler = DispatchPooler({"classify": SequencePooler(MeanPool(), head)})
    assert DeviceSeqClassifier.maybe_create(kernel,
                                            bias,
                                            mesh,
                                            256,
                                            pooler=reg_pooler) is None


@pytest.mark.parametrize("use_activation", [None, True, False, "mixed"])
def test_single_label_classifier_uses_sigmoid_matching_cpu_pooler(
        mesh, use_activation):
    """num_labels == 1 (cross-encoder/reranker) must apply sigmoid, not softmax."""
    kernel, bias, lin = _head(seed=7, num_labels=1)
    lens = [5, 11, 3]
    num_tokens = 32
    act = ([i % 2 == 0 for i in range(len(lens))]
           if use_activation == "mixed" else use_activation)
    hidden, nst = _step(lens, num_tokens, seed=9)
    meta = _metadata(lens, act)
    want = pool_on_host(_cpu_pooler(lin), hidden, meta, nst, nst)

    # Standalone device path.
    clf = DeviceSeqClassifier.maybe_create(kernel,
                                           bias,
                                           mesh,
                                           256,
                                           fused_max_reqs=16)
    got = clf(hidden, meta, nst)
    assert got is not None and len(got) == len(want)
    for idx, (g, w) in enumerate(zip(got, want)):
        assert g.shape == (1, ) and g.dtype == torch.float32
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)
        is_act = (act[idx] if isinstance(act, list) else act)
        if is_act is True:
            # Softmax on a single logit would trivially return 1.0.
            assert 0.0 < float(g.item()) < 1.0

    # Fused path must match standalone and CPU reference.
    seq_lens = jnp.asarray(np.pad(nst, (0, 16 - len(nst))))
    aux = list(classify_from_seq_lens(hidden, seq_lens, kernel, bias, 16))
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux)
    assert got_fused is not None and len(got_fused) == len(want)
    for g, w in zip(got_fused, want):
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)


def _mlp_head(seed=11, hidden_dims=(HIDDEN, 32), num_labels=LABELS, eps=1e-5):
    rng = np.random.default_rng(seed)
    jax_hidden = []
    torch_modules = []
    prev_dim = HIDDEN
    for hdim in hidden_dims:
        k = rng.standard_normal((prev_dim, hdim)).astype(np.float32) * 0.25
        b = rng.standard_normal((hdim, )).astype(np.float32) * 0.1
        lw = (1.0 + rng.standard_normal((hdim, )).astype(np.float32) * 0.1)
        lb = rng.standard_normal((hdim, )).astype(np.float32) * 0.1
        lin = torch.nn.Linear(prev_dim, hdim)
        ln = torch.nn.LayerNorm(hdim, eps=eps)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(k.T.copy()))
            lin.bias.copy_(torch.from_numpy(b))
            ln.weight.copy_(torch.from_numpy(lw))
            ln.bias.copy_(torch.from_numpy(lb))
        torch_modules.extend([lin, ln, torch.nn.ReLU()])
        jax_hidden.append((jnp.asarray(k), jnp.asarray(b), jnp.asarray(lw),
                           jnp.asarray(lb)))
        prev_dim = hdim
    out_k = rng.standard_normal((prev_dim, num_labels)).astype(np.float32) * 0.3
    out_b = rng.standard_normal((num_labels, )).astype(np.float32) * 0.2
    out_lin = torch.nn.Linear(prev_dim, num_labels)
    with torch.no_grad():
        out_lin.weight.copy_(torch.from_numpy(out_k.T.copy()))
        out_lin.bias.copy_(torch.from_numpy(out_b))
    torch_modules.append(out_lin)
    seq = torch.nn.Sequential(*torch_modules).eval()
    return (jnp.asarray(out_k), jnp.asarray(out_b), tuple(jax_hidden), seq)


@pytest.mark.parametrize("lens,num_tokens", CASES)
@pytest.mark.parametrize("use_activation", [True, False, "mixed"])
def test_mlp_device_classifier_matches_cpu_pooler(mesh, lens, num_tokens,
                                                  use_activation):
    """3-layer MLP (Linear -> LayerNorm -> ReLU x2 -> Linear) matches PyTorch
    Sequential classifier for both standalone and fused device paths."""
    eps = 1e-5
    kernel, bias, hidden_layers, torch_mlp = _mlp_head(eps=eps)
    act = ([i % 2 == 0 for i in range(len(lens))]
           if use_activation == "mixed" else use_activation)
    hidden, nst = _step(lens, num_tokens, seed=21)
    meta = _metadata(lens, act)
    want = pool_on_host(_cpu_pooler(torch_mlp), hidden, meta, nst, nst)

    clf = DeviceSeqClassifier.maybe_create(kernel,
                                           bias,
                                           mesh,
                                           256,
                                           fused_max_reqs=16,
                                           pooler=_cpu_pooler(torch_mlp),
                                           hidden_layers=hidden_layers,
                                           layer_norm_eps=eps)
    assert clf is not None
    got = clf(hidden, meta, nst)
    assert got is not None and len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == (LABELS, ) and g.dtype == torch.float32
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)

    # Fused path must match standalone and CPU reference.
    seq_lens = jnp.asarray(np.pad(nst, (0, 16 - len(nst))))
    aux = list(
        classify_from_seq_lens(hidden,
                               seq_lens,
                               kernel,
                               bias,
                               16,
                               hidden_layers=hidden_layers,
                               layer_norm_eps=eps))
    got_fused = clf(hidden, meta, nst, aux_hidden_states=aux)
    assert got_fused is not None and len(got_fused) == len(want)
    for g, w in zip(got_fused, want):
        torch.testing.assert_close(g, w.float(), rtol=1e-5, atol=1e-5)


def test_mlp_device_classifier_precompile(mesh):
    kernel, bias, hidden_layers, _ = _mlp_head()
    clf = DeviceSeqClassifier.maybe_create(kernel,
                                           bias,
                                           mesh,
                                           64,
                                           fused_max_reqs=16,
                                           hidden_layers=hidden_layers)
    assert clf is not None
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    clf.precompile([16, 64], HIDDEN, jnp.float32, sharding)
