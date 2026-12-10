# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests the NKI flash attention wrapper against a JAX reference, running the kernels in the NKI simulator."""

import importlib.util
import os
from unittest import mock

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from absl.testing import absltest, parameterized
from flax.linen import partitioning as nn_partitioning

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.kernels.neuron import flash_attention as neuron_flash
from maxtext.layers.attention_op import AttentionOp
from tests.utils.test_helpers import get_test_config_path

_HAS_NKI = all(importlib.util.find_spec(m) is not None for m in ("nki", "nkilib_src"))


def _reference_attention(q, k, v, sliding_window, segment_ids=None):
  """Causal attention with MaxText's sliding-window convention: query i attends keys (i - window, i]."""
  group = q.shape[1] // k.shape[1]
  k, v = jnp.repeat(k, group, axis=1), jnp.repeat(v, group, axis=1)
  logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32)
  pos_q = jnp.arange(q.shape[2])[:, None]
  pos_k = jnp.arange(k.shape[2])[None, :]
  mask = pos_k <= pos_q
  if sliding_window:
    mask &= pos_k > pos_q - sliding_window
  if segment_ids is not None:
    mask = mask & (segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
  probs = jax.nn.softmax(jnp.where(mask, logits, -jnp.inf), axis=-1)
  return jnp.einsum("bhqk,bhkd->bhqd", probs, v.astype(jnp.float32))


@absltest.skipUnless(_HAS_NKI, "requires nki and nki-library")
class NeuronFlashAttentionTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")

  @parameterized.named_parameters(
      ("mha_f32", 2, 2, 256, 64, jnp.float32, 0, False, 1e-2),
      ("gqa_f32", 4, 2, 256, 128, jnp.float32, 0, False, 1e-2),
      ("gqa_bf16", 4, 2, 256, 128, jnp.bfloat16, 0, False, 2e-2),
      ("sliding_window_f32", 2, 2, 256, 64, jnp.float32, 64, False, 1e-2),
      ("packed_gqa_f32", 4, 2, 256, 64, jnp.float32, 0, True, 1e-2),
      ("packed_sliding_window_bf16", 2, 2, 256, 64, jnp.bfloat16, 32, True, 2e-2),
  )
  def test_matches_reference(
      self,
      num_q_heads,
      num_kv_heads,
      seq,
      head_dim,
      dtype,
      sliding_window,
      packed,
      rtol,
  ):
    cpu_device = jax.devices("cpu")[0]
    with jax.default_device(cpu_device):
      keys = jax.random.split(jax.random.key(0), 4)
      q = (jax.random.normal(keys[0], (2, num_q_heads, seq, head_dim)) * head_dim**-0.5).astype(dtype)
      k = jax.random.normal(keys[1], (2, num_kv_heads, seq, head_dim)).astype(dtype)
      v = jax.random.normal(keys[2], (2, num_kv_heads, seq, head_dim)).astype(dtype)
      d_out = jax.random.normal(keys[3], q.shape).astype(jnp.float32)
      segment_ids = None
      if packed:
        # Example 0: segments of 100, 60 and 96 tokens. Example 1: one 200-token segment, then padding (id 0).
        segment_ids = jnp.stack(
            [
                jnp.repeat(
                    jnp.array([1, 2, 3]),
                    jnp.array([100, 60, 96]),
                    total_repeat_length=seq,
                ),
                jnp.where(jnp.arange(seq) < 200, 1, 0),
            ]
        )

      def loss(fn, q, k, v):
        return jnp.sum(fn(q, k, v).astype(jnp.float32) * d_out)

      def nki_fn(q, k, v):
        return neuron_flash.flash_attention(q, k, v, segment_ids, sliding_window=sliding_window, simulate=True)

      def ref_fn(q, k, v):
        return _reference_attention(q, k, v, sliding_window, segment_ids)

      out = jax.jit(nki_fn)(q, k, v)
      grads = jax.jit(jax.grad(lambda *a: loss(nki_fn, *a), argnums=(0, 1, 2)))(q, k, v)
      ref_out = ref_fn(q, k, v)
      ref_grads = jax.grad(lambda *a: loss(ref_fn, *a), argnums=(0, 1, 2))(q, k, v)

    def rel(a, r):
      return float(jnp.linalg.norm(a.astype(jnp.float32) - r) / jnp.linalg.norm(r))

    self.assertEqual(out.dtype, dtype)
    self.assertLess(rel(out, ref_out), rtol)
    for name, grad, ref_grad in zip(("dq", "dk", "dv"), grads, ref_grads):
      self.assertEqual(grad.shape, ref_grad.shape, name)
      self.assertLess(rel(grad, ref_grad.astype(jnp.float32)), rtol, name)


class NeuronAttentionOpIntegrationTest(absltest.TestCase):

  def test_training_step_autoselects_neuron_flash_and_matches_dot_product(self):
    seq, emb_dim, num_q_heads, num_kv_heads, head_dim = 128, 128, 2, 1, 64
    cfg = pyconfig.initialize(
        ["", get_test_config_path()],
        run_name="neuron_attention_op_test",
        base_output_directory="/tmp/neuron_attention_op_test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="neuron",
        attention="autoselected",
        dataset_type="synthetic",
        per_device_batch_size=1,
        max_target_length=seq,
        base_emb_dim=emb_dim,
        base_mlp_dim=256,
        base_num_decoder_layers=1,
        base_num_query_heads=num_q_heads,
        base_num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=256,
        megablox=False,
        dtype="float32",
        weight_dtype="float32",
    )
    devices_array = np.asarray(jax.devices()[:1], dtype=object).reshape((1,) * len(cfg.mesh_axes))
    mesh = Mesh(devices_array, cfg.mesh_axes)
    op_kwargs = {
        "config": cfg,
        "mesh": mesh,
        "max_target_length": seq,
        "num_query_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "dtype": jnp.float32,
    }
    autoselected_op = AttentionOp(attention_kernel="autoselected", **op_kwargs)
    dot_op = AttentionOp(attention_kernel="dot_product", **op_kwargs)

    keys = jax.random.split(jax.random.key(1), 5)
    inputs = jax.random.normal(keys[0], (1, seq, emb_dim), dtype=jnp.float32)
    target = jax.random.normal(keys[1], (1, seq, num_q_heads, head_dim), dtype=jnp.float32)
    params = {
        "q": jax.random.normal(keys[2], (emb_dim, num_q_heads * head_dim), dtype=jnp.float32) / emb_dim**0.5,
        "k": jax.random.normal(keys[3], (emb_dim, num_kv_heads * head_dim), dtype=jnp.float32) / emb_dim**0.5,
        "v": jax.random.normal(keys[4], (emb_dim, num_kv_heads * head_dim), dtype=jnp.float32) / emb_dim**0.5,
    }
    segment_ids = jnp.concatenate(
        [
            jnp.ones((1, seq // 2), dtype=jnp.int32),
            jnp.full((1, seq // 2), 2, dtype=jnp.int32),
        ],
        axis=1,
    )

    def loss(op, weights, sinks=None):
      query = jnp.einsum("bse,eh->bsh", inputs, weights["q"]).reshape(1, seq, num_q_heads, head_dim)
      query = query * head_dim**-0.5
      key = jnp.einsum("bse,eh->bsh", inputs, weights["k"]).reshape(1, seq, num_kv_heads, head_dim)
      value = jnp.einsum("bse,eh->bsh", inputs, weights["v"]).reshape(1, seq, num_kv_heads, head_dim)
      output, _, exponentials_sum = op.apply_attention(
          query,
          key,
          value,
          decoder_segment_ids=segment_ids,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_TRAIN,
          sinks=sinks,
      )
      if exponentials_sum is not None:
        output = output / exponentials_sum
      return jnp.mean(jnp.square(output - target))

    flash_calls = []

    def cpu_flash_attention(query, key, value, segment_ids, sliding_window, simulate):
      del simulate
      flash_calls.append(query.shape)
      return _reference_attention(query, key, value, sliding_window, segment_ids).astype(query.dtype)

    with (
        mock.patch.object(neuron_flash, "flash_attention", new=cpu_flash_attention),
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
    ):
      flash_loss, flash_grads = jax.jit(jax.value_and_grad(lambda weights: loss(autoselected_op, weights)))(params)
      dot_loss, dot_grads = jax.jit(jax.value_and_grad(lambda weights: loss(dot_op, weights)))(params)
      flash_call_count = len(flash_calls)
      sinks = jnp.zeros((num_q_heads,), dtype=jnp.float32)
      fallback_loss, fallback_grads = jax.jit(
          jax.value_and_grad(lambda weights: loss(autoselected_op, weights, sinks=sinks))
      )(params)
      fallback_dot_loss, fallback_dot_grads = jax.jit(
          jax.value_and_grad(lambda weights: loss(dot_op, weights, sinks=sinks))
      )(params)
    self.assertGreater(len(flash_calls), 0)
    self.assertEqual(len(flash_calls), flash_call_count)
    self.assertLess(abs(float(flash_loss - dot_loss)) / abs(float(dot_loss)), 1e-2)
    np.testing.assert_allclose(fallback_loss, fallback_dot_loss, rtol=1e-6)

    learning_rate = 1e-2
    flash_updated = jax.tree.map(lambda weight, grad: weight - learning_rate * grad, params, flash_grads)
    dot_updated = jax.tree.map(lambda weight, grad: weight - learning_rate * grad, params, dot_grads)
    for name in params:
      relative_error = jnp.linalg.norm(flash_updated[name] - dot_updated[name]) / jnp.linalg.norm(dot_updated[name])
      self.assertLess(float(relative_error), 1e-2, name)
      np.testing.assert_allclose(fallback_grads[name], fallback_dot_grads[name], rtol=1e-6)


class NeuronFlashAttentionShapeTest(absltest.TestCase):

  def test_positional_kernel_args_preserve_signature_order_and_defaults(self):
    def kernel(
        query,
        key,
        value,
        bound_min=None,
        bound_max=None,
        scale=1.0,
        causal_mask=False,
    ):
      del query, key, value, bound_min, bound_max, scale, causal_mask

    query, key, value, bound_max = object(), object(), object(), object()
    positional = neuron_flash.positional_kernel_args(
        kernel,
        (query, key, value),
        {"bound_max": bound_max},
        {"scale": 0.5, "causal_mask": True},
    )
    self.assertEqual(positional, [query, key, value, None, bound_max, 0.5, True])

  def test_positional_kernel_args_reject_missing_required_argument(self):
    def kernel(query, key, value):
      del query, key, value

    with self.assertRaisesRegex(TypeError, "Missing required NKI kernel argument 'key'"):
      neuron_flash.positional_kernel_args(kernel, (object(),), {"value": object()}, {})

  def test_segment_bounds(self):
    start, end = neuron_flash.segment_bounds(jnp.array([[1, 1, 2, 2, 2, 3, 3, 0]]))
    np.testing.assert_array_equal(start, [[0, 0, 2, 2, 2, 5, 5, 7]])
    np.testing.assert_array_equal(end, [[2, 2, 5, 5, 5, 7, 7, 8]])

  def test_unsupported_shapes(self):
    self.assertIsNone(neuron_flash.unsupported_reason((1, 8, 256, 128), (1, 2, 256, 128)))
    self.assertIn(
        "multiple of 128",
        neuron_flash.unsupported_reason((1, 8, 200, 128), (1, 8, 200, 128)) or "",
    )
    self.assertIn(
        "head_dim",
        neuron_flash.unsupported_reason((1, 8, 256, 256), (1, 8, 256, 256)) or "",
    )
    self.assertIn(
        "lengths must match",
        neuron_flash.unsupported_reason((1, 8, 128, 64), (1, 8, 256, 64)) or "",
    )
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      neuron_flash.flash_attention(
          np.zeros((1, 1, 100, 64)),
          np.zeros((1, 1, 100, 64)),
          np.zeros((1, 1, 100, 64)),
      )


if __name__ == "__main__":
  absltest.main()
