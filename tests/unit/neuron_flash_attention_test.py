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

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized

from maxtext.kernels.neuron import flash_attention as neuron_flash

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
  def test_matches_reference(self, num_q_heads, num_kv_heads, seq, head_dim, dtype, sliding_window, packed, rtol):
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
              jnp.repeat(jnp.array([1, 2, 3]), jnp.array([100, 60, 96]), total_repeat_length=seq),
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


class NeuronFlashAttentionShapeTest(absltest.TestCase):

  def test_segment_bounds(self):
    start, end = neuron_flash.segment_bounds(jnp.array([[1, 1, 2, 2, 2, 3, 3, 0]]))
    np.testing.assert_array_equal(start, [[0, 0, 2, 2, 2, 5, 5, 7]])
    np.testing.assert_array_equal(end, [[2, 2, 5, 5, 5, 7, 7, 8]])

  def test_unsupported_shapes(self):
    self.assertIsNone(neuron_flash.unsupported_reason((1, 8, 256, 128), (1, 2, 256, 128)))
    self.assertIn("multiple of 128", neuron_flash.unsupported_reason((1, 8, 200, 128), (1, 8, 200, 128)) or "")
    self.assertIn("head_dim", neuron_flash.unsupported_reason((1, 8, 256, 256), (1, 8, 256, 256)) or "")
    self.assertIn("lengths must match", neuron_flash.unsupported_reason((1, 8, 128, 64), (1, 8, 256, 64)) or "")
    with self.assertRaisesRegex(ValueError, "multiple of 128"):
      neuron_flash.flash_attention(np.zeros((1, 1, 100, 64)), np.zeros((1, 1, 100, 64)), np.zeros((1, 1, 100, 64)))


if __name__ == "__main__":
  absltest.main()
