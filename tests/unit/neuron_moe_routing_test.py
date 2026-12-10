# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for portable MoE routing operations used by the Neuron backend."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.layers import moe


class NeuronMoeRoutingTest(absltest.TestCase):

  def test_top_k_routing_order_matches_stable_argsort(self):
    expert_ids = np.array([7, 1, 1, 0, 7, 3, 0, 3], dtype=np.int32)
    got = moe._stable_routing_argsort(  # pylint: disable=protected-access
        jnp.asarray(expert_ids), "neuron", num_sort_bins=8
    )
    np.testing.assert_array_equal(np.asarray(got), np.argsort(expert_ids, kind="stable"))

  def test_neuron_routing_order_lowers_to_top_k_without_sort(self):
    def neuron_argsort(values):
      return moe._stable_routing_argsort(values, "neuron", num_sort_bins=8)  # pylint: disable=protected-access

    lowered = jax.jit(neuron_argsort).lower(jax.ShapeDtypeStruct((16,), jnp.int32))
    hlo = lowered.as_text().lower()
    self.assertIn("top_k", hlo)
    self.assertNotIn("stablehlo.sort", hlo)

  def test_inverse_permutation_matches_argsort(self):
    permutation = jnp.array([3, 1, 4, 0, 2], dtype=jnp.int32)
    got = moe._invert_permutation(permutation)  # pylint: disable=protected-access
    np.testing.assert_array_equal(np.asarray(got), np.argsort(np.asarray(permutation)))

  def test_rejects_expert_ids_that_float16_cannot_represent_exactly(self):
    with self.assertRaisesRegex(ValueError, "at most 2048 sort bins"):
      moe._stable_routing_argsort(jnp.arange(4), "neuron", num_sort_bins=2049)  # pylint: disable=protected-access


if __name__ == "__main__":
  absltest.main()
