# Copyright 2026 Google LLC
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

"""Tests Neuron-specific pipeline primitives."""

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.layers import pipeline
import numpy as np


def test_neuron_stage_gather_matches_indexing_and_gradients():
  mesh = Mesh(np.array(jax.devices()[:2]), ("stage",))
  ids = jnp.array([2, 0], dtype=jnp.int32)
  xs = jnp.arange(24, dtype=jnp.float32).reshape(3, 2, 4)

  def actual_loss(values):
    selected = pipeline._neuron_stage_gather(values, ids, 0, mesh)
    return jnp.sum(jnp.square(selected))

  def expected_loss(values):
    return jnp.sum(jnp.square(values[ids]))

  actual_value, actual_grad = jax.jit(jax.value_and_grad(actual_loss))(xs)
  expected_value, expected_grad = jax.jit(jax.value_and_grad(expected_loss))(xs)

  np.testing.assert_array_equal(actual_value, expected_value)
  np.testing.assert_array_equal(actual_grad, expected_grad)
