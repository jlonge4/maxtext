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

"""End-to-end MaxEngine prefill-to-decode coverage for the Neuron backend."""

import sys
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import MODEL_MODE_PREFILL
from maxtext.configs import pyconfig
import pytest

pytest.importorskip("jetstream", reason="requires JetStream serving types")
pytest.importorskip("nki", reason="requires the NKI flash-attention simulator or Neuron hardware")

from maxtext.inference.maxengine import maxengine
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path


@pytest.mark.integration_test
@pytest.mark.external_serving
class NeuronMaxEngineTest(unittest.TestCase):

  def test_nki_prefill_to_autoregressive_decode(self):
    """A supported NKI prefill inserts into the decode cache and advances four tokens."""
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="neuron_maxengine_test",
        base_output_directory="/tmp/neuron_maxengine_test",
        hardware="neuron",
        attention="autoselected",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        dataset_type="synthetic",
        per_device_batch_size=1,
        max_prefill_predict_length=128,
        max_target_length=160,
        base_emb_dim=32,
        base_mlp_dim=64,
        base_num_decoder_layers=1,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=16,
        vocab_size=256,
        scan_layers=True,
        megablox=False,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
        ici_tensor_parallelism=1,
        ici_pipeline_parallelism=1,
        ici_context_parallelism=1,
        ici_expert_parallelism=1,
    )
    devices = jax.devices()[:1]
    mesh = Mesh(maxtext_utils.create_device_mesh(config, devices=devices), config.mesh_axes)
    create_model = model_creation_utils.get_nnx_create_model_fn(config, mesh=mesh, model_mode=MODEL_MODE_PREFILL)
    with nn_partitioning.axis_rules(config.logical_axis_rules):
      model = create_model()
    _, params_state, _ = nnx.split(model, nnx.Param, ...)

    engine = maxengine.MaxEngine(config, devices)
    params = engine.load_params(params=params_state)
    decode_state = engine.init_decode_state()
    input_tokens = jnp.pad(jnp.array([1, 2, 3, 4], dtype=jnp.int32), (0, 124))
    prefill_result, first_token = engine.prefill(params=params, padded_tokens=input_tokens, true_length=4)

    self.assertTrue(jnp.all(jnp.isfinite(prefill_result["logits"])))
    self.assertEqual(first_token.data.shape, (1, 3))
    for leaf in jax.tree.leaves(prefill_result["cache"]):
      self.assertTrue(jnp.all(jnp.isfinite(leaf)), msg=f"non-finite prefill cache leaf, shape={leaf.shape}")

    decode_state = engine.insert(prefill_result, decode_state, slot=0)
    initial_next_pos = int(decode_state["next_pos"][0, 0])
    for step in range(4):
      decode_state, result_token = engine.generate(params=params, decode_state=decode_state)
      self.assertTrue(jnp.all(jnp.isfinite(decode_state["logits"])))
      self.assertEqual(result_token.data.shape, (1, 3))
      self.assertEqual(int(decode_state["next_pos"][0, 0]), initial_next_pos + step + 1)


if __name__ == "__main__":
  unittest.main()
