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

"""CPU unit tests for the AWS Neuron (Trainium) backend config and distributed init."""

import os
from typing import Any, ClassVar
from unittest import mock

from absl.testing import absltest, parameterized

from maxtext.configs import pyconfig
from maxtext.utils import max_utils
from tests.utils.test_helpers import get_test_config_path


class NeuronConfigTest(parameterized.TestCase):
  """Tests the fail-fast configuration contract for hardware='neuron'."""

  def _init(self, **kw):
    base_kw: dict[str, Any] = {
        "run_name": "neuron_backend_test",
        "base_output_directory": "/tmp/neuron_backend_test",
        "enable_checkpointing": False,
        "skip_jax_distributed_system": True,
        "hardware": "neuron",
    }
    base_kw.update(kw)
    return pyconfig.initialize(["", get_test_config_path()], **base_kw)

  def test_hardware_neuron_parses(self):
    cfg = self._init()
    self.assertEqual(cfg.hardware, "neuron")

  def test_supported_flash_config_parses(self):
    cfg = self._init(
        attention="flash",
        max_target_length=128,
        base_num_query_heads=4,
        base_num_kv_heads=2,
        head_dim=64,
    )
    self.assertEqual(cfg.attention, "flash")

  def test_supported_pipeline_config_parses(self):
    cfg = self._init(ici_pipeline_parallelism=2, ici_fsdp_parallelism=1, num_pipeline_microbatches=2)
    self.assertEqual(cfg.ici_pipeline_parallelism, 2)

  @parameterized.named_parameters(
      (
          "flash_sequence_length",
          {"attention": "flash", "max_target_length": 200},
          "multiple of 128",
      ),
      (
          "flash_attention_type",
          {"attention": "flash", "attention_type": "full"},
          "attention_type='full'",
      ),
      (
          "ragged_attention",
          {"use_ragged_attention": True},
          "use_ragged_attention=True",
      ),
      (
          "context_parallelism",
          {"ici_context_parallelism": 2},
          "ici_context_parallelism=2",
      ),
      (
          "mixed_pipeline_fsdp",
          {"ici_pipeline_parallelism": 2, "ici_fsdp_parallelism": 2, "num_pipeline_microbatches": 2},
          "pipeline parallelism combined with ici_fsdp_parallelism=2",
      ),
      ("vllm_attention", {"attention": "vllm_rpa"}, "attention='vllm_rpa'"),
      ("qwix", {"use_qwix_quantization": True}, "use_qwix_quantization=True"),
      ("tokamax_gmm", {"use_tokamax_gmm": True}, "use_tokamax_gmm=True"),
      (
          "megablox_moe",
          {"num_experts": 2, "megablox": True},
          "megablox=True with num_experts > 1",
      ),
  )
  def test_unsupported_config_fails_fast(self, overrides, expected):
    with self.assertRaisesRegex(ValueError, expected):
      self._init(**overrides)


class NeuronDistributedInitTest(absltest.TestCase):
  """Tests initialize_jax_for_neuron picks the right jax.distributed mode from the environment."""

  _RAW_KEYS: ClassVar[dict] = {"jax_distributed_initialization_timeout": 300}

  @mock.patch.dict(os.environ, {}, clear=True)
  @mock.patch("jax.distributed.initialize")
  def test_single_host_skips_init(self, init):
    max_utils.initialize_jax_for_neuron(self._RAW_KEYS)
    init.assert_not_called()

  @mock.patch.dict(
      os.environ,
      {
          "JAX_COORDINATOR_IP": "10.0.0.1",
          "JAX_COORDINATOR_PORT": "1234",
          "NNODES": "4",
          "NODE_RANK": "2",
      },
      clear=True,
  )
  @mock.patch("jax.distributed.initialize")
  def test_explicit_coordinator(self, init):
    max_utils.initialize_jax_for_neuron(self._RAW_KEYS)
    init.assert_called_once_with(
        coordinator_address="10.0.0.1:1234",
        num_processes=4,
        process_id=2,
        initialization_timeout=300,
    )

  @mock.patch.dict(os.environ, {"SLURM_NTASKS": "8"}, clear=True)
  @mock.patch("jax.distributed.initialize")
  def test_slurm_autodetect(self, init):
    max_utils.initialize_jax_for_neuron(self._RAW_KEYS)
    init.assert_called_once_with(initialization_timeout=300)


if __name__ == "__main__":
  absltest.main()
