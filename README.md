<!--
 Copyright 2023–2026 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# MaxText on AWS Trainium (Neuron)

This branch is an experimental port of MaxText to AWS Trainium through the
[jax-neuronx](https://awsdocs-neuron.readthedocs-hosted.com/) PJRT plugin. It adds `hardware=neuron`, distributed
initialization for Trainium jobs, and NKI flash attention with a custom backward pass.

The validated scope includes single-host pre-training with data, FSDP, tensor, and pipeline parallelism, including
dense Llama 2, dense Qwen 3, and a tiny Mixtral MoE. MaxEngine prefill, KV-cache insertion, and autoregressive decode
have also run end to end on Neuron. It is not yet a feature-parity Trainium backend for all MaxText workloads.

## Feature status

Status reflects demonstrated Neuron capability, not general MaxText capability. A feature is marked ✅ only when it
has been exercised on Trainium hardware.

- ✅ Validated end-to-end on Trainium hardware
- 🟡 Implemented or expected to work, but not validated end-to-end
- ❌ Unsupported

| Feature | Status | Validation / limitation |
| --- | :---: | --- |
| Single-host dense pre-training | ✅ | Llama 2 7B trained for 20 synthetic-data steps on trn2.48xlarge |
| Dot-product attention | ✅ | Tiny model and Llama 2 7B training |
| NKI flash attention | ✅ | Tiny model and Llama 2 7B training |
| Flash-attention backward pass | ✅ | Used in training and compared numerically with a JAX reference |
| FSDP | ✅ | Validated with 4-way and 64-way FSDP |
| MHA and GQA flash attention | ✅ | Forward and gradient parity checked directly on Trainium |
| Sliding-window flash attention | ✅ | Kernel forward and gradient parity checked directly on Trainium |
| Packed flash attention | ✅ | Kernel forward and gradient parity checked; not tested in full training |
| Sequence length 2048 | ✅ | Validated with Llama 2 7B and direct kernel checks |
| Synthetic input pipeline | ✅ | Used for all end-to-end training runs |
| Real-dataset pre-training | ✅ | Tiny Llama 2 completed unpacked and packed LM1B runs; packed loss decreased over 100 steps |
| Supervised fine-tuning | ✅ | Packed completion-only UltraChat SFT ran on tiny Llama 2; Tunix entry point not separately validated |
| Checkpoint save, restore, and resume | ✅ | Tiny Llama 2 saved steps 0–1, then resumed in a fresh process at step 2 and completed through step 3 |
| Data parallelism | ✅ | Pure 64-way data parallelism completed 100 optimizer steps on a tiny Llama 2 |
| Tensor parallelism | ✅ | Pure 64-way tensor parallelism completed 100 optimizer steps on a one-layer Llama 2 |
| Pipeline parallelism | ✅ | Two adjacent stages completed 100 optimizer steps; combining two stages with 32-way FSDP needs a topology-aware mixed-axis layout |
| Multi-node training over EFA | 🟡 | Distributed initialization was added, but no multi-node run has completed |
| MoE with `jax.lax.ragged_dot` | ✅ | Tiny 8-expert, top-2 Mixtral completed 100 forward/backward optimizer steps |
| Dense Qwen 3 | ✅ | Qwen3-0.6B completed 20 optimizer steps with 64-way FSDP and autoselected NKI flash attention |
| Other model families | 🟡 | Llama 2, Qwen 3, and a tiny Mixtral configuration were validated; broader coverage is pending |
| Clean-venv installation | 🟡 | Documented, but validation reused a Neuron container environment |
| `attention=autoselected` using NKI flash | ✅ | Supported prefill shapes select NKI flash; decode and unsupported configurations fall back to dot product |
| Chunked prefill | ❌ | Not supported by the NKI flash-attention integration |
| Context parallelism: ring | ❌ | Unsupported |
| Context parallelism: Ulysses | ❌ | Unsupported |
| Context parallelism: USP | ❌ | Unsupported |
| Ragged decoding | ❌ | No Neuron kernel |
| vLLM integration | ❌ | Unsupported |
| MaxEngine prefill and autoregressive decode | ✅ | One-core tiny Llama 2 completed NKI prefill, KV-cache insertion, and four dot-product decode steps |
| FP8 training | ❌ | Unsupported |
| Qwix quantization | ❌ | Unsupported |
| Megablox GMM | ❌ | TPU-specific; disabled on Neuron |
| Tokamax GMM | ❌ | TPU-specific; disabled on Neuron |
| M3 models | ❌ | Neuron is not recognized by the M3 platform-selection layer |

## Validated hardware

The current validation used:

- A trn2.3xlarge with four logical Neuron cores for tiny-model training and direct NKI kernel checks.
- A trn2.48xlarge with 64 logical Neuron cores for Llama 2 7B training.
- Synthetic input data and sequence lengths up to 2048.
- Real LM1B text with GPT-2 tokenization, both unpacked and packed.
- 4-way and 64-way FSDP, pure 64-way data parallelism, pure 64-way tensor parallelism, and pure two-stage pipeline parallelism.
- Dot-product and NKI flash attention.
- Qwen3-0.6B with Q/K normalization and autoselected NKI flash attention.
- An 8-expert, top-2 tiny Mixtral using the portable `jax.lax.ragged_dot` MoE path.
- MaxEngine NKI prefill, KV-cache insertion, and autoregressive dot-product decode on one logical core.

The Llama 2 7B runs completed 20 optimizer steps with each attention implementation. A separate tiny Llama 2 run
validated synchronous Orbax saves and fresh-process resume. See [the hardware validation report](hw_validation/README.md)
for commands, environment versions, metrics, numerical comparisons, and preserved failure logs.

## Installation

The Neuron JAX plugin currently supports JAX up to 0.11.2, so this environment differs from the standard MaxText TPU
and GPU environment.

```bash
python3.12 -m venv ~/venv-maxtext-neuron
source ~/venv-maxtext-neuron/bin/activate
pip install -r src/dependencies/requirements/base_requirements/neuron-requirements.txt \
  --extra-index-url https://pip.repos.neuron.amazonaws.com
pip install -e . --no-deps
python -c "import jax; print(jax.devices())"
```

The final command should report Neuron devices. The clean-venv path above is documented but has not yet been
validated independently of an AWS Neuron training container.

## Single-host training

Llama 2 7B requires a trn2.48xlarge for the configuration below; it does not fit on a trn2.3xlarge.

```bash
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=neuron_smoke base_output_directory=/tmp/maxtext \
  hardware=neuron model_name=llama2-7b attention=dot_product \
  dataset_type=synthetic per_device_batch_size=1 max_target_length=2048 steps=20
```

Use `attention=flash` to select the NKI flash-attention path. Neuron compilation can make the first step slow. Keep
`scan_layers=True` and set `jax_cache_dir` to a persistent path to reuse compiled programs.

## NKI flash attention

The Neuron flash path wraps the `nki-library` `attention_cte` and `attention_bwd` kernels in `jax.custom_vjp` and runs
one kernel instance per device shard through `jax.shard_map`.

Current requirements and limitations:

- Causal global or local sliding-window attention.
- MHA and GQA.
- Packed sequence bounds derived from segment IDs.
- Sequence lengths must be multiples of 128.
- Head dimension must be at most 128.
- No context parallelism, attention sinks, logit soft-capping, QK-Clip statistics, or chunked prefill.
- Autoregressive decode falls back to dot-product attention; NKI flash attention is used for supported prefill shapes.

## Multi-node configuration

Multi-node initialization is implemented but has not yet been validated end to end. Under Slurm, launch one process
per node and allow `jax.distributed` to detect the cluster. Otherwise, provide the coordinator configuration on every
node:

```bash
export JAX_COORDINATOR_IP=<node-0-ip>
export JAX_COORDINATOR_PORT=12345
export NNODES=<node-count>
export NODE_RANK=<this-node-rank>
```

Cross-node collectives require EFA and the Neuron runtime libraries on every node.

## Tests

Config and distributed initialization have CPU unit coverage. NKI output and gradient tests use the NKI simulator
when the NKI packages are installed:

```bash
JAX_PLATFORMS=cpu python3 -m pytest tests/unit/neuron_backend_test.py
JAX_PLATFORMS=cpu python3 -m pytest tests/unit/neuron_flash_attention_test.py
```

The simulator does not validate the real Neuron custom-call lowering. Direct `simulate=False` checks were run
manually on Trainium, but scheduled Trainium CI is still missing.

## Project status

This is a bring-up branch intended to establish a working Trainium training path and make unsupported areas explicit.
The highest-priority parity work is MoE execution, additional mesh configurations, multi-node training, a second model
family, the Tunix post-training entry point, and scheduled Trainium CI.

## License

[Apache License 2.0](LICENSE)
