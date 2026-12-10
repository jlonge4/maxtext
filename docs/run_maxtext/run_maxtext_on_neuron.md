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

# On AWS Trainium (Neuron)

> **Experimental.** `hardware=neuron` runs MaxText through the
> [jax-neuronx](https://awsdocs-neuron.readthedocs-hosted.com/) PJRT plugin. Config and distributed initialization are
> covered by CPU unit tests, and NKI flash-attention outputs and gradients are tested in the CPU simulator. Dense
> llama2-7b pre-training has been run end to end on a trn2.48xlarge with `attention=dot_product` and
> `attention=flash`; Qwen3-0.6B and a tiny Mixtral MoE have also completed forward/backward training
> ([results](../../hw_validation/README.md)). MaxEngine NKI prefill, KV-cache insertion, and autoregressive
> dot-product decode have also run end to end on Neuron.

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

## NKI flash attention

`attention=flash` runs the [nki-library](https://github.com/aws-neuron/nki-library) prefill kernel
(`attention_cte`) and its flash-attention backward (`attention_bwd`) through a `jax.custom_vjp`, with each
device running the kernels on its shard under `shard_map`. It requires sequence lengths that are multiples of
128, `head_dim <= 128`, and no context parallelism, attention sinks or logit soft-capping. `autoselected` uses NKI
flash for supported prefill calls and falls back to dot product for decode or unsupported configurations.

With `hardware=neuron` on non-Neuron devices (for example CPU in unit tests), the kernels run in the NKI
simulator, so the attention path, gradients included, can be tested without Trainium:

```bash
JAX_PLATFORMS=cpu python3 -m pytest tests/unit/neuron_flash_attention_test.py
```

## Install

The Neuron JAX plugin supports JAX up to 0.11.2, so the Neuron requirements pin JAX there instead of the
0.12 line used for TPU and GPU pre-training.

```bash
python3.12 -m venv ~/venv-maxtext-neuron && source ~/venv-maxtext-neuron/bin/activate
pip install -r src/dependencies/requirements/base_requirements/neuron-requirements.txt \
  --extra-index-url https://pip.repos.neuron.amazonaws.com
pip install -e . --no-deps
python -c "import jax; print(jax.devices())"  # Expect neuron devices.
```

## Single host

llama2-7b needs a trn2.48xlarge; it does not fit in the HBM of a trn2.3xlarge.

```bash
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=neuron_smoke base_output_directory=/tmp/maxtext \
  hardware=neuron model_name=llama2-7b attention=dot_product \
  dataset_type=synthetic per_device_batch_size=1 max_target_length=2048 steps=20
```

Neuron compiles each program with `neuronx-cc`, so the first step is slow. Keep `scan_layers=True` (the default),
so only one decoder layer is compiled, and set `jax_cache_dir` to a persistent path to reuse compiled programs.

## Multi-node

Under Slurm, launch one process per node and `jax.distributed` detects the cluster from the Slurm environment.
Otherwise, set the coordinator explicitly on every node:

```bash
export JAX_COORDINATOR_IP=<node-0 ip> JAX_COORDINATOR_PORT=12345 NNODES=<nodes> NODE_RANK=<this node's rank>
```

Cross-node collectives run over EFA; make sure the EFA and Neuron runtime libraries are installed on every node.
