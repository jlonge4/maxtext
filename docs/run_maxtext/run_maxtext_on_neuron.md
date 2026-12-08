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
> [jax-neuronx](https://awsdocs-neuron.readthedocs-hosted.com/) PJRT plugin. The config, distributed-init,
> attention and MoE dispatch paths are covered by CPU unit tests; end-to-end runs on Trainium are not yet validated.

## Support tiers

| Feature                                                     | Status                                                                     |
| ----------------------------------------------------------- | -------------------------------------------------------------------------- |
| Dense pre-training / SFT, `attention=dot_product`           | Supported (target)                                                         |
| FSDP, tensor, data parallelism                              | Supported (target)                                                         |
| MoE (`jax.lax.ragged_dot` fallback)                         | Experimental; Megablox / Tokamax GMM are disabled                          |
| `attention=flash` (NKI flash attention)                     | Experimental: causal and sliding-window, packing, GQA; simulator-validated |
| Context parallelism (ring / Ulysses / USP), ragged decoding | Unsupported (TPU or GPU only)                                              |
| Inference / vLLM, fp8, qwix quantization                    | Unsupported                                                                |

## NKI flash attention

`attention=flash` runs the [nki-library](https://github.com/aws-neuron/nki-library) prefill kernel
(`attention_cte`) and its flash-attention backward (`attention_bwd`) through a `jax.custom_vjp`, with each
device running the kernels on its shard under `shard_map`. It requires sequence lengths that are multiples of
128, `head_dim <= 128`, and no context parallelism, attention sinks or logit soft-capping; decode falls back
to dot product. `autoselected` still uses dot-product attention until the kernels are validated on Trainium.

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
