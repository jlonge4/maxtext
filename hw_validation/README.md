# neuron-backend on Trainium2 (2026-12-08)

Hardware validation of `hardware=neuron`. Branch head 5a95259, plus the flash attention fix in
bf5be63. Small runs used a trn2.3xlarge (1 chip, 4 logical cores at LNC=2, 24 GB HBM per logical
core), and llama2-7b used a trn2.48xlarge (16 chips, 64 logical cores).

## Logs

`logs/` holds the complete log of each passing run, with only the Goodput credential warnings
removed. `logs/before_fix/` holds the flash failures at 5a95259, and `logs/oom_trn2_3xlarge/` holds
the llama2-7b compile failures on a trn2.3xlarge. The `*.sh` files are the exact commands that
produced each log.

## Environment

| | |
|---|---|
| Stack | Python 3.12.14, jax/jaxlib 0.11.2, jax-neuronx 0.11.2.1.0.15910, libneuronxla 3.0.13136, neuronx-cc 2.29.9684, nki 0.8.0 (a Neuron JAX training container) |
| Install | `venv --system-site-packages` over the container's stack, then `neuron-requirements.txt` constrained to the container's jax/neuronx-cc/nki, then `pip install -e . --no-deps`. nki-library installs as `nki_library 0.0.0.0a0+aca8145b` (`setup.sh`, `logs/setup.log`). The doc's fresh-venv path was not tried |
| Run command | `run_train.sh <name> <attention> [k=v]`: `train src/maxtext/configs/base.yml hardware=neuron dataset_type=synthetic enable_checkpointing=false jax_cache_dir=...` |
| Tiny model | `tiny_args.txt`: emb 512, 8 q / 4 kv heads, head_dim 64, mlp 2048, 2 layers, vocab 32000, pdbs 1, seq 1024, 10 steps, FSDP over 4 cores |

## Results on trn2.3xlarge

| Check | Result | Log |
|---|---|---|
| `jax.devices()` | PASS: `NeuronCore(id=0..3)` | `logs/setup.log` |
| `neuron_backend_test.py` (CPU) | PASS 5/5 | `logs/unit.log` |
| `neuron_flash_attention_test.py` (simulator) | PASS 8/8 | `logs/unit.log` |
| Tiny, `attention=dot_product` | PASS: loss 10.883 → 10.581, 10 to 12 ms/step, about 98k tokens/s/device, 123 s wall including about 80 s compile | `logs/tiny_dot.log`, `metrics/tiny_dot.metrics.jsonl` |
| Tiny, `attention=flash` | PASS: loss equals dot_product at every step (max relative difference 8.4e-6), 103 s wall | `logs/tiny_flash2.log`, `metrics/tiny_flash2.metrics.jsonl` |
| NKI fwd+bwd on device vs f32 reference (MHA f32, GQA bf16 at 512/2048, sliding window 128, packed) | PASS: max relative error 3.1e-3 on out/dq/dk/dv | `device_flash_check.py`, `logs/devcheck_patched.log` |
| llama2-7b (doc command) | Does not fit: `NCC_EVRF009 ... Needed 27,582,159,100 bytes (25 GB) vs. available 25,769,803,776 bytes (24 GB)`. With `weight_dtype=bfloat16` it needs 28 GB | `logs/oom_trn2_3xlarge/` |

## llama2-7b on trn2.48xlarge

Command (`l7_48.sh`): the doc's command (`model_name=llama2-7b dataset_type=synthetic
per_device_batch_size=1 max_target_length=2048 steps=20`), plus `enable_checkpointing=false` and
`jax_cache_dir`. It uses the default `ici_fsdp_parallelism=-1`, which gives 64-way FSDP. The model
has 6.738 B parameters and 84.49 TFLOP per device per step.

| | dot_product | flash |
|---|---|---|
| Result | PASS, 1,613 s wall | PASS, 1,120 s wall |
| Cold compile (config to step 0) | 18.7 min | 16.9 min |
| Step 2 (every run, cause unknown) | 17.9 s | 18.0 s |
| Steady step time (steps 3 to 19) | 2.23 s | 2.05 s |
| Tokens/s per chip | about 3,670 | about 4,000 |
| TFLOP/s per logical core / approx MFU (167 TFLOP/s bf16 per core) | 37.9 / 23% | 41.3 / 25% |
| Loss, step 0 → 19 (synthetic data: shows only that training runs) | 10.870 → 0.523 | 10.870 → 0.523 |
| Flash vs dot_product loss, relative | | 1.8e-7 at step 0, 5e-4 to 7.3e-4 from step 8 on (bf16 scale) |
| HBM per core after param init | 7.49 / 24 GB | 6.68 / 24 GB |

Logs: `logs/l7_48_dot.log`, `logs/l7_48_flash.log`; metrics in `metrics/l7_48_*.metrics.jsonl`.
Peak HBM was not visible in the logs; measuring it would need `neuron-top` during a run.

## Checkpoint round trip on trn2.48xlarge (2026-12-10)

A tiny Llama 2 configuration (1 layer, embedding dimension 128, MLP dimension 256, 2 query heads, 2 KV heads,
head dimension 64, vocabulary 1024, sequence length 128) ran with synthetic data, dot-product attention, and the
default 64-way FSDP mesh. Checkpoints and metrics were written only to instance-local NVMe; the run did not use
object storage or shared network storage.

The first process trained through step 1 and finalized checkpoints 0 and 1. A new Python process using the same run
directory restored the checkpoint, started at step 2, and completed through step 3, finalizing checkpoints 2 and 3.
Loss remained continuous across the process boundary: 7.419943 (step 0), 7.416949 (step 1), 7.416618 (step 2), and
7.415594 (step 3).

The cold step-0 save took 276 seconds because the first device-to-host transfer triggered a one-time Neuron compile;
subsequent checkpoint finalization took about 0.6 seconds. The Neuron container environment used JAX/JAXlib 0.11.2
and Orbax 0.12.13, and `python -m pip check` reported no broken requirements after the run.

## Real-data pre-training on trn2.48xlarge (2026-12-10)

A 13-million-parameter tiny Llama 2 configuration used the public `dvruette/lm1b` Parquet dataset and the public
GPT-2 tokenizer. Grain streamed all nine training shards, and both unpacked and packed sequence-length-128 runs
completed with the default 64-way FSDP mesh.

The unpacked three-step smoke processed variable amounts of non-padding text and kept finite loss. The packed run was
then extended to 100 optimizer steps. Its first-10 average loss was 11.2876, its last-10 average was 11.1038, and its
final loss was 11.0952. This is a 1.6% decrease between the opening and closing windows; individual batches ranged
from 11.3082 to 11.0746.

## Supervised fine-tuning on trn2.48xlarge (2026-12-10)

The same tiny Llama 2 architecture exercised the generic `use_sft=true` training path with the public UltraChat 200K
`train_sft` split and the public Zephyr tokenizer. The run used packed 256-token sequences, completion-only loss
masking, and the default 64-way FSDP mesh.

All three optimizer steps completed with finite gradients and loss: 10.8892, 10.8792, and 10.8709. This validates
conversational formatting, chat-template application, SFT masking, packing, sharding, forward, backward, and optimizer
execution together. The separate Tunix post-training entry point was not exercised by this run.

## Mixtral MoE with JAX ragged dot on trn2.48xlarge (2026-12-10)

A one-layer tiny Mixtral configuration (embedding dimension 128, expert MLP dimension 256, 8 experts, top-2 routing,
vocabulary 1024, sequence length 128) ran through the portable `jax.lax.ragged_dot` path with the default 64-way
FSDP mesh. The run used synthetic data, dot-product attention, bfloat16 activations and weights, and no TPU-specific
Megablox or Tokamax GMM kernels.

The first compile exposed that Trainium does not support the stable XLA `sort` used by MoE routing. Commit
`6913dc5ff` replaces that Neuron routing operation with float16 TopK, whose lower-index tie ordering preserves stable
expert grouping, and uses an exact scatter to invert routing permutations without another sort. Four focused CPU
tests cover ordering parity, lowering structure, inverse-permutation correctness, and the float16 expert-count limit.

After the fix, a three-step forward/backward smoke completed, followed by 100 optimizer steps with finite gradients
and no compiler or runtime errors. Loss decreased from 7.420188 to 7.408937; the first-10 average was 7.419997 and
the last-10 average was 7.408950. This validates the Mixtral router, token permutation and unpermutation, grouped
expert forward and backward through `jax.lax.ragged_dot`, FSDP, and optimizer update together at this tiny scale.

## Data and tensor parallelism on trn2.48xlarge (2026-12-10)

Pure data parallelism used all 64 logical cores with `ici_data_parallelism=64`, every other mesh axis set to 1, and
the tiny one-layer Llama 2 shape used for checkpoint validation. All 100 optimizer steps completed with finite
gradients. Loss decreased from 7.414044 to 7.400422; the first-10 average was 7.413797 and the last-10 average was
7.400446. This independently validates replicated model and optimizer state with cross-replica gradient reduction.

Pure tensor parallelism used all 64 logical cores with `ici_tensor_parallelism=64` and every other mesh axis set to
1. The one-layer Llama 2 configuration used embedding dimension 4096, 64 query and KV heads of dimension 64, MLP
dimension 256, vocabulary 1024, and sequence length 128 so every tensor-sharded dimension was divisible by 64. A
three-step smoke completed first, followed by 100 optimizer steps with finite gradients and no compiler or runtime
errors. Loss decreased from 7.434055 to 2.820805; the first-10 average was 7.350378 and the last-10 average was
2.833336. This validates tensor-sharded attention, MLP, logits, forward, backward, collectives, and optimizer update.

## Pipeline parallelism on trn2.48xlarge (2026-12-10)

Pure pipeline parallelism used two adjacent logical cores with two stages, one decoder layer per stage, two
microbatches, and every other mesh axis set to 1. The tiny Llama 2 configuration used embedding dimension 128, two
query and KV heads of dimension 64, MLP dimension 256, vocabulary 1024, and sequence length 128.

The initial run exposed two Neuron-specific issues. The default logical mesh paired stage devices too far apart for
the runtime collective topology, and the vmapped per-stage input selection lowered to a `gather` that accessed memory
out of bounds. Commits `fc4b467cd` and `16be22ffd` place pipeline peers on adjacent devices and perform the selection
as a shard-local dynamic slice. Focused tests cover the physical stage layout plus output and gradient parity for the
replacement selection.

After the fixes, all 100 forward/backward optimizer steps completed with finite gradients and no compiler or runtime
errors. Loss decreased from 7.366582 to 7.097348. A mixed two-stage, 32-way FSDP mesh still fails because making stage
peers adjacent leaves the FSDP replica groups as unsupported interleaved core sets; mixed-axis pipeline layouts need a
more general topology-aware mesh mapper.

## Autoselected NKI flash attention on trn2.48xlarge (2026-12-10)

`attention=autoselected` now selects NKI flash attention for supported Neuron prefill shapes while preserving
dot-product fallback for decode, short sequences, unsupported shapes, and unsupported masking features. A focused
integration test verifies that the autoselected path invokes the NKI wrapper and matches dot-product loss and
parameter-update gradients.

A tiny one-layer Llama 2 configuration then completed three forward/backward optimizer steps on two logical cores
with sequence length 128, GQA, bfloat16 activations and weights, and `attention=autoselected`. Loss remained finite
and decreased from 7.454602 to 7.449308. The complete focused Neuron flash/configuration suite passed 26 tests.

## Qwen3-0.6B on trn2.48xlarge (2026-12-10)

The stock 596-million-parameter Qwen3-0.6B configuration completed 20 forward/backward optimizer steps with 64-way
FSDP, sequence length 128, bfloat16 activations and weights, and `attention=autoselected`. This exercises Qwen 3's Q/K
normalization together with the NKI flash-attention path. Loss decreased from 152.141 at step 0 to 112.461 at step 19,
and each core used approximately 5.15 GB of device memory after parameter initialization.

The reported perplexity overflowed because exponentiating the initially large but finite loss exceeds float32 range;
the training loss itself remained finite and decreased throughout the run.

## MaxEngine prefill and decode on trn2.48xlarge (2026-12-10)

A tiny one-layer Llama 2 configuration ran MaxEngine on one logical Neuron core with a 128-token padded prompt,
embedding dimension 32, two query and KV heads, head dimension 16, and vocabulary size 256. Supported prefill selected
the NKI flash-attention path. The resulting KV cache was inserted into a one-slot autoregressive decode state, and four
generation steps completed through the dot-product fallback with finite logits and monotonically advancing positions.

This run also exposed two general MaxEngine issues. The optional JetStream fallback `ResultTokens` type was not a JAX
PyTree, so a JIT-compiled prefill could not return it. Decode cache construction also used the training microbatch
derived from every visible device instead of the device mesh passed to MaxEngine. Focused regressions now cover both
contracts, and the end-to-end Neuron integration test passes after the fixes.

## Flash attention fix (bf5be63)

At 5a95259, `attention=flash` failed on device during tracing with `TypeError: ... primitive
nki_call, the value of parameter bound_min was not hashable: JitTracer(float32[8,1024,1])`
(`logs/before_fix/`). It failed on every run with segment ids,
including synthetic data. nki 0.8.0's JAX frontend (`nki/framework/jax.py:81-93`) turns array
keyword arguments into `nki_call` primitive params, which must be hashable, and its lowering
forwards only positional operands. The simulator tests did not catch it because `simulate=True`
goes through `pure_callback`.

bf5be63 makes `_call` pass every kernel argument positionally, in the kernel's signature order.
All flash results above are with this commit (`flash_positional.patch` is the same change).
A test that runs `_call` with `simulate=False` on a Neuron device, or that checks the argument
order, would catch a regression.

## Notes for the doc

1. "End-to-end runs on Trainium are not yet validated" is out of date: llama2-7b trains end to
   end on a trn2.48xlarge with `dot_product` and with `flash`.
2. The llama2-7b example needs a trn2.48xlarge. It does not fit on a trn2.3xlarge, even with
   bf16 weights. `llama2-7b.yml` is under `configs/models/deprecated/`, though the name still resolves.
3. Off GCP, every run logs harmless Goodput `DefaultCredentialsError` warnings;
   `enable_goodput_recording=false monitor_goodput=false` silences them.
