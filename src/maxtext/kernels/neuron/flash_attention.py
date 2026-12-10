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

"""NKI flash attention for AWS Neuron (Trainium).

Wraps the nki-library prefill attention kernel (`attention_cte`) and its flash-attention backward
(`attention_bwd`) in a `jax.custom_vjp`. On Neuron devices the `nki.jit` kernels lower to Neuron custom
calls; elsewhere (`simulate=True`) they run in the NKI simulator through `jax.pure_callback`, which
lets the full training path be tested on CPU.

Layouts: q is (batch, q_heads, seq, head_dim) and k/v are (batch, kv_heads, seq, head_dim). Attention
is causal with logits scale 1.0 (MaxText folds 1/sqrt(head_dim) into the query projection). Packed
sequences are supported by turning segment ids into per-token key bounds.
"""

import functools
import inspect
import threading
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

# attention_cte processes queries in groups of 128 and caches softmax stats per group.
_Q_GROUP = 128
_MAX_HEAD_DIM = 128
# The NKI simulator keeps global backend state, but XLA runs per-device callbacks concurrently.
_SIMULATOR_LOCK = threading.Lock()


def unsupported_reason(q_shape: tuple[int, ...], kv_shape: tuple[int, ...]) -> str | None:
  """Returns why the NKI kernels cannot handle these (batch, heads, seq, head_dim) shapes, or None."""
  _, num_q_heads, q_len, head_dim = q_shape
  _, num_kv_heads, kv_len, _ = kv_shape
  if q_len != kv_len:
    return f"query and key/value lengths must match, got {q_len} and {kv_len}"
  if q_len % _Q_GROUP:
    return f"sequence length must be a multiple of {_Q_GROUP}, got {q_len}"
  if head_dim > _MAX_HEAD_DIM:
    return f"head_dim must be at most {_MAX_HEAD_DIM}, got {head_dim}"
  if num_q_heads % num_kv_heads:
    return f"query heads ({num_q_heads}) must be a multiple of key/value heads ({num_kv_heads})"
  return None


def segment_bounds(segment_ids):
  """Returns the [start, end) key range of each token's segment as float32 (batch, seq) arrays."""
  seq = segment_ids.shape[-1]
  pos = jnp.arange(seq)
  boundary = segment_ids[:, 1:] != segment_ids[:, :-1]
  edge = jnp.ones_like(segment_ids[:, :1], dtype=bool)
  start = jax.lax.cummax(jnp.where(jnp.concatenate([edge, boundary], axis=1), pos, 0), axis=1)
  end = jax.lax.cummin(
      jnp.where(jnp.concatenate([boundary, edge], axis=1), pos + 1, seq),
      axis=1,
      reverse=True,
  )
  return start.astype(jnp.float32), end.astype(jnp.float32)


def _kernels():
  # pylint: disable=import-outside-toplevel
  from nkilib_src.nkilib.core.attention import attention_bwd, attention_cte

  return attention_cte.attention_cte, attention_bwd.attention_bwd


def positional_kernel_args(
    kernel: Callable,
    args: tuple[object, ...],
    array_kwargs: dict[str, object],
    static_kwargs: dict[str, object],
) -> list[object]:
  """Binds provided kernel arguments into the positional order required by NKI's JAX frontend."""
  parameters = list(inspect.signature(kernel).parameters.values())
  given = dict(zip((parameter.name for parameter in parameters), args)) | array_kwargs | static_kwargs
  last = max(i for i, parameter in enumerate(parameters) if parameter.name in given)
  positional = []
  for parameter in parameters[: last + 1]:
    if parameter.name in given:
      positional.append(given[parameter.name])
    elif parameter.default is not inspect.Parameter.empty:
      positional.append(parameter.default)
    else:
      raise TypeError(f"Missing required NKI kernel argument {parameter.name!r} before the last provided argument.")
  return positional


def _call(kernel, out_shapes, args, array_kwargs, *, simulate: bool, **static_kwargs):
  """Runs an NKI kernel as a Neuron custom call, or in the NKI simulator on other backends.

  `args` and `array_kwargs` are traced arrays; `static_kwargs` are compile-time kernel options.
  """
  if not simulate:
    # nki's JAX frontend only forwards positional arrays to the custom call; an array passed by
    # keyword becomes a primitive parameter, which fails to hash under tracing. So pass every
    # argument positionally, in the kernel's signature order, up to the last one given.
    positional = positional_kernel_args(kernel, args, array_kwargs, static_kwargs)
    outs = kernel(*positional)
    return tuple(outs) if isinstance(outs, (tuple, list)) else (outs,)

  import nki  # pylint: disable=import-outside-toplevel

  names = tuple(array_kwargs)

  def host(*arrays):
    arrays = [np.ascontiguousarray(a) for a in arrays]
    positional, keyword = arrays[: len(args)], dict(zip(names, arrays[len(args) :]))
    with _SIMULATOR_LOCK:
      outs = nki.simulate(kernel)(*positional, **keyword, **static_kwargs)
    outs = outs if isinstance(outs, (tuple, list)) else (outs,)
    return tuple(np.asarray(o).astype(s.dtype).reshape(s.shape) for o, s in zip(outs, out_shapes))

  return jax.pure_callback(host, tuple(out_shapes), *args, *array_kwargs.values())


def _forward(q, k, v, bound_min, bound_max, sliding_window, simulate):
  """Runs attention_cte; returns the output and the log-sum-exp in attention_bwd's layout."""
  batch, num_q_heads, seq, head_dim = q.shape
  num_kv_heads = k.shape[1]
  num_groups = seq // _Q_GROUP
  attention_cte, _ = _kernels()
  bounds = {}
  if bound_min is not None:
    # attention_cte folds heads into its batch axis, so each head gets its example's bounds.
    bounds = {
        "bound_min": jnp.repeat(bound_min, num_q_heads, axis=0)[..., None],
        "bound_max": jnp.repeat(bound_max, num_q_heads, axis=0)[..., None],
    }
  stats = jax.ShapeDtypeStruct((batch * num_q_heads, _Q_GROUP, num_groups), jnp.float32)
  out, neg_max, sum_recip = _call(
      attention_cte,
      (
          jax.ShapeDtypeStruct((batch * num_q_heads, seq, head_dim), q.dtype),
          stats,
          stats,
      ),
      (
          q.reshape(batch * num_q_heads, seq, head_dim),
          jnp.swapaxes(k.reshape(batch * num_kv_heads, seq, head_dim), 1, 2),
          v.reshape(batch * num_kv_heads, seq, head_dim),
      ),
      bounds,
      simulate=simulate,
      scale=1.0,
      causal_mask=True,
      sliding_window=sliding_window or None,
      cache_softmax=True,
  )
  # Row i of query group g sits at position g * 128 + i; attention_bwd takes this layout as-is.
  lse = (-neg_max - jnp.log(sum_recip)).reshape(batch, num_q_heads, _Q_GROUP, num_groups)
  return out.reshape(q.shape), lse


# `sliding_window` and `simulate` are static configuration, not differentiable inputs.
@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def _flash_attention(q, k, v, bound_min, bound_max, sliding_window, simulate):
  return _forward(q, k, v, bound_min, bound_max, sliding_window, simulate)[0]


def _flash_attention_fwd(q, k, v, bound_min, bound_max, sliding_window, simulate):
  out, lse = _forward(q, k, v, bound_min, bound_max, sliding_window, simulate)
  return out, (q, k, v, out, lse, bound_min, bound_max)


def _flash_attention_bwd(sliding_window, simulate, residuals, d_out):
  """Runs attention_bwd; bounds get no gradient."""
  q, k, v, out, lse, bound_min, bound_max = residuals
  _, attention_bwd = _kernels()

  def to_kernel(x):
    # attention_bwd takes and returns (batch, heads, head_dim, seq), with all inputs in one dtype.
    return jnp.swapaxes(x, 2, 3).astype(q.dtype)

  bounds = {} if bound_min is None else {"bound_min": bound_min, "bound_max": bound_max}
  dq, dk, dv = _call(
      attention_bwd,
      tuple(jax.ShapeDtypeStruct(to_kernel(x).shape, q.dtype) for x in (q, k, v)),
      tuple(to_kernel(x) for x in (q, k, v, out, d_out)) + (lse,),
      bounds,
      simulate=simulate,
      use_causal_mask=True,
      mixed_precision=q.dtype != jnp.float32,
      softmax_scale=1.0,
      sliding_window=sliding_window or None,
  )
  return (
      jnp.swapaxes(dq, 2, 3).astype(q.dtype),
      jnp.swapaxes(dk, 2, 3).astype(k.dtype),
      jnp.swapaxes(dv, 2, 3).astype(v.dtype),
      None,
      None,
  )


_flash_attention.defvjp(_flash_attention_fwd, _flash_attention_bwd)


def flash_attention(q, k, v, segment_ids=None, *, sliding_window: int = 0, simulate: bool = False):
  """Causal NKI flash attention: q (B, Hq, S, D), k/v (B, Hkv, S, D) -> (B, Hq, S, D).

  `segment_ids` (B, S) restricts each token to keys in its own packed segment.
  """
  reason = unsupported_reason(q.shape, k.shape)
  if reason is not None:
    raise ValueError(f"NKI flash attention: {reason}.")
  bound_min, bound_max = (None, None) if segment_ids is None else segment_bounds(segment_ids)
  return _flash_attention(q, k, v, bound_min, bound_max, sliding_window, simulate)
