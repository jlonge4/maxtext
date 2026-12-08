"""On-device check: NKI flash attention fwd+bwd vs JAX dot-product reference (reference run on CPU in f32)."""
import sys, time
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, "tests/unit")
from maxtext.kernels.neuron import flash_attention as nf
from neuron_flash_attention_test import _reference_attention

print("devices", jax.devices())
cpu = jax.devices("cpu")[0]
dev = jax.devices()[0]
CASES = [
  # name, B, Hq, Hkv, S, D, dtype, window, packed
  ("mha_f32", 1, 2, 2, 256, 64, jnp.float32, 0, False),
  ("gqa_bf16", 1, 4, 2, 512, 128, jnp.bfloat16, 0, False),
  ("gqa_bf16_s2048", 1, 8, 4, 2048, 128, jnp.bfloat16, 0, False),
  ("swa_bf16", 1, 4, 2, 512, 64, jnp.bfloat16, 128, False),
  ("packed_bf16", 2, 4, 2, 256, 64, jnp.bfloat16, 0, True),
]
fails = 0
for name, B, Hq, Hkv, S, D, dt, win, packed in CASES:
  ks = jax.random.split(jax.random.key(0), 4)
  q = (jax.random.normal(ks[0], (B, Hq, S, D)) * D**-0.5).astype(dt)
  k = jax.random.normal(ks[1], (B, Hkv, S, D)).astype(dt)
  v = jax.random.normal(ks[2], (B, Hkv, S, D)).astype(dt)
  g = jax.random.normal(ks[3], (B, Hq, S, D)).astype(jnp.float32)
  seg = None
  if packed:
    seg = jnp.stack([jnp.repeat(jnp.array([1, 2, 3]), jnp.array([100, 60, 96]), total_repeat_length=S),
                     jnp.where(jnp.arange(S) < 200, 1, 0)])
  fn = lambda q, k, v, seg: nf.flash_attention(q, k, v, seg, sliding_window=win, simulate=False)
  loss = lambda q, k, v, seg: jnp.sum(fn(q, k, v, seg).astype(jnp.float32) * g)
  try:
    t0 = time.time()
    put = lambda x: None if x is None else jax.device_put(x, dev)
    out = jax.jit(fn)(put(q), put(k), put(v), put(seg)); out.block_until_ready()
    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(put(q), put(k), put(v), put(seg))
    jax.block_until_ready(grads)
    t1 = time.time()
    with jax.default_device(cpu):
      qc, kc, vc = (jax.device_put(x, cpu).astype(jnp.float32) for x in (q, k, v))
      sc = None if seg is None else jax.device_put(seg, cpu)
      gc = jax.device_put(g, cpu)
      ref = lambda q, k, v: _reference_attention(q, k, v, win, sc)
      rout = ref(qc, kc, vc)
      rgrads = jax.grad(lambda *a: jnp.sum(ref(*a) * gc), argnums=(0, 1, 2))(qc, kc, vc)
    rel = lambda a, r: float(np.linalg.norm(np.asarray(a, np.float32) - np.asarray(r)) / np.linalg.norm(np.asarray(r)))
    errs = {"out": rel(out, rout)} | {n: rel(a, r) for n, a, r in zip(("dq", "dk", "dv"), grads, rgrads)}
    tol = 1e-2 if dt == jnp.float32 else 2e-2
    ok = all(e < tol for e in errs.values()) and all(np.isfinite(np.asarray(x, np.float32)).all() for x in (out, *grads))
    fails += not ok
    print(f"{name}: {'PASS' if ok else 'FAIL'} tol={tol} " + " ".join(f"{n}={e:.2e}" for n, e in errs.items()) + f" compile+run={t1-t0:.1f}s", flush=True)
  except Exception as e:
    fails += 1
    import traceback; traceback.print_exc()
    print(f"{name}: ERROR {type(e).__name__}: {str(e)[:2000]}", flush=True)
print("DEVICE_FLASH_FAILS", fails)
