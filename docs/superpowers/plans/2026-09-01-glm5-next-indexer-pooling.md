# glm5_next indexer: widen the incremental-pooling guard past S == 1

**Status:** finding, measured and verified exact. No code written.
**Target:** follow-up PR to `Blaizzy/mlx-vlm`, after the MLA threshold PR.
**Scope:** one file, one guard. `glm5_next` only.

## The finding

`mlx_vlm/models/glm5_next/language.py:359` gates the indexer's incremental
pooling to `S == 1`:

```python
if (
    S == 1
    and cache is not None
    and getattr(cache, "_pool", None) is not None
    and getattr(cache, "_no_pad", False)
    and cache._pool[0].shape[0] == B
):
```

Its own comment says the path "turns the per-step pool cost from O(T) to
O(kpool)". Any speculative verify runs at S >= 2 and therefore falls back to
full O(T) pooling every step, even though the suffix logic recomputes from
`s0 = (t_prev // kpool) * kpool` and costs O(kpool + S) for any small S.

Same shape as the MLA guard we already fixed: an optimisation that is correct
over a range, gated to a single point.

## Evidence

`_pooled_states` timed directly, GLM-5.3-Flash config, M3 Max:

| context T | full   | suffix | saved |
|-----------|--------|--------|-------|
| 8192      | 1.004 ms | 0.47 ms | 2.1x |
| 32768     | 1.633 ms | 0.44 ms | 3.7x |
| 131072    | 4.795 ms | 0.39 ms | 12.2x |

Suffix cost is flat in T and identical at S = 1, 2, 4 (0.480 / 0.469 / 0.470 ms),
so widening the guard costs nothing. Per sparse layer, so roughly 52.7 ms ->
4.3 ms across 11 layers per verify step at 128k.

Exactness verified: pooling the whole sequence vs stable prefix + recomputed
suffix gives zero delta on pooled keys and identical indices, for S = 1, 2, 4, 8,
including a deliberately misaligned `t_prev = 8193`. Alignment holds because
`s0` is always a multiple of `kpool`.

Scripts: `~/bench/pool_cost.py`, `~/bench/pool_equiv.py` (M3 Max).

## What to build

1. Widen the `S == 1` condition to a small-S bound. The other three conditions
   (`_pool` present, `_no_pad`, batch-shape match) must be preserved as-is --
   they guard continuous batching, not decode width.
2. Confirm the concatenation of cached stable pools with the recomputed suffix
   holds for S > 1 in the real call path, not just in `_pooled_states`.
3. Add a test that a multi-token step and a sequence of single-token steps
   produce identical pooled state.

## Open questions

- What upper bound on S? The suffix cost is flat to S = 4; unmeasured beyond.
- Does the indexer's chunked query loop interact with the wider S?
- Upstream only. oMLX vendors a rewritten indexer with no incremental path at
  all, so this cannot be validated through oMLX 0.6.3.

## Why it is not in the current PRs

- Applies to `glm5_next` alone. mlx-lm's `deepseek_v32` indexer has no pooling
  (no `index_kpool`, no `_pooled_states`, no `_pool` cache), and no other
  mlx-lm model has a pooled indexer.
- Only matters above the bypass threshold (`T > index_topk`, i.e. raw context
  beyond 8192 at kpool 4) and only for S >= 2, so it is strictly a
  speculative-decoding, long-context change.
- Complements rather than overlaps the MLA threshold fix, which helps this
  model only *below* its top-k budget.
