# GLM-5.3-Flash speculative decoding: it works

Measured 2026-09-02, M3 Max 128GB. First end-to-end speculative decoding on
GLM-5.3-Flash with its native MTP head.

Nothing could drive that head before: mlx-vlm's `sanitize()` drops every `mtp.*`
key at load, MTPLX has no `glm5_next` backend, and oMLX has no MLA speculative
path at all.

## Result

8K prompt, greedy, 64 tokens generated, model warmed before timing and AR
re-measured afterwards as a drift check.

| depth | AR tok/s | re-measured | speculative | ratio | acceptance | output vs AR |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 14.81 | 14.43 (2.5%) | **17.54** | **1.18x** | 0.909 | 64/64 identical |
| 2 | 14.30 | 14.20 (0.8%) | 16.51 | 1.15x | 0.750 | 64/64 identical |
| 3 | 13.64 | 13.52 (0.9%) | 14.23 | 1.04x | 0.714 | 64/64 identical |

Depth 1 wins. Rejection forces a replay (below), and that cost grows with depth
faster than the acceptance curve pays for it.

Live acceptance (0.909 / 0.750 / 0.714) closely tracks the static measurement
taken separately (0.841 / 0.726 / 0.629), which cross-validates both.

## How the rollback works

The obstacle was always the 34 linear-attention layers: their recurrent state
cannot be trimmed. The trick, from mlx-vlm#2127, is that those layers *replace*
their cache arrays rather than mutating them, so holding the previous
references is a free snapshot:

```python
snap = [("arrays", list(c.state), c.meta_state) if isinstance(c, ArraysCache)
        else ("trim", None, None) for c in cache]
```

Restoring rewinds past the whole verify, so the accepted tokens are replayed --
one extra forward per rejection. That replay is the reason depth 1 beats
depth 3, and it is measured here rather than assumed away.

The 11 sparse layers use `CacheList(KVCache, PoolingCache)`; both children are
trimmable, so those roll back with `trim()`.

**Verified as a primitive, not inferred:** after snapshot, a 3-wide verify,
restore and replay of 1 token, every cache matches a plain forward of the same
token -- 0/34 recurrent layers and 0/11 sparse layers mismatching.

## Three wrong turns worth recording

1. **Draft-cache drift.** The MTP cache was trimmed after drafting but never
   advanced over accepted tokens, so later drafts ran on stale context. Real
   bug, fixed, but not the cause of the divergence being chased.
2. **"CacheList trim is broken."** It is not. The comparison read the whole
   step-allocated `keys` buffer including positions past `offset`, which hold
   stale data from the rejected verify and are never read. Compare only
   `keys[..., :offset, :]`.
3. **"The model is not batch-invariant."** The test fed synthetic token ids,
   where the distribution is near-flat and 2% numerical noise flips argmax. On
   real text, argmax is stable with margins of 4-9 and output matches exactly.

Each was settled by testing the primitive rather than reasoning about the loop.

## Caveats

- **Not a production implementation.** ~200 lines, greedy only, single stream.
- **The ratio is probably a floor.** The loop calls `.item()` once per draft
  token, which penalises the speculative arm more than AR. On GLM-4.7-Flash,
  MTPLX's tuned loop reached 1.42x where the equivalent POC here managed 1.04x.
- **Absolute tok/s is understated** for the same reason; the oMLX server does
  ~20.7 tok/s on this model against this POC's ~14.5.
- Output identity was checked on one 8K prose prompt at 64 tokens. A short
  synthetic prompt diverged at token 40, at a low-confidence position -- the
  two paths differ by ~2.5% in logits, which only matters where the model is
  undecided.

## What it means for PR 3

The hard half is solved and demonstrated: the MTP head loads, drafts at 0.9
acceptance, and rolls back exactly. What remains is integration -- the loader
path, forge packaging (already works: all 59 `language_model.mtp.0.*` tensors
match `is_mtp_key`), tune evidence, and serving.

Script: `docs/glm53_spec.py`.
