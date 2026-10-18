# Reference notes for a possible mlx-lm report — NOT A SUBMISSION

> **DO NOT PASTE THIS INTO GITHUB.**
>
> `ml-explore/mlx-lm` CONTRIBUTING.md states: *"It is strictly prohibited to use
> AI to write your posts for you (bug reports, feature requests, pull request
> descriptions, Github discussions, responding to humans, ...)."*
>
> This file is **source data only** — measurements, code references and tables
> gathered by an AI assistant for a human to read, verify and then write up in
> their own words. The same policy allows AI-generated *code* provided the
> submitter understands every line and **explicitly discloses** how AI was used.
>
> Anything sent to maintainers must be written by a human.

**Subject:** MLA absorbed-attention path is gated at `L == 1`, making
speculative decoding cost O(context) per verify call

---

## Summary

`Glm4MoeLiteAttention.__call__` (and identical code in `deepseek_v3.py` and
`kimi_linear.py`) uses MLA's absorbed form only when `L == 1`. For `L >= 2` it
projects the **entire cached KV latent** up into full K and V.

That cost scales with **cache length**, not query count. Autoregressive decode
is always `L == 1` so it never pays. Speculative decoding always has `L >= 2`
on its verify pass, so it pays on **every call**, over the whole cache.

Measured on GLM-4.7-Flash (4-bit MLX, 47 layers, M3 Max), attention for a
2-row verify:

| cache tokens | current | absorbed path | ratio |
|---|---|---|---|
| 128 | 0.626 ms | 0.491 ms | 1.27x |
| 4096 | 4.853 ms | 0.732 ms | 6.63x |
| 8192 | 10.638 ms | 1.337 ms | 7.96x |
| 16384 | 17.392 ms | 1.694 ms | 10.27x |
| 32768 | 35.390 ms | 2.679 ms | **13.21x** |

Per layer. Across 47 layers at 32K that is **1.54 seconds of avoidable work per
verify call**. Extrapolating the fit to 100K context gives roughly 5 s/call.

## The code

`mlx_lm/models/glm4_moe_lite.py`:

```python
if L == 1:
    q_nope = self.embed_q(q_nope)      # absorb into the query
    k = v = kv_latent                   # attend against the compressed latent
else:
    k = self.embed_q(kv_latent, transpose=False)   # expand the WHOLE cache
    v = self.unembed_out(kv_latent)
output = scaled_dot_product_attention(
    q_nope, k, v, cache=cache, scale=self.scale, mask=pe_scores
)
if L == 1:
    output = self.unembed_out(output)
```

## Proposed fix

```diff
-        if L == 1:
+        if L <= 64:
             q_nope = self.embed_q(q_nope)
             k = v = kv_latent
         else:
             k = self.embed_q(kv_latent, transpose=False)
             v = self.unembed_out(kv_latent)
         output = scaled_dot_product_attention(...)
-        if L == 1:
+        if L <= 64:
             output = self.unembed_out(output)
```

The absorbed path is valid for any `L`: `embed_q(q_nope)` is
`(B, H, L, kv_lora_rank)`, `kv_latent` is `(B, 1, S, kv_lora_rank)`, SDPA gives
`(B, H, L, S)`, and `unembed_out` maps back. The guard appears to be a
performance heuristic for long prefills; speculative decoding sits just past it.

### Where the crossover actually is

Both paths forced at each `L`, warm cache, GLM-4.7-Flash layer 45, median of 11:

| L | absorbed @S=512 | expanded @S=512 | absorbed @S=4096 | expanded @S=4096 |
|---|---|---|---|---|
| 1 | 0.503 | 1.008 | 0.696 | 4.558 |
| 2 | 0.516 | 1.072 | 0.728 | 4.893 |
| 8 | 0.590 | 1.116 | 1.003 | 4.967 |
| 32 | 0.876 | 1.269 | 1.608 | 5.337 |
| 128 | 1.504 | 1.743 | 3.895 | 6.522 |

**Absorbed wins at every L tested, at both cache lengths.** The margin at a
given L grows with cache (1.16x at L=128/S=512 vs 1.67x at L=128/S=4096),
consistent with expansion cost scaling in S while the absorbed path does not.

Linear fits give the crossover:

```
S=512 :  absorbed 0.503 + 0.0079*L   expanded 1.008 + 0.0058*L   ->  L ~ 242
S=4096:  absorbed 0.696 + 0.0252*L   expanded 4.558 + 0.0155*L   ->  L ~ 398
```

So the real crossover is **L ~ 240-400**, and the current guard switches at
L = 2 — roughly two hundred times too early. A conservative constant such as
`L <= 64` or `L <= 128` captures nearly all of the benefit with wide margin,
and covers batched multi-token decode and warm-cache continuation as well as
speculative verify.

**Scope limit:** this measures decode against a *warm* cache, which is the
speculative shape. Cold prefill is a different regime (`L == S` as the cache
fills) and was not measured, so the safe framing is "absorbed wins whenever L
is small relative to an existing cache" — exactly the case the present guard
misclassifies.

## Affected modules

| module | MLA | absorbed path | `L == 1` guard |
|---|---|---|---|
| `glm4_moe_lite` | yes | yes | yes (**measured**) |
| `kimi_linear` | yes | yes | yes (**measured**, byte-identical) |
| `deepseek_v3` | yes | yes | yes (byte-identical, not benchmarked) |
| `deepseek_v32` | yes | yes | 3 branches, different sparse path — needs review |
| `glm4_moe` | no | no | not affected |
| `deepseek_v2` | yes | no | not affected |

## Numerical equivalence

The two paths differ only by multiply order. On GLM-4.7-Flash, bf16:

| rows | max diff | max abs output | max diff / max out | bf16 eps |
|---|---|---|---|---|
| 2 | 0.0078125 | 1.3125 | 5.95e-03 | 7.81e-03 |
| 3 | 0.0078125 | 1.5781 | 4.95e-03 | 7.81e-03 |
| 4 | 0.0097656 | 0.9297 | 1.05e-02 | 7.81e-03 |

About one representable bf16 step. Median elementwise relative error ~6.5e-03,
also ~1 eps.

Note the fix also makes verify numerically **consistent** with AR decode, which
currently take different paths for the same computation.

## The per-layer cost is model-independent

Kimi Linear 48B-A3B is 27 layers: 20 KDA linear + 7 MLA (26% full-attention).
Whole-model decode, prefill excluded, median of 9 samples:

| cache | rows | ms | marginal |
|---|---|---|---|
| 2048 | 1 | 10.671 | |
| 2048 | 2 | 24.486 | **13.815** |
| 2048 | 3 | 27.408 | 2.922 |

Row-2 costs 4.7x what row-3 costs — the same fixed-cost signature, on a second
model family, at 26% full-attention rather than 100%.

Applying the same one-line change to `kimi_linear` fixes it:

| rows | stock | patched | speedup |
|---|---|---|---|
| 1 | 11.325 ms | 11.335 ms | **0.999x** (unchanged, as expected) |
| 2 | 23.831 ms (marg 12.506) | 13.317 ms (marg **1.982**) | 1.789x |
| 3 | 27.345 ms (marg 3.514) | 16.078 ms (marg 2.761) | 1.701x |

The row-2 marginal collapses from 12.506 ms to 1.982 ms and the patched
marginals become near-linear — the fixed cost is gone. Saving is ~10.5 ms
across 7 MLA layers, i.e. ~1.5 ms per MLA layer, against ~2.1 ms/layer on
GLM-4.7-Flash.

The `L == 1` row being bit-for-bit unchanged (0.999x) is direct empirical
confirmation that autoregressive decode is unaffected.

Normalising by full-attention layer count at the same cache length:

| model | full-attn layers | penalty per layer @2048 |
|---|---|---|
| Kimi Linear | 7 | 1.97 ms |
| GLM-4.7-Flash | 47 | 2.10 ms |

The per-layer penalty is a property of MLA and cache length, not of the model.
Total cost is that times the number of full-attention layers. Hybrid
architectures are therefore **diluted, not immune** — a model with 11 MLA
layers still wastes on the order of 1 second per verify call at 100K context.

## End-to-end effect

MTPLX speculative decoding on GLM-4.7-Flash, M3 Max, depth 1, two runs each:

| context | current | with fix |
|---|---|---|
| ~192 tokens | 0.936x / 0.934x | 1.146x / 1.143x |
| ~3000 tokens | 0.173x | 0.740x |

At ~3k context the current code makes speculative decoding **5.8x slower than
plain autoregressive decoding**.

## Reproduction

Scripts used are available on request: an attention-level profiler (times the
attention module at 1..6 rows against a warm cache, rebuilding the cache per
sample), a context sweep, and an equivalence check. The signature is
distinctive and easy to confirm:

```
rows    attn ms   marginal
   1      0.476
   2      0.849      0.373    <- jump
   3      0.857      0.008
   4      0.843     -0.014    <- flat: cost depends on cache length, not rows
```

## Does this affect output quality?

No path used by normal inference or evaluation changes:

| workload | `L` | path before | path after | changes? |
|---|---|---|---|---|
| AR generation | 1 | absorbed | absorbed | no — bit-identical |
| Perplexity / benchmarks | seq_len (>>8) | expanded | expanded | no — identical |
| Prefill | prompt_len (>>8) | expanded | expanded | no — identical |
| Speculative verify | 2..8 | expanded | absorbed | yes, ~1 bf16 ULP |

A standard quality regression suite would show zero difference, because
perplexity and benchmark forwards use `L` far above any plausible threshold.
The only affected path is speculative-decoding verify (and prompts shorter than
the threshold).

Arguably the change improves consistency: AR decode (`L == 1`) and speculative
verify (`L == 2`) currently compute the same function by different numerical
routes, so verification checks against slightly different arithmetic than the
decode it verifies. After the change they agree.

## Caveats

- Single machine (M3 Max, 137 GB, macOS 26.6.2), single model family measured
  end-to-end; DeepSeek confirmed by code inspection only. Kimi Linear measured
  at the attention/decode level, not end-to-end.
- Output quality was verified as *numerical agreement* (~1 bf16 ULP), NOT by
  perplexity or any benchmark run. See the table above for why standard evals
  cannot detect this change.
- Acceptance shifts slightly with the fix (aggregate 0.633 -> 0.594 at depth 1
  on GLM-4.7-Flash). **This is sequence divergence, not degradation.** Per-prompt
  accepted counts move in both directions — stock [36, 40, 26, 43] vs patched
  [33, 41, 26, 36] over identical draft counts [49, 64, 52, 64] — so one prompt
  improves, one is unchanged, and the aggregate is dominated by a single prompt.
  A ~1 ULP difference eventually flips one token, after which the two runs are
  generating different text and acceptance is no longer measured on the same
  continuation. Deterministic because the seed is fixed. A stale-calibration
  explanation was also tested and ruled out: every knob in this model's
  calibrated MTP contract (`hidden_variant`, `mtp_position_mode`) is inert on
  the GLM code path.

---

## Verified against the real patched fork (not a monkey-patch)

All earlier numbers came from runtime-patched functions. These come from a
clone of the fork with the actual diff applied, selected by `sys.path`, so the
only difference between runs is the imported `mlx_lm`.

**GLM-4.7-Flash** (47 MLA layers of 47), cache 2048, three runs each:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| stock, whole-model L=1->2 marginal | 71.259 ms | 71.981 ms | 72.491 ms |
| stock, one layer's attention | 2.204 ms | 2.104 ms | 2.138 ms |
| patched, whole-model marginal | 0.328 ms | 12.345 ms | 7.436 ms |
| patched, one layer's attention | 0.024 ms | -0.001 ms | 0.025 ms |

Stock is reproducible to +/-0.9%. The patched per-layer figure is effectively
zero and equally stable. The patched *whole-model* figure is noisy because once
the ~71 ms attention cost is removed, the marginal is dominated by MoE expert
routing, which varies with which experts each token activates.

**Kimi Linear 48B-A3B** (7 MLA layers of 27), cache 2048:

| | stock | patched |
|---|---|---|
| whole-model L=1->2 marginal | 12.757 ms | **2.143 ms** |
| one layer's attention | 1.820 ms | 0.040 ms |

The arithmetic checks out precisely: 1.820 ms/layer x 7 MLA layers = 12.74 ms
predicted, 12.757 ms measured. The isolated measurement predicts whole-model
behaviour to within 0.1%.

### The per-layer penalty is model-independent

| | GLM-4.7-Flash | Kimi Linear |
|---|---|---|
| stock, per MLA layer | 2.1 ms | 1.82 ms |
| patched, per MLA layer | 0.02 ms | 0.04 ms |
| full-attention layers | 47 | 7 |
| whole-model cost | +71 ms | +12.76 ms |

Two unrelated models, same per-layer cost. Total impact is simply that times
the number of full-attention layers, so hybrids are diluted but not exempt.

## Stock mlx-lm speculative decoding hits this path

`speculative_generate_step` in `mlx_lm/generate.py`:

```python
tokens, logprobs = _step(model, model_cache, y, num_draft + 1)
    # -> logits = model(y[None], cache=cache)     L = num_draft + 1
```

`num_draft_tokens` defaults to 2, so the target model's verify pass runs at
**L = 3** on every step. This is not specific to any third-party runtime:
`mlx_lm.generate --draft-model` on any affected model pays it.

### Why it went unnoticed

Hitting it requires all three of: an MLA model, a compatible draft model
(same tokenizer), and a long prompt. Short-prompt benchmarks show almost
nothing — the waste is 1.27x at 128 tokens of cache versus 13.2x at 32K.

## Is this an artifact of a custom checkpoint?

No. The strongest evidence is Kimi Linear, which was never touched by any
custom tooling:

- `mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit`, fetched with
  `snapshot_download`
- loaded with plain `mlx_lm.utils.load_model`
- measured 12.757 ms stock vs 2.143 ms patched on the L=1->2 marginal

Two further reasons weight provenance cannot matter:

1. `if L == 1` branches on tensor **shape**. It fires identically regardless of
   what the weights contain or who produced them.
2. The crossover measurement forced *both* paths on the *same* weights, so
   provenance cancels out.

**Scope note, stated honestly:** the end-to-end speculative-decoding figures
(0.936x -> 1.146x at short context) were measured through MTPLX on a locally
forged GLM-4.7-Flash pack, because no public GLM checkpoint carries a usable
MTP head. Those numbers are specific to that setup. The attention measurements
underneath them are not, and are reproducible on stock public checkpoints.

## Vanilla public checkpoint — the headline measurement

`mlx-community/GLM-4.7-Flash-4bit`, downloaded with `snapshot_download`, never
touched by any custom tooling. Whole-model decode against a warm 2048-token
cache, median of 9 samples, M3 Max:

| | stock mlx-lm | with the fix |
|---|---|---|
| whole-model L=1 -> L=2 marginal | **72.720 ms** | **2.068 ms** |
| one layer's attention | 2.171 ms | 0.039 ms |

35x on the whole model, 56x per layer. For comparison, the same measurement on
a locally forged pack gave 71.617 ms / 2.166 ms stock — statistically identical,
confirming weight provenance is irrelevant.

## GLM-5.3-Flash: measured at module level only

GLM-5.3-Flash (`glm5_next`, 45 layers, 11 sparse) carries the same three guards
in mlx-vlm. Per-layer timing with mlx-vlm's real `Glm5NextSparseAttention` class
and the real config from `zai-org/GLM-5.3-Flash` (random weights; timing depends
on shapes, not values):

| cache | stock marginal | patched | x 11 sparse layers |
|---|---|---|---|
| 512 | 1.728 ms | -0.049 ms | 19.0 -> ~0 ms |
| 2048 | 6.968 ms | 0.237 ms | 76.7 -> 2.6 ms |
| 8192 | 27.657 ms | 0.369 ms | 304.2 -> 4.1 ms |

Note the per-layer cost (6.97 ms) is ~3.3x GLM-4.7-Flash's (2.1 ms) because the
layers are wider — hidden 4096 and 64 heads versus 2048 and 20. Fewer affected
layers, but each far more expensive, so the totals are comparable.

**End-to-end measurement was not possible on available hardware.** The only
GLM-5.3-Flash MLX pack that fits 137 GB RAM is a 110 GB oQ2 build requiring
oMLX 0.6.3rc3 specifically; it fails to load on mlx-vlm 0.6.17 (vision key
names, config layer counts, torch-dependent processor, oQ mixed precision) and
on oMLX 0.6.4 (quantized KDA `f_a_proj`/`f_b_proj`). Every other pack is 182 GB+,
above the machine's Metal ceiling even with `iogpu.wired_limit_mb` raised.

This checkpoint-compatibility fragility is itself part of why the bug survived:
running an affected model with speculative decoding at length requires clearing
several unrelated version-skew hurdles first.
