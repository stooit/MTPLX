# What an MLA speculative path would give oMLX

A proof of concept, measured 2026-09-02 on an M3 Max 128GB.

## The situation today

oMLX gates every speculative path on architecture:

| path | architectures |
|---|---|
| native MTP | `mlx_vlm_mtp` → qwen35_moe; `mlx_vlm_qwen4_exp_compat` → qwen4_exp |
| DFlash draft | `is_qwen` / `is_gemma4` / `is_laguna` (`engine/dflash.py:89-93`) |

Nothing covers MLA: `glm4_moe_lite`, `deepseek_v3`, `deepseek_v32`,
`kimi_linear`, or the vendored `glm5_next`. Those models only ever decode one
token at a time.

## Why the path is cheap for pure-MLA models

GLM-4.7-Flash has 47 full-attention MLA layers and no recurrent state, so
rejecting a draft is a cache trim. That is the entire rollback:

```python
keep = accepted + 1
if (over := (depth + 1) - keep) > 0:
    for c in cache:
        c.trim(over)
```

No tape, no snapshot, no state restore. Contrast GLM-5.3-Flash, whose 34
linear-attention layers hold recurrent state and need real machinery.

`docs/mla_spec_poc.py` is a complete working loop in ~120 lines: draft with the
MTP head, verify in one forward, accept the matching prefix, trim.

## The measurement

GLM-4.7-Flash 4-bit with its MTP head, 7,865-token prompt, greedy, 96 tokens
generated. Two checkouts of mlx-lm at the same commit, selected via `sys.path`.

| | stock mlx-lm | with the MLA threshold fix |
|---|---:|---:|
| autoregressive | 47.40 tok/s | 45.76 tok/s |
| speculative, depth 1 | **2.95 tok/s (0.06×)** | **47.67 tok/s (1.04×)** |
| depth 2 | 3.92 tok/s (0.09×) | 41.04 tok/s (0.94×) |

**Speculative decode is 16.2× faster with the fix** (2.95 → 47.67), and moves
from 16× *slower* than plain decoding to beating it.

The reason is the verify step. mlx-lm selects MLA's absorbed path only at
`L == 1`, so every verify expands the whole cached latent instead — a cost that
grows with context. At 8K that is 363.7 ms per verify against 3.3 ms patched.
See ml-explore/mlx-lm#1817.

## Two caveats

1. **This POC's drafting is naive.** Acceptance is 0.391; MTPLX's tuned drafter
   reaches 0.90 on the same model and gets 1.39× rather than 1.04×. The 1.04×
   here is a floor.
2. **Absolute tok/s is understated** in both arms -- the loop syncs per token
   and requests hidden states. The ratios are sound; the absolute rates are not
   a serving benchmark.

## Suggested order for oMLX

1. **Bump the mlx-lm pin** once #1817 lands. Currently pinned to commit
   `ab1806e8` (v0.31.3) in `pyproject.toml`. One line, and it arms the fix for
   every mlx-lm-sourced MLA model.
2. **Then add an MLA speculative path.** Pure-MLA models are the cheap first
   case, for the reason above.
3. oMLX also carries two copies of the same `L == 1` guard in its own tree --
   `patches/glm_moe_dsa/deepseek_v32.py:559,569` and the vendored
   `glm5_next/language.py:673,683` -- which matter once (2) exists.

Doing (2) before (1) would ship a 16× regression at long context.
