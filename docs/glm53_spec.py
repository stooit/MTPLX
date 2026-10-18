"""GLM-5.3-Flash speculative decoding with its native MTP head.

No runtime can drive this head today: mlx-vlm's sanitize() drops every mtp.*
key, MTPLX has no glm5_next backend, and oMLX has no MLA speculative path. But
the head is present in the checkpoint (59 tensors) and accepts well -- 0.841 /
0.726 / 0.629 at positions 1-3, a gentle decay unlike GLM-4.7-Flash's cliff.

The obstacle is the 34 linear-attention layers, whose recurrent state cannot be
trimmed on rejection. They *replace* their cache arrays rather than mutating
them, so holding the previous references is a free snapshot -- the trick used
by mlx-vlm#2127. Restoring rewinds past the accepted tokens, so those are
replayed; that replay is a real cost and is measured here, not assumed away.

Correctness gate: greedy speculative decoding must emit exactly the same tokens
as greedy autoregressive decoding. If the rollback is wrong they diverge.

Usage: glm53_spec.py <model_dir> [depth] [n_tokens] [prompt_file]
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

MODEL = Path(sys.argv[1])
DEPTH = int(sys.argv[2]) if len(sys.argv) > 2 else 2
NTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 64
PROMPT_FILE = Path(sys.argv[4]) if len(sys.argv) > 4 else None

PROMPT = PROMPT_FILE.read_text() if PROMPT_FILE else (
    "The history of computing begins with mechanical calculation. Charles "
    "Babbage designed the analytical engine, and Ada Lovelace wrote the first "
    "algorithm intended for a machine. A century later, "
)


def build_mtp(LM, cfg):
    class MTPBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = LM.Glm5NextSparseAttention(cfg)
            self.mlp = LM.Glm5NextMoE(cfg)
            self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.post_attention_layernorm = nn.RMSNorm(
                cfg.hidden_size, eps=cfg.rms_norm_eps)

        def __call__(self, x, mask=None, cache=None):
            x = x + self.self_attn(self.input_layernorm(x), mask, cache)
            return x + self.mlp(self.post_attention_layernorm(x))

    class MTP(nn.Module):
        def __init__(self):
            super().__init__()
            self.enorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.hnorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.eh_proj = nn.Linear(cfg.hidden_size * 2, cfg.hidden_size, bias=False)
            self.block = MTPBlock()
            self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        def __call__(self, ids, prev_hidden, embed_tokens, cache=None):
            e = embed_tokens(ids)
            mixed = self.eh_proj(mx.concatenate(
                [self.enorm(e), self.hnorm(prev_hidden)], axis=-1))
            return self.norm(self.block(mixed, None, cache))

    return MTP()


def snapshot(cache):
    """Cheap snapshot: recurrent layers replace their arrays, so references do."""
    from mlx_vlm.models.cache import ArraysCache
    out = []
    for c in cache:
        if isinstance(c, ArraysCache):
            out.append(("arrays", list(c.state), c.meta_state))
        else:
            out.append(("trim", None, None))
    return out


def restore(cache, snap, appended):
    """Rewind to the pre-verify state: restore recurrent arrays, trim the rest."""
    from mlx_vlm.models.cache import ArraysCache
    for c, (kind, state, meta) in zip(cache, snap):
        if kind == "arrays":
            c.state = list(state)
            if meta is not None:
                c.meta_state = meta
        elif appended:
            c.trim(appended)


def main():
    from omlx.patches.mlx_vlm_glm5_next_compat import (
        apply_mlx_vlm_glm5_next_compat_patch as ap)
    ap()
    from mlx_vlm.models.glm5_next import language as LM
    from mlx_vlm.models.cache import CacheList, KVCache
    from mlx_lm.models.cache import PoolingCache
    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    model = load_model(MODEL, lazy=True, strict=False)
    raw = {}
    for f in sorted(glob.glob(str(MODEL / "*.safetensors"))):
        raw.update(mx.load(f))
    san = model.sanitize(dict(raw))          # drops mtp.*; read those from raw
    model.load_weights(list(san.items()), strict=False)
    mx.eval(model.parameters())
    lm, inner = model.language_model, model.language_model.model
    cfg, head = inner.config, lm.lm_head

    mtp = build_mtp(LM, cfg)
    w = {k.split(".mtp.0.", 1)[1]: v for k, v in raw.items() if ".mtp.0." in k}
    q = json.load(open(MODEL / "config.json")).get("quantization") or {}
    per = {k: v for k, v in q.items() if isinstance(v, dict)}

    def pred(path, mod):
        spec = per.get(f"language_model.mtp.0.{path}")
        if spec:
            return {"bits": spec["bits"], "group_size": spec["group_size"]}
        return f"{path}.scales" in w
    nn.quantize(mtp, group_size=q.get("group_size", 64), bits=q.get("bits", 2),
                class_predicate=pred)
    mtp.load_weights(list(w.items()), strict=False)
    mx.eval(mtp.parameters())
    print(f"loaded: base {len(san)} tensors, MTP {len(w)} tensors, depth {DEPTH}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True)
    ids = list(tok(PROMPT)["input_ids"])
    mk = next(getattr(o, "make_cache") for o in (model, lm, inner)
              if hasattr(o, "make_cache"))
    kp = mtp.block.self_attn.indexer.index_kpool
    print(f"prompt: {len(ids)} tokens\n", flush=True)

    def autoregressive():
        cache = mk()
        h = inner(mx.array([ids]), cache=cache)
        mx.eval(h)
        cur = int(mx.argmax(head(h[:, -1:]), axis=-1).item())
        out = [cur]
        t0 = time.perf_counter()
        while len(out) < NTOK:
            h = inner(mx.array([[cur]]), cache=cache)
            mx.eval(h)
            cur = int(mx.argmax(head(h[:, -1:]), axis=-1).item())
            out.append(cur)
        return out, len(out) / (time.perf_counter() - t0)

    def speculative(depth):
        cache = mk()
        mcache = CacheList(KVCache(), PoolingCache(kp))
        h = inner(mx.array([ids]), cache=cache)
        mx.eval(h)
        if len(ids) > 1:
            mx.eval(mtp(mx.array([ids[1:]]), h[:, :-1], inner.embed_tokens,
                        cache=mcache))
        cur = int(mx.argmax(head(h[:, -1:]), axis=-1).item())
        prev_h = h[:, -1:]
        out = [cur]
        drafted = accepted = replays = 0
        t0 = time.perf_counter()
        while len(out) < NTOK:
            drafts, dh, dt = [], prev_h, cur
            for _ in range(depth):
                dh = mtp(mx.array([[dt]]), dh, inner.embed_tokens, cache=mcache)
                mx.eval(dh)
                dt = int(mx.argmax(head(dh), axis=-1).item())
                drafts.append(dt)
            drafted += depth
            mcache.trim(depth)          # draft cache advanced; keep it in step

            snap = snapshot(cache)
            verify = [cur] + drafts
            vh = inner(mx.array([verify]), cache=cache)
            mx.eval(vh)
            truth = [int(x) for x in mx.argmax(head(vh), axis=-1)[0].tolist()]

            n_acc = 0
            for j in range(depth):
                if truth[j] != drafts[j]:
                    break
                n_acc += 1
            accepted += n_acc
            keep = n_acc + 1

            if keep < len(verify):
                # Rewind past the whole verify, then replay only what was kept.
                restore(cache, snap, len(verify))
                vh = inner(mx.array([verify[:keep]]), cache=cache)
                mx.eval(vh)
                replays += 1

            # Advance the draft cache over exactly the accepted tokens, so it
            # stays in step with the base cache. MTP consumes (h_i, t_{i+1}):
            # hidden vh[:, j] with the token the target actually produced there.
            mx.eval(mtp(mx.array([truth[:keep]]), vh[:, :keep],
                        inner.embed_tokens, cache=mcache))

            for j in range(keep):
                if len(out) < NTOK:
                    out.append(truth[j])
            cur = truth[keep - 1]
            prev_h = vh[:, keep - 1: keep]
        dt_s = time.perf_counter() - t0
        return out[:NTOK], len(out[:NTOK]) / dt_s, accepted / max(drafted, 1), replays

    autoregressive()          # discard: warms weights and kernels
    ar_toks, ar_rate = autoregressive()
    print(f"  autoregressive    : {ar_rate:6.2f} tok/s", flush=True)
    sp_toks, sp_rate, acc, replays = speculative(DEPTH)
    _, ar_rate2 = autoregressive()   # drift check: should match the first
    drift = abs(ar_rate2 - ar_rate) / ar_rate
    print(f"  AR re-measured    : {ar_rate2:6.2f} tok/s  (drift {drift:.1%}"
          f"{'' if drift < 0.05 else '  <- RUN SUSPECT'})", flush=True)
    n = min(len(ar_toks), len(sp_toks))
    agree = sum(1 for a, b in zip(ar_toks[:n], sp_toks[:n]) if a == b)
    first = next((i for i, (a, b) in enumerate(zip(ar_toks[:n], sp_toks[:n]))
                  if a != b), None)
    print(f"  speculative d={DEPTH}     : {sp_rate:6.2f} tok/s   "
          f"{sp_rate/ar_rate:.2f}x vs AR   acceptance {acc:.3f}  replays {replays}")
    print(f"  token agreement   : {agree}/{n} ({agree/n:.1%})"
          + ("" if first is None else f", first difference at {first}"))
    if first is not None:
        print(f"    AR  ...{ar_toks[max(0,first-3):first+3]}")
        print(f"    SPEC...{sp_toks[max(0,first-3):first+3]}")


if __name__ == "__main__":
    main()
