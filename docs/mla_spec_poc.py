"""What an MLA speculative-decoding path would give oMLX.

oMLX gates every speculative path on architecture -- native MTP covers
qwen35_moe and qwen4_exp, DFlash covers qwen/gemma4/laguna -- so MLA models
(glm4_moe_lite, deepseek_v3/v32, kimi_linear, glm5_next) only ever decode one
token at a time. This is a minimal MTP speculative loop for one of them, to
show what the path is worth before anyone builds it properly.

GLM-4.7-Flash is the easy case: all 47 layers are full-attention MLA, so there
is no recurrent state and rejection is just cache.trim(). No tape, no snapshot.

Run it against a stock mlx-lm and a patched one to see why the absorbed-path
threshold matters: the verify step is the whole cost of speculating.

Usage: mla_spec_poc.py <mlx_lm_repo> <mtp_pack> [depth] [n_tokens]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO, PACK = sys.argv[1], sys.argv[2]
DEPTH = int(sys.argv[3]) if len(sys.argv) > 3 else 2
NTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 128
sys.path.insert(0, REPO)
sys.path.insert(0, str(Path.home() / "MTPLX"))

import mlx.core as mx  # noqa: E402

_PF = Path(sys.argv[5]) if len(sys.argv) > 5 else None
PROMPT = _PF.read_text() if _PF else (
    "Write a Python function that merges two sorted lists into one sorted "
    "list, then explain its time complexity and how it differs from calling "
    "sorted() on the concatenation.\n\n"
)


def main():
    import mlx_lm
    from mlx_lm.utils import load
    from mlx_lm.models.cache import make_prompt_cache
    from mtplx.glm_mtp_patch import inject_glm_mtp_support

    cap_src = (Path(REPO) / "mlx_lm/models/mla.py").read_text()
    arm = "patched" if "max_absorbed_queries" in cap_src else "stock"
    print(f"mlx_lm: {Path(mlx_lm.__file__).parent.parent}  [{arm}]")

    model, tok = load(PACK)
    config = json.load(open(Path(PACK) / "config.json"))
    if not inject_glm_mtp_support(model, PACK, config):
        raise SystemExit("no MTP head found in this pack")
    layer0 = model.model.layers[0].self_attn
    print(f"MTP head attached; absorbed cap = "
          f"{getattr(layer0, '_max_absorbed', 1)}\n", flush=True)

    prompt = mx.array(tok.encode(PROMPT))
    print(f"prompt: {prompt.size} tokens", flush=True)

    def autoregressive():
        cache = make_prompt_cache(model)
        logits, hidden = model(prompt[None], cache=cache, return_hidden=True)
        mx.eval(logits, hidden)
        cur = int(mx.argmax(logits[:, -1], axis=-1).item())
        n, t0 = 0, time.perf_counter()
        while n < NTOK:
            logits, hidden = model(mx.array([[cur]]), cache=cache, return_hidden=True)
            mx.eval(logits)
            cur = int(mx.argmax(logits[:, -1], axis=-1).item())
            n += 1
        return n / (time.perf_counter() - t0), n

    def speculative(depth):
        cache = make_prompt_cache(model)
        mtp_cache = make_prompt_cache(model)
        logits, hidden = model(prompt[None], cache=cache, return_hidden=True)
        mx.eval(logits, hidden)
        cur = int(mx.argmax(logits[:, -1], axis=-1).item())
        h = hidden[:, -1:]

        emitted = drafted = accepted = 0
        t0 = time.perf_counter()
        while emitted < NTOK:
            # Draft `depth` tokens by chaining the MTP head on its own output.
            drafts, dh, dt = [], h, cur
            for _ in range(depth):
                dlogits, dh = model.mtp_forward(
                    dh, mx.array([[dt]]), mtp_cache=mtp_cache, return_hidden=True
                )
                mx.eval(dlogits, dh)
                dt = int(mx.argmax(dlogits[:, -1], axis=-1).item())
                drafts.append(dt)
            drafted += depth

            # Verify: one forward over the current token plus every draft, so
            # position j gives the target's opinion of draft j and the final
            # position supplies the bonus token when all drafts are accepted.
            verify = [cur] + drafts
            vlogits, vhidden = model(
                mx.array([verify]), cache=cache, return_hidden=True
            )
            mx.eval(vlogits, vhidden)
            truth = [int(x) for x in mx.argmax(vlogits[0], axis=-1).tolist()]

            n_acc = 0
            for j in range(depth):
                if truth[j] != drafts[j]:
                    break
                n_acc += 1
            accepted += n_acc

            # Keep n_acc+1 positions; roll the rest back. Pure MLA, so a trim
            # is the entire rollback -- no recurrent state to restore.
            keep = n_acc + 1
            if (over := (depth + 1) - keep) > 0:
                for c in cache:
                    c.trim(over)
                for c in mtp_cache:
                    c.trim(over)
            emitted += keep
            cur = truth[n_acc]
            h = vhidden[:, n_acc : n_acc + 1]

        dt_s = time.perf_counter() - t0
        return emitted / dt_s, emitted, accepted / max(drafted, 1)

    ar, n = autoregressive()
    print(f"  autoregressive   : {ar:6.2f} tok/s ({n} tokens)", flush=True)
    sp, n, acc = speculative(DEPTH)
    print(f"  speculative d={DEPTH}    : {sp:6.2f} tok/s ({n} tokens, "
          f"acceptance {acc:.3f})   {sp/ar:.2f}x vs AR", flush=True)


if __name__ == "__main__":
    main()
