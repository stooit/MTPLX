# Design — Native MTP for GLM (`glm4_moe_lite` → `glm5_next`)

Date: 2026-08-31
Status: approved for planning
Target: upstream PRs to `youssofal/MTPLX`
Branch: `feat/glm5-next-mtp`

---

## 1. Goal

Give MTPLX native multi-token-prediction speculative decoding for
GLM-5.3-Flash (`model_type: glm5_next`).

The work is built locally in full, proven on real checkpoints, and then
submitted as four stacked upstream PRs opened together. PRs 1 and 2 build and
prove the GLM MTP path on a small model that fits current hardware. PR 3
extends that proven path to `glm5_next`. See §4 "Submission model".

## 2. Findings that shape the design

These were established by reading the repository at `2.10.1` and by querying
the Hugging Face API. They are the reason the plan takes the shape it does.

### 2.1 No GLM MLX checkpoint on Hugging Face retains its MTP layer

Every GLM MoE source checkpoint declares `num_nextn_predict_layers: 1` and
ships the MTP layer as one extra decoder layer at index `num_hidden_layers`.
Every public MLX conversion keeps the config field and drops the weights.

| Repository | Size | MTP tensors |
|---|---|---|
| `zai-org/GLM-4.7-Flash` | 62.4 GB | `model.layers.47.eh_proj.weight` present |
| `zai-org/GLM-4.5-Air` | 220.9 GB | `model.layers.46.eh_proj.weight` present |
| `lmstudio-community/GLM-4.7-Flash-MLX-8bit` | 31.8 GB | none |
| `lmstudio-community/GLM-4.7-Flash-MLX-6bit` | 24.3 GB | none |
| `mlx-community/GLM-4.7-Flash-4bit` | 16.9 GB | none |
| `mlx-community/GLM-4.5-Air-4bit` | 60.1 GB | none |
| `mlx-community/GLM-4.5-Air-3bit` | 46.8 GB | none |

The cause is `mlx_lm.convert`. It instantiates the model class, which builds
exactly `num_hidden_layers` layers. Layer `N` is not part of the module tree,
so its weights are discarded on save.

This is the same failure `registry.py:325` documents for DeepSeek-V4-Flash.

**Consequence:** MTPLX's GLM MTP backend has never had an artifact to run.
That is why `glm4-moe-mtp` and `glm4-moe-lite-mtp` sit at
`experimental-native-contract-gated` with "real-checkpoint exactness and
performance QA is still required". The backend is not known-broken. It is
untested, because no input exists.

### 2.2 The GLM runtime path is largely already written

`mtplx/glm_mtp_patch.py` already implements:

- `_candidate_weight_files` — selects `model.layers.{num_hidden_layers + i}.*`
  from the safetensors index. Index-addressed, config-driven, correct.
- `_rewrite_glm_mtp_weights` — maps `shared_head.norm`, `shared_head.head`,
  `enorm`, `hnorm`, `eh_proj` and the block body into MTPLX module names, and
  drops the shared `embed_tokens`.
- `_stack_moe_experts` — numbered experts to `switch_mlp`, including the
  `scales` and `biases` leaves of a quantized checkpoint.
- `_rewrite_kv_b_projection` — the MLA `kv_b_proj` split into `embed_q` and
  `unembed_out`, requantizing at the source bit width. Gated on
  `rewrite_mla_kv_b`, which is set only for `glm4_moe_lite`.

`mlx_lm/models/glm4_moe.py` and `glm4_moe_lite.py` both exist in mlx-lm
`0.31.3`, the version `pyproject.toml` pins. No upstream dependency.

### 2.3 The actual gap is in forge's extractor, not the runtime

`mtplx/artifacts.py:75`:

```python
MTP_KEY_PREFIXES = ("mtp.", "language_model.mtp.")
```

`is_mtp_key()` is a literal prefix test. GLM addresses its MTP layer by index
(`model.layers.47.*`), so no GLM key matches. `_extract_embedded_mtp()` in
`mtplx/commands/forge.py:1657` returns `False`, `_calibrate_sidecar` logs "no
standalone MTP sidecar extracted", and the build completes with no head.

`_calibrate_sidecar(source, destination, …)` reads the **original source**
directory, not the converted output. So the extraction point is already in the
right place. It only needs to recognize the GLM layout.

### 2.4 GLM-4.7-Flash is the right proof model

`zai-org/GLM-4.7-Flash`: `glm4_moe_lite`, 47 layers, 64 routed experts, MLA
(`q_lora_rank` 768, `kv_lora_rank` 512), `num_nextn_predict_layers: 1`,
hidden size 2048, ~3B active parameters, 62.4 GB BF16 source.

It is preferred over GLM-4.5-Air on four grounds:

1. It is `glm4_moe_lite`, the harder of the two GLM-4 variants. It exercises
   `rewrite_mla_kv_b` and `return_array_mask`. Proving Lite proves both.
2. The source download is 62.4 GB, not 220.9 GB.
3. ~3B active parameters gives fast debug cycles.
4. A 4-bit trunk is ~17 GB. It runs on the M4 Max 64 GB development machine,
   so PRs 1 and 2 need no remote hardware.

### 2.5 `glm5_next` is the join of two paths that each already exist

GLM-5.3-Flash is a 320B-total / 18B-active multimodal MoE. It combines KDA
linear-attention layers, periodic sparse attention, manifold-constrained
hyper-connections, a vision tower, and one native MTP prediction layer.

- The **GLM MTP half** — appended-layer detection, sidecar extraction, weight
  rewrite, the shared speculative sampler — is what PRs 1 and 2 prove.
- The **linear-attention half** — recurrent state capture and rollback across
  rejected draft tokens — already exists in `mtplx/gdn_capture.py` (3250
  lines) for Qwen's Gated DeltaNet, including tape-and-replay kernels. KDA is
  a gated-delta-rule variant.

Neither half is new. The join is.

### 2.6 Runtime and dependency constraints

- `pyproject.toml` pins `mlx>=0.32.2,<0.33` and `mlx-lm>=0.31,<0.32`.
- `glm5_next` landed in `mlx-vlm` main on 2026-08-26. No release carries it.
- Published GLM-5.3-Flash MLX packs validated against MLX 0.32.0 and
  mlx-vlm 0.6.3. MTPLX's MLX floor is 0.32.2. This conflict must be resolved
  in PR 3, not assumed away.
- MTPLX has no `mlx_vlm` dependency today. PR 3 introduces one, and it must be
  an optional extra so the base install is unaffected.

## 3. Non-goals

- Attaching a third-party MTP sidecar to a third-party trunk.
  `docs/model-compatibility.md` forbids it, for good reason.
- Supporting the split-checkpoint MTP layout (`deepseek_v4_mtp` shape).
- Vision-tower inference quality work on GLM-5.3-Flash. The MTP path drafts
  text tokens; the vision tower is loaded and preserved, not optimized.
- Any change to the shared speculative sampler in `mtplx/generation.py`.

## 4. PR breakdown

### Submission model

All four PRs are built and proven locally first. Nothing is submitted until
the whole stack works end to end on real checkpoints. The four are then opened
together as a **stacked series**, each branch based on the previous one, each
marked "depends on #N".

The PR boundaries therefore serve **review**, not scheduling. They exist so a
maintainer can review detection separately from forge, and forge separately
from the runtime. They no longer gate each other's start.

Two consequences follow, and both are deliberate:

- **PR 0 lands its descriptor already proven.** In a sequenced plan PR 0 had to
  declare `recognized-backend-pending` because nothing was proven yet, and
  PR 3 would immediately overwrite it. Building first removes that churn: the
  descriptor's support level is set once, from evidence, at submission time.
- **Build order still matters.** 0 → 1 → 2 → 3 remains the working order,
  because PR 2's findings feed PR 3's scope. What is removed is the wait for
  review between stages.

Two risks this creates, with their mitigations:

- **Upstream appetite is untested until submission.** Mitigation: open a
  GitHub *issue* at the start — the appended-layer extraction gap plus the
  evidence in §2.1 — and ask whether a fix is welcome. This buys the same
  signal PR 0 would have, at no cost to the build order.
- **Drift from a fast-moving `main`.** MTPLX shipped 2.10.0 and 2.10.1 within
  days. Mitigation: rebase the stack on `origin/main` at each PR boundary and
  keep every commit in the stack independently green.

### PR 0 — `glm5_next` recognition

**Deliverable:** MTPLX classifies GLM-5.3-Flash instead of exiting on an
unknown architecture.

- Add a `glm5-next-mtp` `ArchitectureSupport` entry to
  `mtplx/backends/registry.py`, `family: glm`, aliases
  `("glm5_next", "glm5_next_mtp")`. The `support_level` is set once, at
  submission time, from what PR 3 actually proved. It is
  `recognized-backend-pending` only if PR 3 fails to produce runtime
  evidence.
- Extend the memory planner with the model's shape so `mtplx inspect` reports
  an honest RAM verdict for a 320B-total MoE.
- `mtplx inspect` on a GLM-5.3-Flash directory reports the architecture, the
  MTP layer count, and "backend pending" rather than a crash.

**Verification:** unit tests over a config fixture. No checkpoint, no disk, no
GPU. Can be built before any download completes.

**Risk:** low. Additive, no runtime path touched.

### PR 1 — Forge extracts the GLM appended MTP layer

**Deliverable:** `mtplx forge build` produces a GLM MLX pack that carries a
real `mtp.safetensors`. The first such artifact in existence.

Changes:

1. **`mtplx/artifacts.py`** — add a config-driven MTP key predicate beside the
   prefix-based one. Given a config, compute the appended layer index range
   `[num_hidden_layers, num_hidden_layers + num_nextn_predict_layers)` and
   match `model.layers.{i}.` for `i` in that range. The existing
   `MTP_KEY_PREFIXES` path is untouched, so Qwen and Gemma behavior cannot
   regress.

2. **Sidecar key convention.** GLM keys are written into `mtp.safetensors`
   **unnormalized**, as `model.layers.47.*`. Rationale:
   `_rewrite_glm_mtp_weights` already branches on that exact form and derives
   the local index from `start_layer`. Passing them through
   `normalize_mtp_key` would produce `mtp.layers.47.*`, which the patch's
   `key.startswith("mtp.")` branch would strip to `layers.47.*` — the wrong
   local index. The normalizing transform is therefore not applied on the GLM
   path, and this is asserted by a test.

3. **`mtplx/commands/forge.py`** — `_extract_embedded_mtp` selects by the new
   predicate when the config declares an appended-layer layout. The
   `mtp_policy: keep_bf16` default applies, so no requantization is needed;
   the layer is copied at source precision.

4. **`_should_sanitize_extracted_mtp_weights`** stays Qwen-only. GLM has no
   absolute-delta-norm convention, so the +1.0 restoration must not run. A
   test pins this.

5. **Provenance.** `_patch_config_for_mtp` already writes
   `mlx_lm_extra_tensors.mtp_file`. The brand step records the source repo and
   revision. No change expected; confirmed by test.

**Verification:**

- Unit: key-selection and non-normalization tests over config fixtures.
- Unit: a synthetic two-layer MoE fixture with an appended layer, forged
  end to end, asserting the sidecar tensor set.
- Integration: real `mtplx forge build` of `zai-org/GLM-4.7-Flash` at 4-bit
  body / BF16 MTP. Assert `mtp.safetensors` exists, contains the layer-47
  tensor set, and that `mtplx inspect` reports MTP weights present.

**Disk budget:** 62.4 GB source + ~17 GB trunk + ~1.3 GB sidecar + ~10 GB
working = **~91 GB peak**. 148 GiB free on the development volume. `HF_HOME`
must point at that volume.

**Risk:** medium. Expert-layout and quantization-leaf handling in the
extractor is the likeliest source of surprise.

### PR 2 — Prove and promote the GLM-4 MoE Lite backend

**Deliverable:** `glm4-moe-lite-mtp` moves from
`experimental-native-contract-gated` to verified, with real measurements.

- Load PR 1's artifact through `mtplx.runtime.load(..., mtp=True)` and the
  `GLMMTPBackend` facade. Fix what breaks. `glm_mtp_patch.py` has never
  executed against a real checkpoint, so defects are expected and finding them
  is the point of this PR.
- **Known work items, found by PR 1's real-checkpoint run** (evidence in
  Open Question 1 and the execution ledger), in value order:
  1. Implement `mtp_hidden_variant` in `glm_mtp_patch.mtp_forward`. It is the
     direct lever on the depth collapse and the highest-value item here.
     **Root cause, confirmed by spike 2026-08-31.** `_GLMMTPLayer.__call__`
     (`glm_mtp_patch.py:293-295`) propagates its raw pre-norm block output,
     while the trunk hands the head a post-norm state — mlx-lm's
     `Glm4MoeLiteModel.__call__` ends `return self.norm(h)`, and
     `_MTPLXGLMModel.__call__` applies `lm_head` to it directly. So depth 1
     consumes post-norm and works; depth 2+ consumes pre-norm and collapses.
     The throwaway spike propagated `shared_head_norm(hidden)` instead:

     | mode | d1 | d2 | d3 |
     |---|---|---|---|
     | `recursive` before | 0.562 | 0.115 | 0.000 |
     | `recursive` after | 0.562 | **0.224** | **0.052** |
     | `target_forced` (control) | 0.562 | 0.583 | 0.547 |

     The control is byte-identical before and after, confirming only the
     draft-hidden path changed. Implement this as the full
     `mtp_hidden_variant` selector (see `mtp_patch.py:1024-1033` for the Qwen
     reference, which decouples the propagated hidden from the logits hidden),
     not as a hardcoded post-norm return.

     **A second, larger gap remains and is NOT yet explained.** With the true
     token but the draft's own post-norm hidden, depth 2 reaches only 0.260
     against 0.583 with the true hidden. So ~0.32 of the residual is
     hidden-state fidelity and only ~0.036 is token compounding. Ruled out by
     measurement: cache policy (`fresh` 0.193 vs `persistent` 0.224 at d2 —
     minor, and it trades against d3) and position mode (`local` and
     `absolute` are byte-identical, because `position_offset` is also
     unimplemented). Leading hypothesis, UNVERIFIED: GLM ships one MTP module
     trained to consume trunk hidden states, so chaining it to its own output
     is out of distribution. Testing that needs an apples-to-apples baseline
     against a model MTPLX already tunes. That baseline is still missing — see
     Open Question 4.
  2. Implement `position_offset`, or document why local-only is correct for
     GLM.
  3. Either implement the `hidden_embedding` concat order or make forge skip
     it for GLM, instead of spending half the calibration search space on a
     guaranteed `ValueError`.
  4. Extend the `tune`/verify family gate to `glm`. It is currently hard-gated
     to `qwen3_5, qwen3_6, qwen3_8, gemma4`, which is why PR 1's otherwise
     successful build exits 1 and writes no `brand.json` or `forge.json`.
  5. Drop `model.layers.{N}.embed_tokens.weight` from the sidecar once
     acceptance is measured — the runtime discards it, and it is ~634 MB of
     GLM-4.7-Flash's 2.56 GB sidecar.
- **Separate upstream defect worth its own issue, not GLM-specific.** Forge's
  contract calibration defaults to `contract_calibration_limit=1` and
  `contract_calibration_windows=1` (`forge.py:2054,2058`), so every candidate
  contract is scored on a single 3-token draft chain. `agreement_by_depth` can
  then only be 0.0 or 1.0, and the runtime contract baked into the artifact is
  chosen by a coin flip among ties. This affects Qwen and Gemma packs too.
  Both are already recipe keys, so the fix is cheap.
- Produce an exactness baseline: greedy output at depth 0 versus depth 1 on a
  fixed prompt set, plus `acceptance_by_position` and tok/s rows in the
  `verify.json` shape `docs/FORGE_BACKEND_CONTRACT.md` §2 defines.
- Promote the descriptor only if the evidence supports it. If acceptance is
  poor, the honest outcome is a documented finding, not a promotion. GLM-4
  ships one MTP layer at depth 1, so a modest multiplier is the expected
  result, not a failure.

**Verification:** real runs on the M4 Max 64 GB. Numbers go in the PR body.

**Risk:** medium-high, and deliberately front-loaded. This is where unknown
defects in the untested GLM path surface, on a 3B-active model instead of a
320B one.

### PR 3 — `glm5_next` backend

**Deliverable:** GLM-5.3-Flash decodes in MTPLX with its native MTP layer.

Four components:

1. **Loader.** A `glm5_next` model path backed by `mlx_vlm`, added as an
   optional extra (`mtplx[glm5]`). The MLX floor conflict from §2.6 is
   resolved here: verify `glm5_next` against MLX 0.32.2 and raise the mlx-vlm
   floor, or document a pinned exception. Do not assume 0.32.0 behavior holds.
2. **KDA state capture.** Recurrent-state tape-and-replay for rejected draft
   tokens, built on the interfaces `gdn_capture.py` already exposes. Sparse
   attention layers reconcile through the ordinary KV path.
3. **MTP binding.** The appended-layer extractor from PR 1, extended for the
   `glm5_next` key layout and its FP8 source format. `compressed_tensors.py`
   and `models/deepseek_v4.py` are the existing FP8 precedents.
   **Required, not optional:** `is_appended_layer_mtp_key` matches only
   `model.layers.{N}.`, and has no `language_model.` counterpart. The existing
   `MTP_KEY_PREFIXES` already carries `language_model.mtp.` precisely because
   multimodal checkpoints re-prefix their keys, and GLM-5.3-Flash is a
   multimodal checkpoint. Without this, extraction for the very architecture
   PR 0 registers finds nothing. PR 1's final review raised this as
   non-blocking for PR 1; it is blocking for PR 3.
4. **Descriptor evidence.** PR 3 produces the runtime measurements that decide
   the `glm5-next-mtp` support level PR 0 declares. No separate promotion
   commit is needed, because the stack is submitted after the evidence exists.

**Verification:** the M3 Max 128 GB over SSH runs a ~102 GiB 2-bit build.
The M5 Ultra 256 GB runs a 4-bit build when it arrives.

**Risk:** high. Scope may warrant splitting after PR 2 findings land. That
decision is deferred to the PR 2 retrospective, on purpose.

## 5. Build order and hardware

This is the order work happens in locally. It is not a submission schedule —
see §4 "Submission model". All four open together once the stack is proven.

| PR | Hardware | Disk | Needs first |
|---|---|---|---|
| 0 | any | none | nothing |
| 1 | M4 Max 64 GB | ~91 GB | nothing |
| 2 | M4 Max 64 GB | PR 1 output | PR 1 |
| 3 | M3 Max 128 GB (SSH), then M5 Ultra 256 GB | ~120 GB | PR 2 |

PRs 0 and 1 touch disjoint files and can be built in parallel. Start the
62.4 GB GLM-4.7-Flash download first, then build PR 0 while it runs.

**Definition of done for the stack** — every item true before anything is
submitted:

1. `mtplx forge build` produces a GLM-4.7-Flash pack carrying a real
   `mtp.safetensors` (PR 1).
2. That pack loads and decodes through `GLMMTPBackend` with measured
   acceptance and tok/s rows in the `verify.json` shape (PR 2).
3. GLM-5.3-Flash decodes with its native MTP layer on the M3 Max 128 GB
   (PR 3).
4. The full test suite is green on each commit of the stack, rebased on
   `origin/main`.

If item 3 cannot be met — because the M5 Ultra has not arrived and the 2-bit
build will not fit the M3 Max in practice — PRs 0 through 2 are still a
complete, self-contained contribution. Submit those three and hold PR 3.

## 6. Testing strategy

Follow the repository's existing conventions in `tests/`.

- **Fixtures over checkpoints.** Config-shaped and synthetic-tensor fixtures
  cover key selection, normalization, expert stacking, and the MLA rewrite.
  These run in CI with no model download.
- **Regression guard.** Every change to shared code in `artifacts.py` and
  `forge.py` is additive and gated on a config predicate. The Qwen and Gemma
  paths must be pinned by tests that fail if the GLM branch captures them.
- **Real-checkpoint evidence** is produced by PRs 2 and 3 and gates every
  support level the stack declares, including PR 0's. This matches how MTPLX
  already gates promotion, and it is why nothing is submitted before the
  evidence exists.

## 7. Open questions

1. **Depth — ANSWERED 2026-08-31, empirically.** GLM ships one MTP layer, but
   that does not cap runtime depth at 1. Measured on the forged
   GLM-4.7-Flash pack, 192 samples per depth:

   | history mode | d1 | d2 | d3 |
   |---|---|---|---|
   | `recursive` | 0.562 | 0.115 | 0.000 |
   | `target_token_recursive_hidden` | 0.562 | 0.125 | 0.005 |
   | `target_forced` | 0.562 | **0.583** | **0.547** |

   The head predicts as accurately three tokens out as one token out when
   given correct history. Depth collapses under recursive drafting because
   the **hidden state** fed forward is wrong, not because token errors
   compound — forcing the true token while keeping the draft's own hidden
   state recovers almost nothing (0.115 → 0.125), while forcing the true
   hidden state recovers everything.

   Root cause: `mtplx/glm_mtp_patch.py:368-393`. `mtp_forward` accepts
   `mtp_hidden_variant` and `position_offset` and reads neither, and
   `concat_order="hidden_embedding"` raises. Three of six calibration axes
   are therefore inert on the GLM path, and forge's nominal 64-candidate
   search is 4 live candidates.

   Ceiling: depth-1 accuracy is 0.562, so even once fixed, acceptance
   compounds to roughly 0.56 / 0.33 / 0.19. A real speedup, but not Qwen's
   2.24x — Qwen's heads are trained for multi-token drafting.
2. **Upstream appetite.** The stack is built before any contact, so appetite
   is untested until submission. Open a GitHub issue at the start — the
   extraction gap plus the §2.1 evidence — and ask whether a fix is welcome.
   The answer may reshape the PR boundaries; it does not change the build
   order.
3. **PR 3 scope.** Likely splits into loader, KDA capture, and forge FP8. The
   split is decided after PR 2, not now.
4. **A Qwen depth baseline is still missing.** The claim that GLM's residual
   depth gap is architectural rests on an untested comparison: Qwen also ships
   one MTP layer and MTPLX reaches useful depth on it. Two attempts failed:
   - `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed` is only partially
     downloaded locally (4 of 19 shards).
   - `fcmeyer/Qwen3.8-27B-MLX-oQ4e-mtp` loads and runs but scores 0.031
     agreement at depth 1, i.e. broken. It keeps its MTP tensors embedded in
     the trunk shards under `language_model.mtp.*`, which is the artifact
     shape `docs/model-compatibility.md` #306 warns about — but the documented
     diagnostic does not match: its trunk q_norm mean is 1.495, not the ~2.79
     double-shift signature, against a healthy band of 1.74-1.83. So the cause
     is something else and was not chased; it is a third-party pack, not our
     work.

   Until a genuine MTPLX-branded Qwen pack is measured with the identical
   probe, "GLM's residual is architectural" stays a hypothesis and must not be
   stated as a finding in any PR.

---

## 8. End-to-end benchmark, GLM-4.7-Flash (2026-08-31) — NUMBERS VOID, RE-RUN REQUIRED

> **The throughput table in this section is NOT evidence and must not be cited.**
> It was captured under macOS Low Power Mode, on a machine with a 15-minute
> load average of 22.24, while Spotlight (`mds_stores`, 72% CPU) indexed the
> model directories, OrbStack ran containers (114% CPU), and a 17 GB model
> download was in flight. Low Power Mode can throttle CPU and GPU
> asymmetrically, so it distorts the MTP-vs-AR *ratio* and not merely the
> absolute figures. The conclusion "MTP is a net loss on GLM-4.7-Flash" is
> WITHDRAWN pending a clean re-run. The acceptance rates are more robust, as
> they come from the agreement probe and are far less timing-sensitive.

The forged pack decodes correctly through the native MTP path. `mtplx run`
produced a correct linked-list reversal at `mode=MTP mtp_depth=3`, so PR 1's
artifact is functional, not merely well-formed. Runtime is NOT family-gated;
only `tune` is.

**But native MTP is currently a net LOSS on this model at every depth.**

| verify strategy | depth | MTP tok/s | paired AR | ratio | acceptance |
|---|---|---|---|---|---|
| `batched` (default) | 1 | 17.10 | 22.39 | 0.764x | 0.633 |
| `batched` | 2 | 11.35 | 22.39 | 0.507x | 0.338 |
| `batched` | 3 | 11.48 | 22.39 | 0.513x | 0.207 |
| `graphbank` | 1 | 10.44 | 13.92 | 0.750x | 0.598 |
| `capture_commit` | 1 | 23.23 | 25.92 | **0.896x** | 0.603 |
| `trim_commit` | 1 | 16.63 | 21.75 | 0.765x | 0.592 |

**Cost is in VERIFY, not draft.** At depth 1: decode 8.335 s = verify 5.726 s
(69%) + draft 0.602 s (7%). The draft head is cheap.

**Mechanism (hypothesis, consistent with the data but not yet isolated).**
GLM-4.7-Flash is 64 experts, top-4, ~3B active. Single-token decode gathers 4
experts; batched verification of draft+1 tokens can gather up to 8 distinct
experts, so it moves nearly double the weight traffic. Speculative decoding
only pays when verifying N tokens costs about what decoding one costs, and on
a thin-active MoE through the generic path it does not. MTPLX has MoE-aware
verification machinery — `a3b_whole_moe.py`, `a3b_mtp_batch.py`,
`expert_layout.py` — but "a3b" is Qwen3 30B-A3B and GLM runs
`verify_core=stock`.

**MEASUREMENT CAVEAT — do not put this table in a PR as-is.** A 17 GB model
download ran concurrently. Paired AR baselines ranged 13.92-25.92 tok/s across
runs, an 86% spread on a figure that should be stable. The ratios are partly
protected because each run measures its own paired AR, but every number here
must be re-measured on a quiet machine before publication.

### What this implies for GLM-5.3-Flash

Encouraging, and it is the reason to prove things on a 62 GB model first.
The economics turn on the ratio of trunk cost per token to the extra
expert-gather cost of verification. GLM-4.7-Flash is ~3B active of ~31B — a
thin trunk, so verification overhead swamps the saving. GLM-5.3-Flash is 18B
active of 320B, a far heavier trunk per token, so the same overhead is
proportionally much cheaper. MTP may pay there even though it does not here.
This must be measured, not assumed.

### Consequences for PR 2

- The `mtp_hidden_variant` fix (§4 PR 2 item 1) improves depth 2-3 acceptance
  but CANNOT rescue depth 1, which is already 0.764x and does not use the
  propagated hidden state. Fixing depth is necessary but not sufficient.
- Routing GLM through MoE-aware verification is now the highest-value item for
  making MTP actually pay on GLM, ahead of the depth work.
- `capture_commit` is the best generic strategy measured (0.896x vs 0.764x)
  and is a cheap default change worth confirming on a quiet machine.
- No PR may claim MTP speeds up GLM-4.7-Flash. On present evidence it does not.

### Clean re-run protocol (required before any number here is cited)

1. Low Power Mode OFF. Verify with `pmset -g | grep powermode` (expect `0`).
2. Load average below ~2. Verify with `uptime`.
3. Quit OrbStack and any container runtime.
4. Exclude the model directories from Spotlight, or wait for indexing to
   settle: `sudo mdutil -i off /Users/stuart/.omlx/models`.
5. No downloads or other model loads in flight.
6. Mains power, lid open, and give the machine a few minutes to settle first.
7. Consider `--max` to pin fans, matching how MTPLX's own verification runs.
8. Run AR and every MTP depth in the SAME invocation so the paired AR baseline
   shares thermal conditions, and check the paired AR values are stable across
   prompts before trusting any ratio. A spread like the 13.92-25.92 tok/s seen
   in the void run means the environment is still not quiet.

---

## 9. Clean benchmarks on a quiet M3 Max (2026-08-31) — these numbers stand

Superseding §8, whose numbers are void. Host: M3 Max, 137 GB, macOS 26.6.2,
MTPLX 2.10.1 (the same version this branch is based on), Low Power Mode off,
load ~2, no downloads or transfers in flight, settled to <20% top-process CPU
before each run. Identical command, prompts, seed and token budget throughout.

### GLM-4.7-Flash — reproducible, and a net loss

| depth | run 1 tok/s | ratio | run 2 tok/s | ratio | acceptance |
|---|---|---|---|---|---|
| 1 | 61.60 | 0.936x | 61.81 | 0.934x | 0.633 |
| 2 | 51.43 | 0.781x | 51.46 | 0.777x | 0.338 |
| 3 | 45.59 | 0.692x | 45.27 | 0.684x | 0.207 |

Paired AR 65.84 tok/s (0.15% spread) and 66.19 tok/s (0.74% spread). Two
independent runs agree within 0.008 on the ratio.

### Qwen3.6-35B-A3B — the matched control, and it WINS

Chosen because it is the closest architectural analogue available: 35B total /
~3B active MoE against GLM's ~31B / ~3B, one MTP layer each, from the family
MTPLX tunes for.

| depth | tok/s | paired AR | ratio | acceptance |
|---|---|---|---|---|
| 1 | 93.58 | 83.87 | **1.116x** | 0.616 |
| 2 | 82.53 | 83.87 | 0.984x | 0.382 |
| 3 | 71.51 | 83.87 | 0.853x | 0.259 |

### The conclusion: GLM is anomalous, and it is NOT a draft-quality problem

GLM's depth-1 acceptance (0.633) is **higher** than A3B's (0.616), and GLM is
still slower. The difference is cost per speculative cycle:

```
GLM : 1.633 tokens/cycle / 0.935 = 1.746 AR steps per cycle
A3B : 1.616 tokens/cycle / 1.116 = 1.448 AR steps per cycle
```

GLM's speculative cycle costs **21% more** relative to its own AR baseline,
while drafting slightly better. Thin-active MoE is therefore NOT the
explanation — the control has the same shape and profits. The cost is
GLM-specific.

The likely source is verification routing. MTPLX ships MoE-aware batched
verification in `a3b_whole_moe.py` and `a3b_mtp_batch.py` — named for this very
control model — while GLM runs `verify_core=stock`.

### This REORDERS PR 2

1. **Route GLM through MoE-aware verification.** Now the top item. Depth work
   cannot rescue a cycle that is 21% too expensive.
2. `mtp_hidden_variant` / depth fix (§4 PR 2 item 1). Still correct, still
   worth doing, but secondary: it improves depth 2-3 acceptance and cannot
   help depth 1, which is where both models perform best.

### Honest limits of this comparison

- One prompt suite (calibration_coding, 24 prompts), 4 prompts per run,
  128 max tokens. Broader suites may shift the ratios.
- A3B was measured once, not twice. Only GLM has a reproducibility check.
- A3B's 1.116x is well below MTPLX's headline 2.24x, so a further reference
  run against Qwen3.8-Flash-Next is needed to know whether 1.116x is simply
  what this harness yields at these settings.

### Reference run: Qwen3.8-Flash-Next — the harness is valid

Same host and settings. This is MTPLX's own reference model.

| depth | tok/s | paired AR | ratio | acceptance |
|---|---|---|---|---|
| 1 | 43.95 | 31.21 | **1.408x** | 0.854 |
| 2 | 42.72 | 31.21 | 1.369x | 0.692 |
| 3 | 40.73 | 31.21 | 1.305x | 0.591 |

MTP pays clearly here and holds with depth instead of decaying, so GLM's
0.935x is a real result and not a measurement artefact. 1.408x sits below
MTPLX's published 2.24x, which is expected: that figure is an M5 Max at tuned
depth over longer runs, while this is 128 tokens over 4 prompts on an M3 Max.
Ratios BETWEEN models on one host are the meaningful comparison.

### All three, and the two independent GLM defects

| model | d1 ratio | d1 accept | d3 ratio | d3 accept | AR steps/cycle @d1 |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 1.408x | 0.854 | 1.305x | 0.591 | 1.317 |
| Qwen3.6-35B-A3B | 1.116x | 0.616 | 0.853x | 0.259 | 1.448 |
| GLM-4.7-Flash | 0.935x | 0.633 | 0.692x | 0.207 | 1.746 |

**Defect 1 — cycle cost (PR 2 top item).** GLM's cycle costs 1.746 AR steps
against Flash-Next's 1.317, 32% more, while its depth-1 acceptance sits
between the two Qwen models. Not a draft-quality problem. Verification
routing: `a3b_whole_moe.py` / `a3b_mtp_batch.py` exist for Qwen; GLM runs
`verify_core=stock`.

**Defect 2 — depth decay (PR 2 second item).** Flash-Next retains 0.591
acceptance at depth 3; GLM collapses to 0.207. This is the pre-norm/post-norm
propagation bug isolated in §4 PR 2 item 1.

**Flash-Next also settles Open Question 4.** It ships ONE MTP layer and holds
0.591 acceptance at depth 3, so a single MTP module is NOT inherently limited
to depth 1. The earlier hypothesis that GLM's residual depth gap might be
architectural is therefore WEAKENED, not supported: a one-module model can
chain well. GLM's decay is a defect, not a ceiling.

**Superseded reasoning, recorded so it is not repeated.** On the voided §8
numbers this spec hypothesised that thin-active MoE is inherently unprofitable
under MTP, and that GLM-5.3-Flash at 18B active would therefore be the better
target *because of* its heavier trunk. The A3B control disproves it: A3B has
the same thin-active shape (~3B active) and profits at 1.116x. Architecture
was never the cause.

---

## 10. ROOT CAUSE FOUND: mlx-lm's MLA absorbed path is gated at L == 1

The single most consequential finding of this work, and it is **upstream in
mlx-lm, not in MTPLX**.

### The line

`mlx_lm/models/glm4_moe_lite.py`, `Glm4MoeLiteAttention.__call__`:

```python
if L == 1:
    q_nope = self.embed_q(q_nope)      # absorb into the query - cheap
    k = v = kv_latent                   # attend against the compressed latent
else:
    k = self.embed_q(kv_latent, transpose=False)   # expand the ENTIRE cached latent
    v = self.unembed_out(kv_latent)                # expand the ENTIRE cached latent
```

MLA's absorption trick is applied only for a single query position. At L >= 2
the whole cached KV latent is projected back up into full K and V, a cost that
scales with **cache length**, not query count. Every speculative verify call
has L >= 2 and pays it on every call.

### How it was found

1. End-to-end: GLM's speculative cycle costs 1.746 AR steps vs A3B's 1.448,
   while GLM's acceptance is *higher*. Not a draft-quality problem.
2. Decode row sweep: row 2 costs 11.0 ms, rows 3-6 cost ~3 ms each. A clean
   one-time fixed cost of ~8 ms at the 1->2 boundary.
3. Synthetic `mx.gather_qmm` at both GLM (64 exp, top-4) and A3B (256, top-8)
   geometries scales smoothly -> the MoE kernel is NOT the cause.
4. `create_attention_mask(..., return_array=True)` costs 186 us -> too small.
5. The MoE MLP measures linear at 0.063 ms/row/layer, which across 47 layers
   exactly accounts for the ~3 ms/row steady state -> not the MLP.
6. MLA attention, warm cache, fresh cache per timed call: **0.476 ms at 1 row,
   0.849 ms at 2 rows, then flat** (0.857 / 0.843 / 0.853 / 0.847 at 3/4/5/6).
   Flat beyond row 2 is the signature: the expansion cost depends on cache
   length, not row count.

### The fix and its measured effect

Widen the branch from `L == 1` to `L <= 8`. The absorbed path is valid for any
L: `embed_q(q_nope)` is `(B, H, L, kv_lora_rank)`, `kv_latent` is
`(B, 1, S, kv_lora_rank)`, SDPA gives `(B, H, L, S)`, `unembed_out` maps back.
The guard is a performance heuristic tuned for long prefills; speculative
decoding sits just past it.

Attention module, GLM-4.7-Flash, 256-token cache:

| rows | stock ms | patched ms | speedup |
|---|---|---|---|
| 1 | 0.508 | 0.481 | 1.056x |
| 2 | 0.836 | 0.497 | **1.680x** |
| 3 | 0.846 | 0.508 | 1.666x |
| 4 | 0.845 | 0.521 | 1.622x |

End to end, M3 Max, two runs each, same seed/prompts/machine:

| depth | stock r1 | stock r2 | patched r1 | patched r2 |
|---|---|---|---|---|
| 1 | 0.936x | 0.934x | **1.146x** | **1.143x** |
| 2 | 0.781x | 0.777x | 0.925x | 0.923x |
| 3 | 0.692x | 0.684x | 0.820x | 0.821x |

**GLM-4.7-Flash goes from a 6% loss to a 15% win at depth 1**, a 22%
throughput improvement. AR baseline is unchanged (65.84 -> 66.33 tok/s),
confirming the patch touches only the multi-row path.

### Equivalence

The two paths agree to bf16 precision. Max diff / max|out| = 5.95e-03 (rows=2),
4.95e-03 (rows=3), 1.05e-02 (rows=4), against bf16 eps 7.81e-03 — i.e. about
one representable step. Median elementwise relative error ~6.5e-03, also ~1 eps.
(High p99/max elementwise figures are an artifact of dividing by near-zero
elements and carry no information.)

### Open questions — do NOT claim these are settled

1. **Acceptance changes, deterministically.** Stock [0.633, 0.338, 0.207] vs
   patched [0.594, 0.323, 0.216], bit-identical across runs within each config.
   The 6% relative drop at depth 1 is real. The throughput win dominates, but
   the cause is NOT understood: making verify numerically consistent with AR
   decode was expected to help acceptance, and it did not.
2. **This changes model output.** Verify numerics decide accepted tokens.
   Mitigating argument, untested: stock already runs AR (L=1) and verify (L=2)
   on different paths, so stock MTPLX output already differs from stock AR; the
   patch makes them agree. Needs an exactness run, not an assertion.
3. **The threshold 8 is a guess** covering realistic draft depths. Where the
   real crossover sits (where expanding K/V starts to win) is unmeasured.
4. **Only measured at a 256-token cache.** The wasted expansion scales with
   cache length, so the benefit should grow with context. Unverified.

### Scope: this is bigger than GLM

Every MLA model doing speculative decoding pays this — DeepSeek V3/V3.2 use the
same absorption trick, as does GLM-4.5-Air (`glm4_moe`). Check whether
`mlx_lm/models/deepseek_v3.py` and `glm4_moe.py` carry the same `L == 1` guard.
The right home for the fix is mlx-lm, not MTPLX.

## 11. Depth ceiling: both fixes land, and the residual is the model

### Deeper drafts do NOT pay on GLM-4.7-Flash

With the MLA fix in place, attention is flat beyond row 2, so extra draft rows
cost only the MoE MLP (~3 ms against a 14.9 ms AR step, ~0.2 AR steps each).
That made deeper drafting worth testing. It does not pay:

| depth | tok/s | ratio | acceptance_by_position |
|---|---|---|---|
| 1 | 75.59 | **1.141x** | [0.59] |
| 2 | 61.28 | 0.925x | [0.57, 0.08] |
| 3 | 54.61 | 0.825x | [0.57, 0.08, 0.00] |
| 4 | 51.09 | 0.771x | [0.57, 0.06, 0.00, 0.00] |
| 6 | 42.98 | 0.649x | [0.59, 0.08, 0.01, 0.00, 0.00, 0.00] |
| 8 | 34.28 | 0.518x | [0.54, 0.06, 0.00, ...] |

Position 1 holds at ~0.57-0.62 at every depth. Position 2 collapses to
0.06-0.08 and position 3+ is 0.00. The extra rows are cheap but return nothing.

### The post-norm fix works, and is still not enough

Both fixes stacked (MLA absorption + post-norm MTP propagation):

| depth | MLA only | pos-2 | MLA + post-norm | pos-2 |
|---|---|---|---|---|
| 1 | 1.141x | — | **1.146x** | — |
| 2 | 0.925x | 0.078 | 0.953x | 0.129 |
| 3 | 0.825x | 0.076 | 0.857x | 0.133 |
| 4 | 0.771x | 0.059 | 0.822x | 0.183 |

Post-norm roughly doubles position-2 acceptance (0.078 -> 0.129), matching the
isolated probe (0.115 -> 0.224). Depth 2 improves 0.925x -> 0.953x. It does not
clear the ~0.2 acceptance needed for depth 2 to beat depth 1, so **depth 1 at
1.146x remains the optimum**.

### Conclusion for GLM-4.7-Flash

Two real defects were found and fixed; the remainder is the checkpoint:

| Layer | Verdict |
|---|---|
| MLA verify cost (mlx-lm, `L == 1`) | bug, FIXED, +22% |
| Post-norm MTP propagation (glm_mtp_patch) | bug, FIXED, doubles pos-2 acceptance |
| Position-2 acceptance still 0.13-0.18 | NOT a bug - the model |

`target_forced` showed the head reaches 0.583 at depth 2 given a TRUE hidden
state, while recursive self-chaining reaches only 0.13-0.18 even with correct
post-norm propagation. That gap is the approximation error inherent to chaining
a head trained one token ahead. Flash-Next reaches 0.692 at position 2 because
its head is trained for multi-token drafting; GLM's is not.

**Honest headline: GLM-4.7-Flash tops out at depth 1, ~1.15x, and that is the
model's ceiling rather than a runtime limitation.** Do not imply more is
available without retraining the MTP head.

### Cross-model scope, corrected

| mlx-lm module | MLA | absorbed path | `L == 1` guard | affected |
|---|---|---|---|---|
| `glm4_moe_lite` | yes | yes | 2 | **yes** |
| `deepseek_v3` | yes | yes | 2 | **yes** (byte-identical code) |
| `deepseek_v32` | yes | yes | 3 | likely, different sparse path - verify |
| `glm4_moe` (GLM-4.5-Air) | **no** | no | 0 | no |
| `glm_moe_dsa` | yes | no | 0 | no |
| `deepseek_v2` | yes | no | 0 | no |

Correction to an earlier claim in this spec: GLM-4.5-Air is NOT affected.
`glm4_moe` does not use MLA at all.

### Artifact equivalence

The verified v2 pack (with `mtplx_runtime.json`) and the unverified v1 pack
behave identically: acceptance bit-identical [0.633, 0.338, 0.207], ratios
within 0.01, AR within 0.4%. The exactness baseline does not change runtime
behaviour, so all earlier measurements carry forward.

## 12. Kimi Linear proxy: hybrids are diluted, NOT immune

Kimi Linear 48B-A3B (4-bit MLX, 26 GB) was measured as a structural proxy for
`glm5_next`. Composition confirmed at load:

| model | layers | linear | full-attn (MLA/sparse) | share |
|---|---|---|---|---|
| GLM-4.7-Flash | 47 | 0 | 47 | 100% |
| Kimi Linear | 27 | 20 KDA | 7 MLA | 26% |
| **GLM-5.3-Flash** | **45** | **34 KDA** | **11 sparse** | **24%** |

Whole-model decode, prefill excluded from the timed region, median of 9 samples:

| cache | rows | ms | marginal |
|---|---|---|---|
| 256 | 1 | 10.360 | |
| 256 | 2 | 13.582 | 3.222 |
| 256 | 3 | 15.845 | 2.263 |
| 2048 | 1 | 10.671 | |
| 2048 | 2 | 24.486 | **13.815** |
| 2048 | 3 | 27.408 | 2.922 |

Row-2/row-3 marginal ratio: 1.42x at cache 256, **4.73x at cache 2048**. The
fixed-cost signature is present and grows with context, as the mechanism
predicts. (The 8192 point produced negative marginals — noise under memory
pressure with a 26 GB model — and is discarded.)

### The per-layer penalty is model-independent

| | penalty at cache 2048 |
|---|---|
| Kimi Linear | 13.815 ms / 7 MLA layers = **1.97 ms per MLA layer** |
| GLM-4.7-Flash | measured saving = **2.10 ms per MLA layer** |

Essentially identical. The per-layer cost is a property of MLA and cache
length; total cost is simply that times the number of full-attention layers.
Dilution is purely a layer-count effect.

### Projection for GLM-5.3-Flash (PR 3)

| model | MLA layers | @2048 | @32K | @100K (extrapolated) |
|---|---|---|---|---|
| GLM-4.7-Flash | 47 | ~99 ms | 1537 ms | ~5.0 s |
| **GLM-5.3-Flash** | **11** | **~23 ms** | **~360 ms** | **~1.2 s** |
| Kimi Linear | 7 | ~14 ms | ~229 ms | ~0.75 s |

**Conclusion: hybrids are diluted ~4x, not immune.** GLM-5.3-Flash would still
waste roughly 1.2 s per verify call at 100K context. A 4.3x reduction of an
unbounded cost is still unbounded, so PR 3 needs the mlx-lm fix landed before
`glm5_next` MTP is worth using at long context.

This corrects the earlier reading of the config-composition table, which
suggested hybrids would "behave like Flash-Next". They behave like Flash-Next
only in that most of their layers are linear; their full-attention minority
still pays the full per-layer penalty.

## 13. GLM-5.3-Flash inherits the MLA bug — confirmed from source

`Blaizzy/mlx-vlm`, `mlx_vlm/models/glm5_next/language.py` (779 lines) carries
`kv_lora_rank`, `embed_q`/`unembed_out`, and **three `if L == 1` guards** in
exactly the roles `deepseek_v32` has:

| guard | role | fix? |
|---|---|---|
| 1 | sparse top-k gather | **leave** — correctness branch; per-query top-k sets cannot share one gather |
| 2 | absorbed vs expanded (`q = self.embed_q(q)`) | widen |
| 3 | output unembed | widen |

### Consequences for PR 3

- GLM-5.3-Flash has an MTP head (`num_nextn_predict_layers: 1`), so MTPLX can
  drive it — unlike Kimi Linear, which has none.
- 11 of its 45 layers are `deepseek_sparse_attention`, so it pays the MLA
  penalty on those, diluted ~4x versus GLM-4.7-Flash's 47 of 47.
- Extrapolating the measured per-layer cost (1.82 ms on Kimi, 2.1 ms on
  GLM-4.7-Flash at cache 2048): roughly **11 x 1.8 = 20 ms per verify call at
  2k context**, growing with context.

**The mlx-lm fix and PR 3 are complementary, not sequential.** MTPLX supplies
the drafting; the attention fix stops the sparse layers being taxed on every
verify.

### Important: mlx-vlm is a separate repo with its own copy

`mlx_vlm/models/glm5_next/language.py` does NOT import mlx-lm's `mla` helper —
it carries its own implementation. Fixing `ml-explore/mlx-lm` will not fix
GLM-5.3-Flash. That is a second, smaller report to file against
`Blaizzy/mlx-vlm` once the first lands.
