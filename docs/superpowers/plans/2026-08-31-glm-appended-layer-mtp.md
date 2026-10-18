# GLM Appended-Layer MTP — Implementation Plan (PR 0 + PR 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `mtplx forge build` produce a GLM MoE MLX pack that carries a real `mtp.safetensors`, and make `mtplx inspect` classify `glm5_next` instead of exiting on an unknown architecture.

**Architecture:** GLM MoE checkpoints ship their MTP head as one extra decoder layer at index `num_hidden_layers` (`model.layers.47.*` for GLM-4.7-Flash). MTPLX's registry gate already understands that layout; its forge extractor does not, because `artifacts.is_mtp_key()` is a literal prefix test over `("mtp.", "language_model.mtp.")`. This plan adds a config-driven appended-layer key selector beside the prefix selector, routes forge's sidecar extraction through it, and adds the `glm5_next` registry descriptor. The runtime rewrite in `mtplx/glm_mtp_patch.py` is already written and is not touched.

**Tech Stack:** Python 3.11+, MLX, mlx-lm, safetensors, pytest, huggingface_hub.

**Spec:** `docs/superpowers/specs/2026-08-31-glm5-next-mtp-design.md`

## Global Constraints

- Branch: `feat/glm5-next-mtp`. Rebase on `origin/main` at each PR boundary.
- Nothing is submitted upstream until the full four-PR stack is proven. See spec §4 "Submission model".
- Dependency floors are fixed: `mlx>=0.32.2,<0.33`, `mlx-lm>=0.31,<0.32`, `huggingface-hub>=0.36`. Do not change `pyproject.toml` in PR 0 or PR 1.
- No new runtime dependency in PR 0 or PR 1. `mlx-vlm` arrives in PR 3 as an optional extra.
- Every change to `mtplx/artifacts.py` and `mtplx/commands/forge.py` is **additive and config-gated**. The Qwen and Gemma paths must not change behavior. Tests pin this.
- GLM MTP keys are stored in `mtp.safetensors` **unnormalized**, as `model.layers.{N}.*`. Do not apply `normalize_mtp_key` on the GLM path. Rationale in spec §4 PR 1 item 2.
- `_should_sanitize_extracted_mtp_weights` stays Qwen-only. The +1.0 delta-norm restoration must never run on GLM tensors.
- Do not modify `mtplx/glm_mtp_patch.py` or `mtplx/generation.py` in this plan.
- Test command is `pytest` from the repo root (`testpaths = ["tests"]`, `pythonpath = ["."]`, `addopts = "-q"`).
- Model storage convention: flat `org/name/` under `/Users/stuart/.omlx/models`. Not the HF blobs-and-snapshots layout.
- Disk: 156 GiB free on `/System/Volumes/Data`. Task 1's download needs 62.4 GB and the whole task chain peaks near 91 GB. Check `df -h /Users/stuart` before Task 6.

---

## File Structure

| File | Responsibility | Change |
|---|---|---|
| `mtplx/artifacts.py` | Appended-layer MTP key selection, beside the existing prefix selector | Modify |
| `mtplx/commands/forge.py` | Route sidecar extraction through the new selector when the config declares an appended layout | Modify |
| `mtplx/backends/registry.py` | `glm5-next-mtp` descriptor and arch-id registration | Modify |
| `tests/test_artifacts_appended_layer_mtp.py` | Key selection, non-normalization, Qwen non-regression | Create |
| `tests/test_forge_glm_sidecar.py` | End-to-end sidecar extraction over a synthetic GLM fixture | Create |
| `tests/test_registry_glm5_next.py` | `glm5_next` detection and classification | Create |

Task 1 (the download) is independent of every code task and should be started first so it runs in the background.

---

### Task 1: Start the GLM-4.7-Flash download

**Files:** none (operational task)

**Interfaces:**
- Produces: `/Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash/` — a complete BF16 source checkout, 62.4 GB, 47 safetensors shards, used as the real-checkpoint input for Task 6.

This task has no code and no test. It exists as its own task because it takes hours and every other task can proceed while it runs.

- [ ] **Step 1: Confirm free space**

Run: `df -h /Users/stuart`

Expected: at least 100 GiB available on `/System/Volumes/Data`. If less, stop and report — do not start the download.

- [ ] **Step 2: Start the resumable download in the background**

`hf download` resumes by default. Partial-file state lives in `.cache/huggingface/download` inside the target directory, so re-running the same command after an interruption continues rather than restarts.

```bash
mkdir -p /Users/stuart/.omlx/models/zai-org
nohup hf download zai-org/GLM-4.7-Flash \
  --local-dir /Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash \
  > /tmp/glm47-download.log 2>&1 &
echo $! > /tmp/glm47-download.pid
```

- [ ] **Step 3: Verify the download started**

Run: `sleep 30; tail -5 /tmp/glm47-download.log; du -sh /Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash`

Expected: the directory size is growing and the log shows no authentication or 404 error.

- [ ] **Step 4: Record the resume command**

If the download is interrupted, re-run the exact command from Step 2. Note this in the task's completion message. Do not commit anything for this task.

---

### Task 2: Appended-layer MTP key selection in `artifacts.py`

**Files:**
- Modify: `mtplx/artifacts.py` (add beside `is_mtp_key` at line 139)
- Test: `tests/test_artifacts_appended_layer_mtp.py` (create)

**Interfaces:**
- Consumes: `mtplx.artifacts.text_config`, `mtplx.artifacts._num_mtp_layers` (both already exist in the module).
- Produces:
  - `appended_mtp_layer_range(config: dict[str, Any]) -> range` — the layer indices holding the MTP head. Empty range when the config does not declare an appended layout.
  - `is_appended_layer_mtp_key(key: str, config: dict[str, Any]) -> bool` — True when `key` starts with `model.layers.{i}.` for some `i` in that range.
  - `uses_appended_layer_mtp(config: dict[str, Any]) -> bool` — True when the config declares a non-empty appended range.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_artifacts_appended_layer_mtp.py`:

```python
"""Appended-layer MTP key selection (GLM MoE family).

GLM ships its MTP head as one extra decoder layer at index
num_hidden_layers, addressed as model.layers.{N}.*. The prefix-based
is_mtp_key() never matches it. These are pure dict/string tests.
"""

from __future__ import annotations

from mtplx.artifacts import (
    appended_mtp_layer_range,
    is_appended_layer_mtp_key,
    is_mtp_key,
    uses_appended_layer_mtp,
)

GLM_47_FLASH_CONFIG = {
    "model_type": "glm4_moe_lite",
    "num_hidden_layers": 47,
    "num_nextn_predict_layers": 1,
    "n_routed_experts": 64,
}

QWEN_CONFIG = {
    "model_type": "qwen3_next",
    "num_hidden_layers": 48,
    "mtp_num_hidden_layers": 1,
}


def test_range_is_the_layers_after_the_trunk():
    assert list(appended_mtp_layer_range(GLM_47_FLASH_CONFIG)) == [47]


def test_range_honours_multiple_nextn_layers():
    config = dict(GLM_47_FLASH_CONFIG, num_nextn_predict_layers=3)
    assert list(appended_mtp_layer_range(config)) == [47, 48, 49]


def test_range_empty_without_num_hidden_layers():
    assert list(appended_mtp_layer_range({"num_nextn_predict_layers": 1})) == []


def test_range_empty_without_nextn_layers():
    assert list(appended_mtp_layer_range({"num_hidden_layers": 47})) == []


def test_glm_mtp_keys_are_selected():
    for key in (
        "model.layers.47.eh_proj.weight",
        "model.layers.47.enorm.weight",
        "model.layers.47.shared_head.norm.weight",
        "model.layers.47.mlp.experts.0.gate_proj.weight",
    ):
        assert is_appended_layer_mtp_key(key, GLM_47_FLASH_CONFIG), key


def test_trunk_keys_are_not_selected():
    for key in (
        "model.layers.46.self_attn.q_proj.weight",
        "model.layers.4.mlp.experts.0.gate_proj.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
    ):
        assert not is_appended_layer_mtp_key(key, GLM_47_FLASH_CONFIG), key


def test_layer_index_match_is_exact_not_prefix():
    # layers.470 must not match the layers.47 range.
    assert not is_appended_layer_mtp_key(
        "model.layers.470.eh_proj.weight", GLM_47_FLASH_CONFIG
    )


def test_uses_appended_layer_mtp_true_for_glm():
    assert uses_appended_layer_mtp(GLM_47_FLASH_CONFIG) is True


def test_uses_appended_layer_mtp_false_without_declaration():
    assert uses_appended_layer_mtp({"num_hidden_layers": 47}) is False


def test_prefix_selector_still_ignores_glm_keys():
    # The existing prefix path is untouched; GLM keys were never its business.
    assert is_mtp_key("model.layers.47.eh_proj.weight") is False
    assert is_mtp_key("mtp.layers.0.eh_proj.weight") is True


def test_qwen_prefix_keys_unaffected_by_the_new_selector():
    # Qwen stores its head under mtp.*, so the appended selector must not
    # claim it even though the Qwen config declares mtp_num_hidden_layers.
    assert is_appended_layer_mtp_key("mtp.layers.0.fc.weight", QWEN_CONFIG) is False
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/test_artifacts_appended_layer_mtp.py -v`

Expected: FAIL at import — `ImportError: cannot import name 'appended_mtp_layer_range' from 'mtplx.artifacts'`.

- [ ] **Step 3: Write the implementation**

In `mtplx/artifacts.py`, insert immediately after `_num_mtp_layers` (which ends at line 151). `_num_mtp_layers` already reads `mtp_num_hidden_layers`, `num_nextn_predict_layers`, and the nested text config, so reuse it rather than re-reading the config.

```python
def appended_mtp_layer_range(config: dict[str, Any]) -> range:
    """Layer indices holding an appended-layer MTP head.

    GLM MoE checkpoints ship the MTP head as extra decoder layers starting
    at ``num_hidden_layers`` (``model.layers.47.*`` for GLM-4.7-Flash),
    rather than under an ``mtp.`` prefix.  Returns an empty range when the
    config does not describe that layout.
    """
    tcfg = text_config(config)
    start = int(tcfg.get("num_hidden_layers") or config.get("num_hidden_layers") or 0)
    count = _num_mtp_layers(config)
    if start <= 0 or count <= 0:
        return range(0)
    return range(start, start + count)


def uses_appended_layer_mtp(config: dict[str, Any]) -> bool:
    return len(appended_mtp_layer_range(config)) > 0


def is_appended_layer_mtp_key(key: str, config: dict[str, Any]) -> bool:
    text = str(key)
    return any(
        text.startswith(f"model.layers.{index}.")
        for index in appended_mtp_layer_range(config)
    )
```

The trailing dot in the f-string is what makes `layers.470` fail to match `layers.47`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/test_artifacts_appended_layer_mtp.py -v`

Expected: PASS, 11 tests.

- [ ] **Step 5: Run the existing artifacts suite for regressions**

Run: `pytest tests/test_artifacts.py tests/test_forge_mtp_norm_convention.py -q`

Expected: PASS, no new failures. The change is purely additive.

- [ ] **Step 6: Commit**

```bash
git add mtplx/artifacts.py tests/test_artifacts_appended_layer_mtp.py
git commit -m "feat(artifacts): select appended-layer MTP keys for GLM MoE

GLM ships its MTP head as one extra decoder layer at index
num_hidden_layers, addressed as model.layers.{N}.*. The prefix-based
is_mtp_key() over (\"mtp.\", \"language_model.mtp.\") never matches it, so
forge extracts nothing and builds a GLM pack with no head.

Adds appended_mtp_layer_range / uses_appended_layer_mtp /
is_appended_layer_mtp_key beside the prefix selector. The prefix path is
untouched, so Qwen and Gemma behaviour is unchanged."
```

---

### Task 3: Route forge sidecar extraction through the appended selector

**Files:**
- Modify: `mtplx/commands/forge.py:1657` (`_extract_embedded_mtp`), and `_ensure_mtp_sidecar` at line 1613
- Test: `tests/test_forge_glm_sidecar.py` (create)

**Interfaces:**
- Consumes: `appended_mtp_layer_range`, `uses_appended_layer_mtp`, `is_appended_layer_mtp_key` from Task 2.
- Produces: `_extract_embedded_mtp(source, target, *, sanitize_values=False)` returns `True` for a GLM source directory and writes `target` containing the appended layer's tensors under their original `model.layers.{N}.*` names.

`_extract_embedded_mtp` currently reads `source / "model.safetensors.index.json"`, selects with `artifacts.is_mtp_key`, and rewrites names with `artifacts.normalize_mtp_key`. For GLM the selection changes and the rename is skipped.

- [ ] **Step 1: Write the failing test**

Create `tests/test_forge_glm_sidecar.py`:

```python
"""Forge sidecar extraction for GLM appended-layer MTP.

Builds a synthetic two-layer GLM MoE source directory whose layer 2 is the
MTP head, runs the forge extractor, and asserts the sidecar carries the
appended layer under its original key names.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from mtplx.commands.forge import _extract_embedded_mtp

GLM_CONFIG = {
    "model_type": "glm4_moe_lite",
    "num_hidden_layers": 2,
    "num_nextn_predict_layers": 1,
    "n_routed_experts": 2,
}

TRUNK_KEYS = (
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.1.self_attn.q_proj.weight",
    "model.layers.1.mlp.experts.0.gate_proj.weight",
    "lm_head.weight",
)

MTP_KEYS = (
    "model.layers.2.eh_proj.weight",
    "model.layers.2.enorm.weight",
    "model.layers.2.hnorm.weight",
    "model.layers.2.shared_head.norm.weight",
    "model.layers.2.self_attn.q_proj.weight",
    "model.layers.2.mlp.experts.0.gate_proj.weight",
    "model.layers.2.mlp.experts.1.gate_proj.weight",
)


@pytest.fixture
def glm_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(GLM_CONFIG), encoding="utf-8")

    weight_map = {}
    trunk = {key: np.ones((4, 4), dtype=np.float32) for key in TRUNK_KEYS}
    mtp = {key: np.full((4, 4), 2.0, dtype=np.float32) for key in MTP_KEYS}
    save_file(trunk, str(source / "model-00001-of-00002.safetensors"))
    save_file(mtp, str(source / "model-00002-of-00002.safetensors"))
    for key in TRUNK_KEYS:
        weight_map[key] = "model-00001-of-00002.safetensors"
    for key in MTP_KEYS:
        weight_map[key] = "model-00002-of-00002.safetensors"
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return source


def test_extractor_reports_success_for_glm(glm_source, tmp_path):
    target = tmp_path / "mtp.safetensors"
    assert _extract_embedded_mtp(glm_source, target) is True
    assert target.exists()


def test_sidecar_holds_exactly_the_appended_layer(glm_source, tmp_path):
    target = tmp_path / "mtp.safetensors"
    _extract_embedded_mtp(glm_source, target)
    assert set(load_file(str(target))) == set(MTP_KEYS)


def test_sidecar_keys_are_not_normalised(glm_source, tmp_path):
    # glm_mtp_patch._rewrite_glm_mtp_weights branches on the literal
    # "model.layers.{start+i}." form and derives the local index from it.
    # Rewriting to "mtp.layers.2.*" would yield local index 2, not 0.
    target = tmp_path / "mtp.safetensors"
    _extract_embedded_mtp(glm_source, target)
    keys = set(load_file(str(target)))
    assert all(key.startswith("model.layers.2.") for key in keys)
    assert not any(key.startswith("mtp.") for key in keys)


def test_trunk_tensors_are_excluded(glm_source, tmp_path):
    target = tmp_path / "mtp.safetensors"
    _extract_embedded_mtp(glm_source, target)
    keys = set(load_file(str(target)))
    for key in TRUNK_KEYS:
        assert key not in keys


def test_values_pass_through_unmodified(glm_source, tmp_path):
    # No delta-norm shift on the GLM path.
    target = tmp_path / "mtp.safetensors"
    _extract_embedded_mtp(glm_source, target)
    loaded = load_file(str(target))
    for value in loaded.values():
        assert np.allclose(value, 2.0)


def test_returns_false_when_no_appended_layer_present(tmp_path):
    source = tmp_path / "bare"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps({"model_type": "glm4_moe_lite", "num_hidden_layers": 2}),
        encoding="utf-8",
    )
    trunk = {key: np.ones((4, 4), dtype=np.float32) for key in TRUNK_KEYS}
    save_file(trunk, str(source / "model-00001-of-00001.safetensors"))
    (source / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in TRUNK_KEYS},
            }
        ),
        encoding="utf-8",
    )
    assert _extract_embedded_mtp(source, tmp_path / "mtp.safetensors") is False
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_forge_glm_sidecar.py -v`

Expected: FAIL. `test_extractor_reports_success_for_glm` asserts `True` but gets `False`, because `is_mtp_key` matches no GLM key.

- [ ] **Step 3: Write the implementation**

In `mtplx/commands/forge.py`, replace the body of `_extract_embedded_mtp` (line 1657) with a version that picks the selector from the source config:

```python
def _extract_embedded_mtp(
    source: Path,
    target: Path,
    *,
    sanitize_values: bool = False,
) -> bool:
    index_path = source / "model.safetensors.index.json"
    if not index_path.exists():
        return False
    index = _load_json(index_path)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict):
        return False

    config_path = source / "config.json"
    config = _load_json(config_path) if config_path.exists() else {}
    appended = artifacts.uses_appended_layer_mtp(config)
    if appended:
        # GLM MoE: the head is an extra decoder layer addressed by index.
        # Keys stay unnormalised — glm_mtp_patch derives the local MTP index
        # from the literal "model.layers.{start+i}." form.
        mtp_keys = [
            key
            for key in weight_map
            if artifacts.is_appended_layer_mtp_key(str(key), config)
        ]
        key_transform = None
    else:
        mtp_keys = [key for key in weight_map if artifacts.is_mtp_key(str(key))]
        key_transform = artifacts.normalize_mtp_key
    if not mtp_keys:
        return False

    by_file: dict[str, list[str]] = {}
    for key in mtp_keys:
        filename = str(weight_map[key])
        by_file.setdefault(filename, []).append(key)
    _copy_safetensors_subset(
        source,
        by_file,
        target,
        key_transform=key_transform,
        sanitize_values=sanitize_values,
    )
    return True
```

`_copy_safetensors_subset` already accepts `key_transform: Callable[[str], str] | None`, so `None` means "keep the original names". No change is needed there.

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_forge_glm_sidecar.py -v`

Expected: PASS, 6 tests.

- [ ] **Step 5: Verify the Qwen path did not regress**

Run: `pytest tests/test_forge_cli.py tests/test_forge_mixed_convert.py tests/test_forge_mtp_norm_convention.py tests/test_artifacts.py -q`

Expected: PASS, no new failures.

- [ ] **Step 6: Commit**

```bash
git add mtplx/commands/forge.py tests/test_forge_glm_sidecar.py
git commit -m "feat(forge): extract the GLM appended MTP layer into mtp.safetensors

_extract_embedded_mtp selected keys with the prefix-based is_mtp_key, so
a GLM source yielded nothing and the build completed with no head. It now
picks the selector from the source config: appended-layer layouts select
model.layers.{N}.* and keep those names, everything else keeps the
prefix path and its normalisation."
```

---

### Task 4: Pin the Qwen-only norm sanitisation

**Files:**
- Modify: `tests/test_forge_glm_sidecar.py` (append)
- Read only: `mtplx/commands/forge.py:1642` (`_should_sanitize_extracted_mtp_weights`)

**Interfaces:**
- Consumes: `_should_sanitize_extracted_mtp_weights` from `mtplx.commands.forge`.
- Produces: nothing. This task adds a regression guard only.

`_should_sanitize_extracted_mtp_weights` returns True only for `qwen3_5` / `qwen3next` / `qwen3_next` markers. GLM has no absolute-delta-norm convention, so the +1.0 restoration must never run on GLM tensors. That is correct today by accident of the marker list; this task makes it correct on purpose.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_forge_glm_sidecar.py`:

```python
from mtplx.commands.forge import _should_sanitize_extracted_mtp_weights


def test_glm_never_takes_the_qwen_norm_shift():
    # GLM norms are absolute. Applying Qwen's +1.0 delta restoration would
    # shift every MTP RMSNorm and collapse acceptance (see #306).
    assert _should_sanitize_extracted_mtp_weights(GLM_CONFIG) is False
    assert (
        _should_sanitize_extracted_mtp_weights(
            {"model_type": "glm4_moe", "architectures": ["Glm4MoeForCausalLM"]}
        )
        is False
    )
    assert (
        _should_sanitize_extracted_mtp_weights({"model_type": "glm5_next"}) is False
    )


def test_qwen_still_takes_the_norm_shift():
    assert (
        _should_sanitize_extracted_mtp_weights({"model_type": "qwen3_next"}) is True
    )
```

- [ ] **Step 2: Run the test**

Run: `pytest tests/test_forge_glm_sidecar.py -v -k norm_shift`

Expected: PASS immediately. This is a characterisation test — it documents and locks existing correct behaviour rather than driving a change. If it fails, the marker list has drifted and that is a real bug to fix before continuing.

- [ ] **Step 3: Commit**

```bash
git add tests/test_forge_glm_sidecar.py
git commit -m "test(forge): pin the Qwen-only MTP norm shift against GLM

_should_sanitize_extracted_mtp_weights keys on qwen3_5/qwen3next markers,
so GLM already avoids the +1.0 delta-norm restoration. Lock that in
before the GLM extraction path starts feeding it tensors."
```

---

### Task 5: `glm5_next` registry descriptor (PR 0)

**Files:**
- Modify: `mtplx/backends/registry.py` — `SUPPORTED_ARCH_IDS` at line 14, and the descriptor table beside `glm4-moe-lite-mtp`
- Test: `tests/test_registry_glm5_next.py` (create)

**Interfaces:**
- Consumes: `ArchitectureSupport` (line 88), `architecture_support_for` (line 622), `architecture_catalog` (line 618).
- Produces: arch id `"glm5-next-mtp"` resolvable through `architecture_support_for`, and present in `architecture_catalog()`.

The support level is `recognized-backend-pending` **for now**. Per spec §4 PR 0, it is re-set from PR 3 evidence before the stack is submitted. Leave a comment saying so, so nobody promotes it by accident.

- [ ] **Step 1: Write the failing test**

Create `tests/test_registry_glm5_next.py`:

```python
"""glm5_next (GLM-5.3-Flash) architecture recognition.

Detection and classification only. The runtime backend arrives in a later
PR; this pins that MTPLX names the architecture instead of failing on an
unknown model_type.
"""

from __future__ import annotations

from mtplx.backends.registry import (
    SUPPORTED_ARCH_IDS,
    architecture_catalog,
    architecture_support_for,
)


def test_arch_id_is_registered():
    assert "glm5-next-mtp" in SUPPORTED_ARCH_IDS


def test_descriptor_resolves():
    support = architecture_support_for("glm5-next-mtp")
    assert support is not None
    assert support.family == "glm"
    assert support.display_name


def test_descriptor_is_pending_not_runnable():
    support = architecture_support_for("glm5-next-mtp")
    assert support.support_level == "recognized-backend-pending"
    assert support.runtime_compatibility == "recognized-backend-pending"
    assert support.can_run_verified is False
    assert support.backend is None


def test_aliases_cover_the_model_type():
    support = architecture_support_for("glm5-next-mtp")
    assert "glm5_next" in support.aliases


def test_descriptor_is_in_the_public_catalog():
    ids = {entry["arch_id"] for entry in architecture_catalog()}
    assert "glm5-next-mtp" in ids


def test_notes_record_why_it_is_pending():
    support = architecture_support_for("glm5-next-mtp")
    assert "mlx-vlm" in support.notes.lower()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_registry_glm5_next.py -v`

Expected: FAIL — `"glm5-next-mtp" not in SUPPORTED_ARCH_IDS`, and `architecture_support_for` returns `None`.

- [ ] **Step 3: Register the arch id**

In `mtplx/backends/registry.py`, add to `SUPPORTED_ARCH_IDS` (line 14) after `"glm4-moe-lite-mtp"`:

```python
    "glm5-next-mtp",
```

- [ ] **Step 4: Add the descriptor**

Insert immediately after the `"glm4-moe-lite-mtp"` entry (which ends just before `"glm-ocr-mtp"` at line ~385):

```python
    "glm5-next-mtp": ArchitectureSupport(
        arch_id="glm5-next-mtp",
        display_name="GLM-5.3-Flash (glm5_next) MTP",
        family="glm",
        backend=None,
        support_level="recognized-backend-pending",
        runtime_compatibility="recognized-backend-pending",
        can_run_verified=False,
        aliases=("glm5_next", "glm5_next_mtp"),
        family_gate="appended-layer-mtp-markers",
        references=(
            "https://huggingface.co/zai-org/GLM-5.3-Flash",
            "https://recipes.vllm.ai/zai-org/GLM-5.3-Flash",
        ),
        notes=(
            "GLM-5.3-Flash is a 320B-total / 18B-active multimodal MoE: KDA "
            "linear attention, periodic sparse attention, "
            "manifold-constrained hyper-connections, a vision tower, and one "
            "native MTP prediction layer. It loads under mlx-vlm rather than "
            "mlx-lm, which MTPLX does not depend on yet, so this entry is "
            "recognition only. The support level is provisional and is set "
            "from real runtime evidence before the GLM stack is submitted; "
            "do not promote it without acceptance and tok/s rows."
        ),
    ),
```

- [ ] **Step 5: Run the test to verify it passes**

Run: `pytest tests/test_registry_glm5_next.py -v`

Expected: PASS, 6 tests.

- [ ] **Step 6: Run the full registry and compatibility suites**

Run: `pytest tests/ -q -k "registry or compat or architecture"`

Expected: PASS. Several tests assert over the full catalog; if one asserts an exact arch-id count or an exact set, update that assertion to include `glm5-next-mtp` and mention the update in the commit message.

- [ ] **Step 7: Commit**

```bash
git add mtplx/backends/registry.py tests/test_registry_glm5_next.py
git commit -m "feat(registry): recognise glm5_next (GLM-5.3-Flash)

MTPLX exited on an unknown model_type for GLM-5.3-Flash. Adds the
glm5-next-mtp descriptor so inspect names the architecture and reports
backend-pending instead.

Recognition only: glm5_next loads under mlx-vlm, which MTPLX does not
depend on. The support level is provisional and gets set from real
runtime evidence before the GLM stack is submitted."
```

---

### Task 6: Forge a real GLM-4.7-Flash pack

**Files:** none (verification task — no source changes expected)

**Interfaces:**
- Consumes: Task 1's download, and the extractor from Tasks 2–4.
- Produces: a forged GLM-4.7-Flash MLX pack with a real `mtp.safetensors`, at `/Users/stuart/.omlx/models/forge-out/`. This is PR 2's input.

This is the first time the extractor meets a real checkpoint. Treat surprises as findings, not as blockers to route around.

- [ ] **Step 1: Confirm the download is complete**

```bash
du -sh /Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash
ls /Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash/*.safetensors | wc -l
df -h /Users/stuart
```

Expected: ~62 GB, 47 shards, and at least 30 GiB still free. If the shard count is short, re-run the Task 1 download command to resume.

- [ ] **Step 2: Confirm the source carries the MTP layer**

```bash
python3 -c "
import json
p='/Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash/model.safetensors.index.json'
w=json.load(open(p))['weight_map']
hits=sorted(k for k in w if k.startswith('model.layers.47.'))
print('layer-47 tensors:', len(hits))
print(hits[:5])
"
```

Expected: a non-zero count, including `model.layers.47.eh_proj.weight`.

- [ ] **Step 3: Run the forge build**

The invocation below is verified against `mtplx forge build --help` on this
checkout. `forge build` takes no positional argument: the source is `--repo`,
and `--recipe`, `--branded-name`, `--out`, and `--run-id` are all required.

`MTPLX_FORGE_MODEL_ROOT` sets where the branded artifact lands
(`_default_model_root`, `mtplx/commands/forge.py:3739`). Without it forge falls
back to `~/Documents/MTPLX/models` or `~/.mtplx/models`. Point it at the
project's model store so the 17 GB output is not misplaced.

Note `python3 -m mtplx` does NOT work — the package has no `__main__`. Use the
console script at `.venv/bin/mtplx`.

```bash
mkdir -p /Users/stuart/.omlx/models/forge-out
MTPLX_FORGE_MODEL_ROOT=/Users/stuart/.omlx/models \
.venv/bin/mtplx forge build \
  --repo /Users/stuart/.omlx/models/zai-org/GLM-4.7-Flash \
  --out /Users/stuart/.omlx/models/forge-out \
  --run-id glm47-flash-001 \
  --recipe '{"body_bits":4,"body_group_size":64,"body_mode":"affine","mtp_policy":"keep_bf16"}' \
  --branded-name GLM-4.7-Flash-MTPLX-Speed \
  2>&1 | tee /tmp/glm47-forge.log
```

The recipe is the standard 4-bit body / BF16 MTP shape used throughout
`tests/test_forge_cli.py`. `mtp_policy: keep_bf16` is what makes the extractor
copy the MTP layer at source precision rather than requantize it.

This is a long run. Start it with `run_in_background` and watch the phase files
rather than blocking on it.

- [ ] **Step 4: Check the phase files**

```bash
RUN=/Users/stuart/.omlx/models/forge-out/glm47-flash-001
cat "$RUN/convert.json" "$RUN/calibrate.json" 2>/dev/null
grep -i "sidecar\|mtp" /tmp/glm47-forge.log | tail -20
```

Expected: `calibrate.json` reaches `label: "pack_sidecar"`, `finished: true`. The log must NOT contain "no standalone MTP sidecar extracted" — that string means the extractor still found nothing, which is the exact bug Task 3 fixed.

- [ ] **Step 5: Verify the sidecar**

```bash
python3 -c "
import json,glob
from safetensors.numpy import load_file
out=glob.glob('/Users/stuart/.omlx/models/forge-out/*/mtp.safetensors')
print('sidecar:', out)
t=load_file(out[0])
print('tensors:', len(t))
print('sample:', sorted(t)[:5])
assert any(k.startswith('model.layers.47.') for k in t), 'keys were normalised'
"
```

Expected: the sidecar exists, holds the layer-47 tensor set, and the keys retain the `model.layers.47.` form.

- [ ] **Step 6: Confirm inspect reports MTP weights present**

```bash
python3 -m mtplx inspect "$(dirname "$(ls /Users/stuart/.omlx/models/forge-out/*/mtp.safetensors | head -1)")" --json | head -40
```

Expected: the report names the GLM architecture and does not claim the model has no MTP weights.

- [ ] **Step 7: Record the result**

Write the outcome into the task completion message: the forge invocation used, the sidecar tensor count and size, and any defect found. If a code change was needed, commit it separately with a message naming the real-checkpoint symptom that motivated it.

This task ends PR 1. PR 2 begins by loading this artifact through `GLMMTPBackend`.

---

## Self-Review

**Spec coverage.** Spec §4 PR 0 → Task 5. Spec §4 PR 1 items 1 and 3 → Tasks 2 and 3. Item 2 (unnormalised keys) → Task 3 Step 1 `test_sidecar_keys_are_not_normalised` and the Task 3 implementation's `key_transform=None`. Item 4 (Qwen-only sanitisation) → Task 4. Item 5 (provenance) is untouched code verified in Task 6 Step 6. Spec §5 disk budget → Task 1 Step 1 and Task 6 Step 1. Spec §6 testing strategy → fixture-based Tasks 2–5, real-checkpoint Task 6.

**Not covered here, by design.** Spec §4 PR 0's memory-planner extension is deferred: it needs the GLM-5.3-Flash config shape, which is a PR 3 concern, and the descriptor alone satisfies the "does not crash" requirement. Flag this to the spec owner rather than silently dropping it. PRs 2 and 3 get their own plan after Task 6 reports.

**Placeholder scan.** No TBD, TODO, or "handle edge cases". Every code step carries real code. Task 6 Steps 3 and 6 name a fallback (read `--help` and the contract doc) rather than leaving the invocation blank, because the exact required flag set is not readable without running the CLI.

**Type consistency.** `appended_mtp_layer_range` returns `range` and is used with `len()` in `uses_appended_layer_mtp` and iterated in `is_appended_layer_mtp_key` — consistent. `_extract_embedded_mtp` keeps its existing signature and `bool` return. `key_transform` is `Callable[[str], str] | None`, matching `_copy_safetensors_subset`'s existing parameter. `GLM_CONFIG` is defined in Task 3's test file and reused by Task 4, which appends to that same file.
