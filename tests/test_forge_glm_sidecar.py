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

from mtplx import artifacts
from mtplx.commands.forge import _extract_embedded_mtp

QWEN_CONFIG = {
    "model_type": "qwen3_next",
    "num_hidden_layers": 2,
    "mtp_num_hidden_layers": 1,
}

QWEN_TRUNK_KEYS = (
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.1.self_attn.q_proj.weight",
    "lm_head.weight",
)

QWEN_MTP_KEYS = (
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.fc.weight",
    "mtp.norm.weight",
)


@pytest.fixture
def qwen_source(tmp_path):
    source = tmp_path / "qwen_source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(QWEN_CONFIG), encoding="utf-8")

    weight_map = {}
    trunk = {key: np.ones((4, 4), dtype=np.float32) for key in QWEN_TRUNK_KEYS}
    mtp = {key: np.full((4, 4), 2.0, dtype=np.float32) for key in QWEN_MTP_KEYS}
    save_file(trunk, str(source / "model-00001-of-00002.safetensors"))
    save_file(mtp, str(source / "model-00002-of-00002.safetensors"))
    for key in QWEN_TRUNK_KEYS:
        weight_map[key] = "model-00001-of-00002.safetensors"
    for key in QWEN_MTP_KEYS:
        weight_map[key] = "model-00002-of-00002.safetensors"
    # Deliberately no "model.layers.2.*" keys: if the extractor ever tried
    # the appended-layer selector before (or instead of) the prefix
    # selector, it would find zero matching keys here and return False,
    # silently shipping a Qwen pack with no MTP sidecar at all.
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )
    return source


def test_qwen_prefix_selector_wins_over_appended_layer_selector(qwen_source, tmp_path):
    # Regression guard: QWEN_CONFIG declares both num_hidden_layers and
    # mtp_num_hidden_layers, so artifacts.uses_appended_layer_mtp(QWEN_CONFIG)
    # is True. The extractor must still try the "mtp." prefix selector
    # FIRST and succeed on it, never fall through to the appended-layer
    # selector (which would match nothing here and return False). If the
    # selector order is ever reversed, this test fails with an empty or
    # missing sidecar instead of the extractor silently producing nothing.
    assert artifacts.uses_appended_layer_mtp(QWEN_CONFIG) is True

    target = tmp_path / "mtp.safetensors"
    assert _extract_embedded_mtp(qwen_source, target) is True

    loaded = load_file(str(target))
    assert loaded, "sidecar must not be empty: the prefix path must win for Qwen"
    expected = {artifacts.normalize_mtp_key(key) for key in QWEN_MTP_KEYS}
    assert set(loaded) == expected
    assert all(key.startswith("mtp.") for key in loaded)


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
