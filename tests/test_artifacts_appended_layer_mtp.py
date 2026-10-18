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
