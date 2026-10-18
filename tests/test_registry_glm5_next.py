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
