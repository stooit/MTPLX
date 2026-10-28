from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from mtplx import native_stream_runtime as native


@pytest.fixture
def registered(tmp_path):
    binary = tmp_path / "native-server"
    binary.write_bytes(b"test binary, never executed")
    binary.chmod(0o755)
    supervisor = tmp_path / "supervisor.py"
    supervisor.write_text("raise AssertionError('must not execute')\n")
    model = tmp_path / "pack"
    model.mkdir()
    (model / "config.json").write_text("{}")
    manifest = tmp_path / "runtime.json"
    config = dict(model_id=native.MODEL_ID, model_path=str(model), context=66560,
                  binary=str(binary), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  supervisor=str(supervisor), python=sys.executable)
    manifest.write_text(json.dumps(config))
    return manifest, config


def args(**changes):
    values = dict(model=native.MODEL_ID, host="127.0.0.1", port=8011,
                  _cli_flags={"model", "host", "port"})
    values.update(changes)
    return SimpleNamespace(**values)


def test_exact_id_and_registered_path_dispatch_only(registered, tmp_path):
    manifest, config = registered
    expected = [sys.executable, config["supervisor"], "--manifest", str(manifest),
                "--host", "127.0.0.1", "--port", "8011"]
    assert native.native_launch_command(args(), manifest) == expected
    assert native.native_launch_command(args(model=config["model_path"]), manifest) == expected
    assert native.native_launch_command(args(model="other/model"), manifest) is None
    assert native.native_launch_command(args(model=str(tmp_path / "other")), manifest) is None
    assert native.native_launch_command(args(model="other/model"), tmp_path / "missing") is None


def test_host_port_and_unsupported_flags_fail_closed(registered):
    manifest, _ = registered
    for changes in ({"host": "0.0.0.0"}, {"port": 0}, {"port": 65536},
                    {"_cli_flags": {"model", "profile"}}, {"api_key": "not-forwarded"}):
        with pytest.raises(ValueError):
            native.native_launch_command(args(**changes), manifest)
    assert native.native_launch_command(args(port=8022), manifest)[-1] == "8022"


def test_explicit_compatible_defaults_only(registered):
    manifest, _ = registered
    a = args(_cli_flags={"model", "max-tokens", "temperature", "context-window"},
             max_response_tokens=8192, temperature=0.0, context_window=66560)
    assert native.native_launch_command(a, manifest)
    a.temperature = 0.6
    with pytest.raises(ValueError, match="temperature"):
        native.native_launch_command(a, manifest)


def test_binary_hash_mismatch_and_missing_registration(registered, tmp_path):
    manifest, config = registered
    Path(config["binary"]).write_bytes(b"changed binary")
    with pytest.raises(ValueError, match="hash"):
        native.native_launch_command(args(), manifest)
    with pytest.raises(ValueError, match="not registered"):
        native.native_launch_command(args(), tmp_path / "missing")


def test_public_hook_precedes_python_runtime_resolution(monkeypatch):
    from mtplx.commands import public
    monkeypatch.setattr(native, "maybe_serve_native", lambda a: 77)
    monkeypatch.setattr(public, "_resolve_runtime_options_on_args",
                        lambda *a, **k: pytest.fail("Python backend must not be resolved"))
    assert public.cmd_serve_public(args()) == 77


def test_qwen_gguf_registration_context_and_path(registered, tmp_path):
    manifest, config = registered
    gguf = tmp_path / "qwen.gguf"
    gguf.write_bytes(b"fixture, never loaded")
    config.update(model_id=native.QWEN_ID, model_path=str(gguf), context=131072,
                  service_owner="mtplx-qwen-redteam-service")
    manifest.write_text(json.dumps(config))
    assert native.native_launch_command(args(model=native.QWEN_ID), manifest)
    assert native.native_launch_command(args(model=str(gguf)), manifest)
    with pytest.raises(ValueError, match="context-window"):
        native.native_launch_command(args(model=native.QWEN_ID, _cli_flags={"model", "context-window"}, context_window=66560), manifest)
    with pytest.raises(ValueError, match="model_id"):
        native.native_launch_command(args(), manifest)

def test_fast_iq1_context_is_separate_from_existing_64k_profile(registered):
    manifest, config = registered
    config.update(model_id=native.FAST_ID, context=16531)
    manifest.write_text(json.dumps(config))
    assert native.native_launch_command(args(model=native.FAST_ID), manifest)
    config['context']=66560
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='16531'):
        native.native_launch_command(args(model=native.FAST_ID), manifest)

@pytest.mark.parametrize('context',[32768,65536,131072])
def test_fast_profile_long_context_is_forwarded_and_wrong_explicit_window_rejected(registered,context):
    manifest,config=registered
    config.update(model_id=native.FAST_ID,context=context)
    manifest.write_text(json.dumps(config))
    assert native.native_launch_command(args(model=native.FAST_ID),manifest)
    assert native.native_launch_command(args(model=native.FAST_ID,_cli_flags={'model','context-window'},context_window=context),manifest)
    with pytest.raises(ValueError,match='context-window'):
        native.native_launch_command(args(model=native.FAST_ID,_cli_flags={'model','context-window'},context_window=16531),manifest)
