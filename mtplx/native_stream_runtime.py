"""Explicit local CLI handoff to the registered, guarded native runtimes.

This is not the Python MLX backend or the native app's daemon health contract.
The supervisor owns the native process, GPU reservation and memory guard.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

MODEL_ID = "deepseek-v4.1-flash-1017-exl3-2.9-stream"
MANIFEST_NAME = "deepseek-v4.1-flash-1017.json"
QWEN_ID = "Qwen3.8-27B-RedTeam-Q4_K_M"
FAST_ID = "deepseek-v4.1-flash-1017-iq1-fast"
PROFILES = {FAST_ID: ("deepseek-v4.1-flash-1017-iq1-fast.json", 16531), MODEL_ID: (MANIFEST_NAME, 66560), QWEN_ID: ("qwen3.8-27b-redteam.json", 131072)}


def _absolute_file(value: Any, label: str, *, executable: bool = False) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"Native runtime {label} must be an absolute path")
    path = Path(value)
    if not path.is_file() or (executable and not os.access(path, os.X_OK)):
        raise ValueError(f"Native runtime {label} is missing or not executable")
    return path


def native_launch_command(args: Any, manifest_path: Path | None = None) -> list[str] | None:
    """Return the exact supervisor argv, or None for every unrelated model."""
    requested = str(getattr(args, "model", "") or "")
    path_request = requested.startswith(("/", "~"))
    if requested not in PROFILES and not path_request:
        return None
    if manifest_path is None:
        directory = Path.home() / ".mtplx" / "runtimes"
        if requested in PROFILES:
            manifest_path = directory / PROFILES[requested][0]
        else:
            for name, _ in PROFILES.values():
                candidate = directory / name
                result = native_launch_command(args, candidate)
                if result is not None:
                    return result
            return None
    manifest = manifest_path
    if not manifest.is_file():
        if requested in PROFILES:
            raise ValueError(f"Native runtime is not registered: {manifest}")
        return None
    try:
        cfg = json.loads(manifest.read_text())
    except (OSError, ValueError) as exc:
        if path_request:
            return None
        raise ValueError("Native runtime manifest is unreadable") from exc
    if not isinstance(cfg, dict):
        if path_request:
            return None
        raise ValueError("Native runtime manifest must be an object")
    model_path = cfg.get("model_path")
    identity = cfg.get("model_id")
    if path_request:
        if not isinstance(model_path, str) or Path(requested).expanduser().resolve() != Path(model_path).expanduser().resolve():
            return None
    elif identity != requested:
        raise ValueError("Native runtime manifest model_id does not match requested model")
    if identity not in PROFILES:
        raise ValueError("Native runtime manifest model_id is not supported")
    context = PROFILES[identity][1]
    valid_contexts = {context}
    if identity == FAST_ID:
        valid_contexts = {16531, 32768, 65536, 131072}
        context = cfg.get("context")
    model = Path(model_path) if isinstance(model_path, str) else Path()
    valid_model = (model / "config.json").is_file() if identity in {MODEL_ID, FAST_ID} else model.is_file() and model.suffix.lower() == ".gguf"
    if not isinstance(model_path, str) or not model.is_absolute() or not valid_model:
        raise ValueError("Native runtime model_path must contain the registered local model")
    if type(cfg.get("context")) is not int or cfg.get("context") not in valid_contexts:
        raise ValueError(f"Native profile requires a validated context: {sorted(valid_contexts)}")
    flags = set(getattr(args, "_cli_flags", set()) or set())
    allowed = {"model", "host", "port", "json", "max-tokens", "temperature", "default-temperature", "context-window"}
    unsupported = sorted(flags - allowed)
    if unsupported:
        raise ValueError("Native runtime CLI does not support: " + ", ".join("--" + f for f in unsupported))
    # These explicit values are compatible no-ops, not silently reinterpreted
    # Python-backend settings. Sampling can also be set per OpenAI request.
    if "max-tokens" in flags and getattr(args, "max_response_tokens", None) != 8192:
        raise ValueError("Native runtime serve --max-tokens must be 8192; use the request max_tokens for a smaller response")
    if flags & {"temperature", "default-temperature"}:
        temp = float(getattr(args, "temperature", math.nan))
        if not math.isfinite(temp) or temp != 0:
            raise ValueError("Native runtime serve temperature must be 0; sampling overrides belong in the API request")
    if "context-window" in flags and getattr(args, "context_window", None) != context:
        raise ValueError(f"Native context-window must be {context}")
    # Do not silently discard configured authentication on this loopback-only
    # native route; the current supervisor profile has no auth forwarding seam.
    if getattr(args, "api_key", None) or getattr(args, "api_key_file", None):
        raise ValueError("Native runtime CLI does not yet forward MTPLX authentication settings")
    host = str(getattr(args, "host", "127.0.0.1"))
    if host != "127.0.0.1":
        raise ValueError("Native runtime profile binds only to 127.0.0.1")
    port = getattr(args, "port", 8011)
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("Native runtime port must be between 1 and 65535")
    binary = _absolute_file(cfg.get("binary"), "binary", executable=True)
    expected = cfg.get("binary_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Native runtime binary_sha256 is invalid")
    digest = hashlib.sha256()
    with binary.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("Native runtime binary hash does not match the registered runtime")
    supervisor = _absolute_file(cfg.get("supervisor"), "supervisor")
    python = _absolute_file(cfg.get("python"), "python", executable=True)
    return [str(python), str(supervisor), "--manifest", str(manifest.resolve()), "--host", host, "--port", str(port)]


def maybe_serve_native(args: Any) -> int | None:
    """Dispatch before any Python model load, retaining the supervisor's PID."""
    try:
        command = native_launch_command(args)
    except (OSError, ValueError, TypeError) as exc:
        print(f"mtplx: {exc}", file=sys.stderr)
        return 2
    if command is None:
        return None
    print("MTPLX registered native runtime: guarded local server profile", file=sys.stderr, flush=True)
    os.execve(command[0], command, dict(os.environ))
    return 1  # exec does not return; useful only for an injected test double.
