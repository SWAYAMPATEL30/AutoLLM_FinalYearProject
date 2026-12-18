"""Lightweight local Ollama client for AutoModel Studio (autollm-coder-7b).

Uses Python's standard library (urllib) so it introduces zero external runtime
dependencies and gracefully returns None when the Ollama daemon is stopped.
"""
from __future__ import annotations

import json
import os
import re
import socket
import threading
import urllib.error
import urllib.request
from typing import Optional

OLLAMA_URL = os.environ.get("AUTOMODEL_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
LLAMA_URL = os.environ.get("AUTOMODEL_LLAMA_URL", "http://127.0.0.1:11435").rstrip("/")
OLLAMA_MODEL = os.environ.get("AUTOMODEL_OLLAMA_MODEL", "autollm-coder-7b")
_LAST_ERROR = threading.local()


def _set_last_error(msg: Optional[str]) -> None:
    _LAST_ERROR.message = msg


def get_last_error() -> Optional[str]:
    """Return the last Ollama error captured on the current thread, if any."""
    return getattr(_LAST_ERROR, "message", None)


def _is_llama_server_available(timeout: float = 0.8) -> bool:
    """Return True if local llama-server (with LoRA adapter) is healthy on LLAMA_URL."""
    if not LLAMA_URL:
        return False
    try:
        req = urllib.request.Request(f"{LLAMA_URL}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


def is_ollama_available(model: Optional[str] = None, timeout: float = 1.5) -> bool:
    """Return True if local llama-server or Ollama is reachable with the target model."""
    if _is_llama_server_available(timeout=min(float(timeout), 1.0)):
        return True
    target = (model or OLLAMA_MODEL).strip()
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name", "") for m in data.get("models", [])]
        return any(n == target or n == f"{target}:latest" or n.split(":")[0] == target for n in names)
    except Exception:  # noqa: BLE001
        return False


def _post_chat_json(
    url: str,
    payload: dict,
    target: str,
    timeout: int,
    extract_fn,
) -> Optional[str]:
    """POST a chat JSON request and extract response text or record `_LAST_ERROR`."""
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                _set_last_error(f"Ollama HTTP {resp.status} from {target}.")
                return None
            data = json.loads(resp.read().decode("utf-8"))
        content = str(extract_fn(data) or "").strip()
        if not content:
            _set_last_error(f"{target} returned empty message content.")
            return None
        return content
    except (TimeoutError, socket.timeout):
        _set_last_error(f"{target} timed out after {timeout}s.")
        return None
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:200]
        except Exception:  # noqa: BLE001
            pass
        _set_last_error(f"Ollama HTTP {exc.code} from {target}: {detail or exc.reason}")
        return None
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower():
            _set_last_error(f"{target} timed out after {timeout}s.")
        else:
            _set_last_error(f"Ollama connection error for {target}: {reason}")
        return None
    except Exception as exc:  # noqa: BLE001
        _set_last_error(f"Ollama request failed for {target}: {type(exc).__name__}: {exc}")
        return None


def chat(
    messages: list[dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.2,
    num_predict: int = 1200,
    timeout: int = 180,
) -> Optional[str]:
    """Send a chat completion request to local llama-server (if running) or Ollama."""
    _set_last_error(None)
    target = (model or OLLAMA_MODEL).strip()
    if _is_llama_server_available():
        payload = {
            "model": target,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": num_predict,
        }
        return _post_chat_json(
            f"{LLAMA_URL}/v1/chat/completions",
            payload,
            target,
            timeout,
            lambda d: ((d.get("choices") or [{}])[0].get("message") or {}).get("content", ""),
        )
    payload = {
        "model": target,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    return _post_chat_json(
        f"{OLLAMA_URL}/api/chat",
        payload,
        target,
        timeout,
        lambda d: (d.get("message") or {}).get("content", ""),
    )


def extract_json(text: str) -> Optional[dict]:
    """Extract the first valid JSON object from an LLM response."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def extract_python_blocks(text: str) -> list[str]:
    """Extract fenced Python code blocks (or raw Python if unfenced)."""
    if not text:
        return []
    blocks = [b.strip() for b in re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text) if b.strip()]
    if blocks:
        return blocks
    # Fallback 1: unclosed fenced python block (truncated at token limit)
    unclosed = re.findall(r"```(?:python|py)?\s*\n([\s\S]+)$", text)
    if unclosed and unclosed[0].strip():
        return [unclosed[0].strip()]
    # Fallback 2: if model returned raw Python without fences
    stripped = text.strip()
    if any(stripped.startswith(prefix) for prefix in ("import ", "from ", "def ", "\"\"\"")):
        return [stripped]
    return []
