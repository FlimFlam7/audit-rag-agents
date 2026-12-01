"""
Client for talking to local Ollama, used for every LLM role in the pipeline
(segmentation, generation, verification) — no remote/Tailscale box for now.
See config.py for which model each role uses and the VRAM tradeoffs.

Reliability: connection errors, timeouts and HTTP 5xx are retried with
exponential backoff (LLM_MAX_RETRIES). HTTP 4xx (e.g. model not pulled) is
permanent and raised immediately. Every failure surfaces as RuntimeError so
callers can degrade per-observation instead of crashing the whole audit.
"""
import re
import sys
import time
from pathlib import Path

import requests

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (
    OLLAMA_HOST, SEGMENTATION_MODEL, GENERATION_MODEL, VERIFIER_MODEL,
    LLM_MAX_RETRIES, LLM_NUM_CTX, LLM_BACKEND, OPENWEBUI_URL, OPENWEBUI_API_KEY,
    OPENWEBUI_MODEL, OPENWEBUI_VERIFIER_MODEL, OPENWEBUI_JSON_MODE,
)

_sleep = time.sleep  # patched in tests


class OllamaClient:
    def __init__(self, host: str, model: str, timeout: int = 300):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, prompt: str, system: str | None = None,
                 temperature: float = 0.1, json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": LLM_NUM_CTX},
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"

        last_error = "unknown error"
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                resp = requests.post(
                    f"{self.host}/api/generate", json=payload, timeout=self.timeout
                )
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                last_error = (
                    f"Could not reach Ollama at {self.host} ({type(e).__name__}). Is "
                    f"`ollama serve` running, and have you pulled '{self.model}' "
                    f"(ollama pull {self.model})?"
                )
            else:
                if resp.status_code >= 500:
                    last_error = f"Ollama HTTP {resp.status_code} for '{self.model}': {resp.text[:200]}"
                elif resp.status_code >= 400:
                    raise RuntimeError(
                        f"Ollama returned an error for model '{self.model}': "
                        f"{resp.text[:300]}. Have you run `ollama pull {self.model}`?"
                    )
                else:
                    return resp.json()["response"]
            if attempt < LLM_MAX_RETRIES:
                _sleep(1.0 * (2 ** attempt))
        raise RuntimeError(last_error)


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _strip_code_fence(text: str) -> str:
    """Some hosted models wrap JSON in ```json fences even when told not to."""
    m = _FENCE_RE.match(text)
    return m.group(1) if m else text


class OpenWebUIClient:
    """Same generate() interface as OllamaClient, but talks to an Open WebUI
    server's OpenAI-compatible endpoint (POST {url}/api/chat/completions) with
    a Bearer API key. Retry policy matches OllamaClient. Context length is set
    in the Open WebUI model settings, not here."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: int = 300):
        self.base_url, self.api_key, self.model, self.timeout = base_url.rstrip("/"), api_key, model, timeout

    def generate(self, prompt: str, system: str | None = None,
                 temperature: float = 0.1, json_mode: bool = False) -> str:
        if not (self.base_url and self.api_key and self.model):
            raise RuntimeError(
                "Open WebUI backend selected but not configured. Set environment "
                "variables OPENWEBUI_URL, OPENWEBUI_API_KEY and OPENWEBUI_MODEL."
            )
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "stream": False}
        if json_mode and OPENWEBUI_JSON_MODE:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"}  # never logged

        last_error = "unknown error"
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                resp = requests.post(f"{self.base_url}/api/chat/completions",
                                     json=payload, headers=headers, timeout=self.timeout)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                last_error = (f"Could not reach Open WebUI at {self.base_url} "
                              f"({type(e).__name__}). Is the other machine on and reachable (Tailscale up)?")
            else:
                code = resp.status_code
                if code >= 500:
                    last_error = f"Open WebUI HTTP {code}: {resp.text[:200]}"
                elif code in (401, 403):
                    raise RuntimeError(f"Open WebUI rejected the API key (HTTP {code}). "
                                       f"Check OPENWEBUI_API_KEY and that API keys are enabled.")
                elif code in (400, 422) and "response_format" in payload:
                    del payload["response_format"]  # server may not support it; our prompts still demand JSON
                    continue
                elif code >= 400:
                    raise RuntimeError(f"Open WebUI error HTTP {code} for model '{self.model}': "
                                       f"{resp.text[:300]}. Is the model id exactly as /api/models lists it?")
                else:
                    try:
                        text = resp.json()["choices"][0]["message"]["content"]
                    except (ValueError, KeyError, IndexError, TypeError) as e:
                        raise RuntimeError(f"Open WebUI returned an unexpected response shape: {e}") from e
                    return _strip_code_fence(text) if json_mode else text
            if attempt < LLM_MAX_RETRIES:
                _sleep(1.0 * (2 ** attempt))
        raise RuntimeError(last_error)


def _client(ollama_model: str, openwebui_model: str):
    if LLM_BACKEND == "openwebui":
        return OpenWebUIClient(OPENWEBUI_URL, OPENWEBUI_API_KEY, openwebui_model)
    return OllamaClient(OLLAMA_HOST, ollama_model)


def local_client():
    """Segmentation stage. (Name kept from the original local/remote split.)"""
    return _client(SEGMENTATION_MODEL, OPENWEBUI_MODEL)


def remote_client():
    """Generation stage: the quality-sensitive step where findings are written."""
    return _client(GENERATION_MODEL, OPENWEBUI_MODEL)


def verifier_client():
    """Verifier agent. Separate prompt and role from the generator. With the
    Ollama backend it shares the generator's weights; with Open WebUI you can
    set OPENWEBUI_VERIFIER_MODEL to a different model for a more independent
    check."""
    return _client(VERIFIER_MODEL, OPENWEBUI_VERIFIER_MODEL)


if __name__ == "__main__":
    print(local_client().generate("Reply with exactly the word: pong"))
