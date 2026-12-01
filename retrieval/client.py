"""
Client for the retrieval service, used by the agents.

Reliability controls (these are the ones the architecture document claims):
  - Retries: connection errors, timeouts and HTTP 5xx are retriable, with
    exponential backoff (0.5s, 1s, ...). HTTP 4xx and malformed responses are
    permanent: no retry, they indicate a contract bug, not a blip.
  - Circuit breaker: after BREAKER_FAILURE_THRESHOLD consecutive failed calls
    (each already retried) the breaker opens and calls fail immediately for
    BREAKER_COOLDOWN_S, then one trial call is allowed (half-open).
  - Callers get RetrievalUnavailable, never a raw requests exception.
"""
import atexit
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (
    RETRIEVAL_URL, RETRIEVAL_TIMEOUT_S, RETRIEVAL_MAX_RETRIES, TOP_K_FINAL,
    BREAKER_FAILURE_THRESHOLD, BREAKER_COOLDOWN_S, SERVICE_STARTUP_WAIT_S,
    SERVICE_LOG_PATH, PROJECT_ROOT,
)
from retrieval.schema import RetrievedChunk, chunk_from_wire


class RetrievalUnavailable(RuntimeError):
    """Retrieval could not be completed (service down, breaker open, bad response)."""


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown_s: float, clock=time.monotonic):
        self.threshold, self.cooldown_s, self._clock = threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at = None

    @property
    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if self._clock() - self.opened_at >= self.cooldown_s:
            return False  # half-open: allow one trial call
        return True

    def record_success(self):
        self.failures, self.opened_at = 0, None

    def record_failure(self):
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = self._clock()


breaker = CircuitBreaker(BREAKER_FAILURE_THRESHOLD, BREAKER_COOLDOWN_S)
_sleep = time.sleep  # patched in tests


def retrieve_remote(query: str, top_k: int = TOP_K_FINAL) -> list[RetrievedChunk]:
    if breaker.is_open:
        raise RetrievalUnavailable("circuit breaker open: retrieval service failing")

    last_error = "unknown error"
    for attempt in range(RETRIEVAL_MAX_RETRIES + 1):
        try:
            resp = requests.post(
                f"{RETRIEVAL_URL}/retrieve",
                json={"query": query, "top_k": top_k},
                timeout=RETRIEVAL_TIMEOUT_S,
            )
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            last_error = f"{type(e).__name__}"
        else:
            if resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
            elif resp.status_code >= 400:
                # Permanent: our request is wrong. Don't retry, don't trip the breaker.
                raise RetrievalUnavailable(f"HTTP {resp.status_code}: {resp.text[:200]}")
            else:
                try:
                    chunks = [chunk_from_wire(c) for c in resp.json()["chunks"]]
                except (ValueError, KeyError, TypeError) as e:
                    raise RetrievalUnavailable(f"malformed response from service: {e}") from e
                breaker.record_success()
                return chunks
        if attempt < RETRIEVAL_MAX_RETRIES:
            _sleep(0.5 * (2 ** attempt))

    breaker.record_failure()
    raise RetrievalUnavailable(
        f"retrieval service failed after {RETRIEVAL_MAX_RETRIES + 1} attempts ({last_error})"
    )


def service_healthy() -> bool:
    try:
        return requests.get(f"{RETRIEVAL_URL}/health", timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


def ensure_service(wait_s: float = SERVICE_STARTUP_WAIT_S):
    """Start the retrieval service as a child process if it isn't already
    answering. Stops it again at interpreter exit. Returns the Popen or None."""
    if service_healthy():
        return None
    SERVICE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = open(SERVICE_LOG_PATH, "w")
    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "retrieval" / "service.py")],
        cwd=str(PROJECT_ROOT), stdout=log, stderr=log,
    )
    atexit.register(lambda: proc.poll() is None and proc.terminate())
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Retrieval service exited during startup (code {proc.returncode}). "
                f"See {SERVICE_LOG_PATH}. Has `python run_audit.py ingest` been run?"
            )
        if service_healthy():
            return proc
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"Retrieval service not healthy after {wait_s}s. See {SERVICE_LOG_PATH}.")
