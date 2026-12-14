"""
Central configuration for the audit RAG system.
Edit the values in this file rather than hardcoding paths/models elsewhere.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SOP_SOURCE_DIR = PROJECT_ROOT / "sample_data" / "sops"      # put your 300 SOPs/TMs here
CHROMA_DB_DIR = PROJECT_ROOT / "data" / "chroma_db"          # persistent vector store
BM25_INDEX_PATH = PROJECT_ROOT / "data" / "bm25_index.pkl"   # keyword index
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus_manifest.json"  # SHA-256 of every SOP at ingest time

for _p in (CHROMA_DB_DIR, REPORTS_DIR, MANIFEST_PATH.parent):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE_TOKENS = 400          # approx tokens per chunk (word-count proxy, see chunk.py)
CHUNK_OVERLAP_TOKENS = 60

# ---------------------------------------------------------------------------
# Embeddings (runs locally on CPU/laptop GPU, no VRAM problem at this size)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # 384-dim, ~90MB, fast on CPU

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K_VECTOR = 8
TOP_K_KEYWORD = 8
TOP_K_FINAL = 5                  # after fusion, how many chunks go to the LLM per observation

# ---------------------------------------------------------------------------
# LLM inference — fully local for now (no remote/Tailscale box)
# ---------------------------------------------------------------------------
# Everything below runs against Ollama on your own laptop. This means BOTH
# stages are bound by your 4GB VRAM ceiling, which is the exact constraint
# your proposal calls out — see the model-size note in the README before
# picking something bigger than what's listed here.
OLLAMA_HOST = "http://localhost:11434"

# Segmentation stage: splits raw auditor notes into discrete observations.
# Originally assumed "cheap and low-stakes enough for a small model" — in
# practice, testing showed qwen2.5:3b-instruct is NOT reliable at this: it
# produced an empty dict, a slugified-key dict, and literal index
# placeholders (["[0]", "[0]", ...]) across three separate runs on the same
# input. Structured extraction turned out to need real instruction-following,
# so this now uses the same model as generation. If you want to try the 3B
# model again to save time/VRAM, swap this back and watch for those same
# failure shapes — generate_report.py's parsing will flag and fall back
# rather than silently produce garbage, but a working model is better than a
# good fallback.
#   ollama pull qwen2.5:7b-instruct-q4_K_M
SEGMENTATION_MODEL = "qwen2.5:7b-instruct-q4_K_M"

# Generation stage: compares each observation against retrieved SOP text and
# writes the actual finding — this is the quality-sensitive step, so use the
# largest model your 4GB of VRAM will hold. qwen2.5:7b-instruct at Q4_K_M is
# ~4.7GB, which is tight but usually workable — Ollama falls back to
# partial CPU offload rather than failing outright if it doesn't fully fit,
# it just runs slower. If that's too slow in practice, drop to
# qwen2.5:3b-instruct-q4_K_M for both stages (see README "Fully local model
# sizing" for the tradeoffs and how to switch back to a remote box later).
#   ollama pull qwen2.5:7b-instruct-q4_K_M
GENERATION_MODEL = "qwen2.5:7b-instruct-q4_K_M"

# Revision filtering: if True, retrieval drops any chunk whose revision field
# does not match the latest known revision for that document_id.
ENFORCE_LATEST_REVISION_ONLY = True

# ---------------------------------------------------------------------------
# Retrieval service (local HTTP) — retrieval runs as its own process
# ---------------------------------------------------------------------------
# The agents call retrieval over HTTP instead of importing it. Bound to
# loopback only and unauthenticated: fine for a single-machine prototype,
# NOT fine if you ever expose the port beyond this laptop.
RETRIEVAL_HOST = "127.0.0.1"
RETRIEVAL_PORT = 8765
RETRIEVAL_URL = f"http://{RETRIEVAL_HOST}:{RETRIEVAL_PORT}"
RETRIEVAL_TIMEOUT_S = 30
RETRIEVAL_MAX_RETRIES = 2            # retries after the first attempt
BREAKER_FAILURE_THRESHOLD = 3        # consecutive failed calls before the breaker opens
BREAKER_COOLDOWN_S = 30              # how long it stays open before one trial call
SERVICE_STARTUP_WAIT_S = 180         # embedding model load can be slow on first run
SERVICE_LOG_PATH = PROJECT_ROOT / "data" / "retrieval_service.log"

# Minimum fused (RRF) score for a chunk to be returned at all. 0.0 = disabled.
# Max possible with RRF_K=60 is ~0.0328 (rank 0 in both lists); a chunk that is
# rank 0 in only one list scores ~0.0164. Tune against the eval set before
# turning this on — the default does NOT filter, so unrelated notes still get
# 5 chunks back.
MIN_FUSED_SCORE = 0.0

# ---------------------------------------------------------------------------
# Verifier agent
# ---------------------------------------------------------------------------
VERIFIER_MODEL = GENERATION_MODEL    # same weights, separate prompt/role (see README)
MAX_VERIFY_ROUNDS = 2                # generate+verify attempts per observation
FOLLOW_UP_TOP_K = 3                  # chunks fetched for a verifier follow-up query
VERIFIER_REASON_MAX_CHARS = 1000
MIN_NOTES_OVERLAP = 0.5              # share of an observation's words that must appear in the notes
MAX_CONTEXT_CHUNKS = 7               # cap on chunks shown to the generator after a re-retrieve

# ---------------------------------------------------------------------------
# LLM client reliability
# ---------------------------------------------------------------------------
MAX_CONSECUTIVE_LLM_FAILURES = 3     # then remaining observations are degraded immediately
LLM_MAX_RETRIES = 2                  # retries on connection errors / timeouts / 5xx
# Ollama's default context window is small and truncates silently. Set it
# explicitly; confirm it fits your 4GB VRAM (KV cache grows with this value).
LLM_NUM_CTX = 8192

# ---------------------------------------------------------------------------
# LLM backend: local Ollama (default) or a remote Open WebUI instance
# ---------------------------------------------------------------------------
# Set these as ENVIRONMENT VARIABLES (never commit the API key):
#   LLM_BACKEND=openwebui
#   OPENWEBUI_URL=http://<tailscale-address>:8080
#   OPENWEBUI_API_KEY=sk-...
#   OPENWEBUI_MODEL=<model id exactly as GET {OPENWEBUI_URL}/api/models lists it>
# Optional: OPENWEBUI_VERIFIER_MODEL (a different model for the verifier makes
# it a more independent check), OPENWEBUI_JSON_MODE=0 if the server rejects
# response_format.
import os as _os
LLM_BACKEND = _os.environ.get("LLM_BACKEND", "ollama")          # "ollama" | "openwebui"
OPENWEBUI_URL = _os.environ.get("OPENWEBUI_URL", "").rstrip("/")
OPENWEBUI_API_KEY = _os.environ.get("OPENWEBUI_API_KEY", "")
OPENWEBUI_MODEL = _os.environ.get("OPENWEBUI_MODEL", "")
OPENWEBUI_VERIFIER_MODEL = _os.environ.get("OPENWEBUI_VERIFIER_MODEL", "") or OPENWEBUI_MODEL
OPENWEBUI_JSON_MODE = _os.environ.get("OPENWEBUI_JSON_MODE", "1") == "1"
