# ISO Internal Audit Assistant (RAG + generator/verifier agents)

Takes an auditor's interview notes and drafts findings (commendations,
observations, possible non-conformances) grounded in a controlled SOP/TM
corpus. Every draft is `AWAITING_HUMAN_REVIEW`; nothing auto-finalizes.

## Architecture

```
notes -> segment (LLM) -> per observation:
            Retrieval service  <--HTTP-->  Orchestrator (generate_report.py)
            (hybrid BM25+vector,                |  draft          ^ needs_more_evidence
             revision filter)                   v                 | + follow-up query
                                           Generator agent --> Verifier agent
                                                |
                                      citation_check.py (deterministic) -> draft JSON -> human
```

| Piece | File | Role |
|---|---|---|
| Retrieval service | `retrieval/service.py` | Local HTTP service (`GET /health`, `POST /retrieve`). Stdlib only, loopback only, no auth. |
| Retrieval client | `retrieval/client.py` | Retries (connection/timeout/5xx, backoff 0.5s, 1s), circuit breaker (3 failures -> open 30s), schema validation of responses. |
| Generator agent | `inference/generate_report.py` | Drafts a finding from retrieved SOP text; must cite chunk ids. |
| Verifier agent | `inference/verifier.py` | Separate prompt/role. Checks the draft against the same SOP text. Can request ONE follow-up retrieval per round (max `MAX_VERIFY_ROUNDS`). Can downgrade/flag, never escalate. Fails closed on unusable output. |
| Citation check | `validation/citation_check.py` | Deterministic checks; not an LLM. |

Known limitation: generator and verifier use the same model weights
(`config.py`: `GENERATION_MODEL`, `VERIFIER_MODEL`) on the Ollama backend, so
shared blind spots are possible. On the Open WebUI backend set
`OPENWEBUI_VERIFIER_MODEL` to use a different model for the verifier.

## Setup (Python 3.10+)

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

```

### LLM backend (choose one)

**A. Local Ollama (default)**
```bash
# https://ollama.com/download
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama serve                       # localhost:11434
```

**B. Remote Open WebUI server** (OpenAI-compatible API + API key). Set
environment variables; the key is never stored in the repo. PowerShell:
```powershell
$env:LLM_BACKEND="openwebui"
$env:OPENWEBUI_URL="http://<server-address>:8080"
$env:OPENWEBUI_API_KEY="sk-..."
$env:OPENWEBUI_MODEL="<model id as listed by GET /api/models>"
# optional: a different model for the verifier, for a more independent check
# $env:OPENWEBUI_VERIFIER_MODEL="<other model id>"
```
Note that with this backend the audit notes and SOP excerpts are sent to the
remote machine on every call; do not use it for documents you are not allowed
to send there.

With backend A, all three LLM roles use `qwen2.5:7b-instruct-q4_K_M` (~4.7GB). On a 4GB-VRAM
GPU Ollama offloads the overflow to CPU: it works but is slow, and the
verifier roughly doubles LLM calls per observation. `LLM_NUM_CTX` (8192) is set
explicitly for Ollama because it otherwise truncates long prompts silently;
lower it if you run out of memory. With backend B, context length is a setting
of the model on the Open WebUI server. The 3B model was tried for segmentation and is unreliable
(see the comment in `config.py`).

## Run

```bash
# 1. Sample SOPs (3 documents matching the sample notes)
python generate_sample_sops.py
mkdir -p sample_data/sops && mv SOP-*.docx sample_data/sops/      # Windows: move SOP-*.docx sample_data\sops\

# 2. Build the index (parse -> chunk -> embed -> Chroma + BM25)
python run_audit.py ingest

# 3. Sanity-check retrieval directly (optional; imports the index, not the service)
python retrieval/retrieve.py "ESD wrist strap requirements"

# 4. Run an audit. The retrieval service is started automatically if it is not
#    already running (log: data/retrieval_service.log) and stopped on exit.
python run_audit.py audit sample_data/sample_audit_notes.txt
```

`python run_audit.py serve` runs the service in the foreground instead. **After
re-running `ingest`, restart the service** — it loads the indexes once.

Output: `data/reports/draft_<notes>_<timestamp>.json`. Each finding includes
`governance_flags`, `citations_verified`, `verifier_verdict`, `verifier_reason`,
`verify_rounds` and an empty `reviewer_decision` for the human.

Filename convention: document id and revision are inferred from filenames such
as `SOP-014_ESD-Control_Rev-C.docx` (see `_infer_doc_id_and_revision()` in
`ingest/parse_documents.py`).

## Tests

```bash
# Unit tests: no Ollama or index needed (LLM and retrieval are faked)
python -m unittest discover -s tests -t . -v

# Eval suite: needs ingest done and `ollama serve` running. See eval/eval.json.
cd eval   # then run your evalkit command from eval.json
```

## Controls and what is NOT implemented

Implemented: retries + backoff and a circuit breaker on retrieval; retries on
Ollama calls; per-observation degradation (a failed observation becomes a
low-confidence "needs manual review" finding instead of losing the whole
draft); response/enum validation; revision filtering over the whole corpus;
fail-closed verifier; human review gate set in code, not by the model.

Not implemented: authentication on the retrieval service; persistent agent
memory (there is none); a relevance floor for retrieval (`MIN_FUSED_SCORE`
exists but is 0.0 = off until tuned); a real document-control revision lookup
(`_latest_revisions` still compares revision strings lexicographically, which is
unreliable for letter revisions past "Z" and date-based schemes); idempotency
keys (each audit writes a new timestamped report; `ingest` rebuilds the index).
