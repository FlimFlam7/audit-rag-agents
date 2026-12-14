# ISO Internal Audit Assistant (RAG + generator/verifier agents)

Takes an auditor's interview notes and drafts findings (commendations,
observations, possible non-conformances), each grounded in a controlled
SOP/TM corpus and citing the SOP section it relies on. Every draft is
`AWAITING_HUMAN_REVIEW`; **nothing is ever finalized by the system**.

## How it works

```
notes -> Segmenter (LLM) -> observations
  per observation:
     Retrieval service <--HTTP--> Orchestrator (inference/generate_report.py)
     (BM25 + vectors, RRF,             |  draft                ^ needs_more_evidence
      latest-revision filter)          v                       | + follow-up query
                                  Generator (LLM) ---------> Verifier (LLM)
                                       |
                    validation/citation_check.py (plain code) -> draft JSON -> human reviewer
```

| Piece | File | Role |
|---|---|---|
| Retrieval service | `retrieval/service.py` | Local HTTP service (`GET /health`, `POST /retrieve`), loopback only, no auth. |
| Retrieval client | `retrieval/client.py` | Retries with backoff, circuit breaker, response validation. |
| Segmenter / Generator | `inference/generate_report.py` | Splits notes into observations; drafts each finding from retrieved SOP text. |
| Verifier | `inference/verifier.py` | Separate prompt and role; checks the draft against the SOP text; may request one follow-up retrieval; can only downgrade or flag, never escalate; fails closed. |
| Citation check | `validation/citation_check.py` | Deterministic checks and governance flags. Not an LLM. |
| Corpus manifest | `ingest/manifest.py` | SHA-256 of every SOP at ingest; `audit` refuses to run if the SOPs changed since. |

By default the three LLM roles use the same model weights, so they can share
blind spots. With the Open WebUI backend set `OPENWEBUI_VERIFIER_MODEL` to a
different model for a more independent check.

## Requirements

- Python 3.10 or newer, and `git`.
- About 3 GB of disk for Python packages (PyTorch comes with `sentence-transformers`).
- Internet on the first `ingest`, to download the ~90 MB embedding model
  (`all-MiniLM-L6-v2`) from Hugging Face. After that it works offline.
- **One LLM backend** (section 3): local Ollama, or a remote Open WebUI server.
  The default 7B model wants roughly 5 GB of RAM/VRAM; it is slow but works on CPU.

## 1. Get the code

```bash
git clone https://github.com/FlimFlam7/audit-rag-agents.git
cd audit-rag-agents
```

## 2. Install

macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Windows (PowerShell):
```powershell
python -m venv venv
venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

## 3. Choose an LLM backend

**A. Local Ollama (default).** Install from https://ollama.com/download, then:
```bash
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama serve            # skip if the Ollama app is already running (port 11434)
```
Models are set in `config.py` (`SEGMENTATION_MODEL`, `GENERATION_MODEL`,
`VERIFIER_MODEL`). `LLM_NUM_CTX` (8192) is set explicitly because Ollama
otherwise truncates long prompts silently; lower it if you run out of memory.

**B. Remote Open WebUI server** (OpenAI-compatible API + API key). Use
environment variables; the key is never stored in the repo.

macOS / Linux:
```bash
export LLM_BACKEND=openwebui
export OPENWEBUI_URL="http://<server-address>:3000"      # no trailing slash
export OPENWEBUI_API_KEY="sk-..."
export OPENWEBUI_MODEL="<model id>"
# optional: a different model for the verifier
# export OPENWEBUI_VERIFIER_MODEL="<other model id>"
```
Windows (PowerShell): the same, written `$env:LLM_BACKEND="openwebui"` etc.

The model id must be exactly as the server lists it (no angle brackets):
```bash
curl -H "Authorization: Bearer $OPENWEBUI_API_KEY" "$OPENWEBUI_URL/api/models"
```
Audit notes and SOP excerpts are sent to that server on every call. Do not use
it for documents you are not allowed to send there. Treat the API key as a
secret: if it is ever pasted into a chat, ticket or commit, regenerate it.

## 4. Build the index

The repo ships 13 invented sample SOPs in `sample_data/sops/` and sample notes
in `sample_data/sample_audit_notes.txt`, so this works out of the box.
(`generate_sample_sops.py` can regenerate three of them; it is optional.)

```bash
python run_audit.py ingest
```
This parses the SOPs, chunks them by section, embeds them into Chroma, builds
the BM25 index, and records an integrity manifest (`data/corpus_manifest.json`).
Re-run it whenever SOPs change, and only after document control has released
the change.

## 5. Check that everything is ready

```bash
python run_audit.py check
```
Prints `[ OK ]` / `[FAIL]` for the SOP files, the index, SOP integrity, the LLM
backend and the models. Fix every `[FAIL]` before auditing.

## 6. Run an audit

```bash
python run_audit.py audit sample_data/sample_audit_notes.txt
```
The retrieval service starts automatically (log: `data/retrieval_service.log`)
and stops when the audit ends. To audit your own notes, pass any UTF-8 `.txt`
file. A run takes minutes on a local 7B model: each observation costs 2-4 LLM calls.

Output: `data/reports/draft_<notes>_<timestamp>.json`. Fields to read first:

| Field | Meaning |
|---|---|
| `findings[].category` | `commendation`, `observation` or `possible_non_conformance` |
| `findings[].governance_flags` | Why the human should look closely. **Review flagged findings first.** |
| `findings[].citations_verified` | At least one real citation, none invented |
| `findings[].verifier_verdict` / `verifier_reason` | The second agent's opinion |
| `findings[].verify_stop_reason` | Why the verify loop ended (`supported`, `rounds_exhausted`, `repeated_query`, ...) |
| `findings[].excerpt_warnings` | Instruction-like text found inside a retrieved SOP excerpt |
| `findings[].notes_overlap` | How much of the observation is in the original notes |
| `findings[].reviewer_decision` | Always `null`; the human fills it in |
| `models`, `corpus_integrity` | Which models produced the draft; whether SOPs matched the index |

Examples of earlier runs are in `docs/evidence/`.

If the SOPs on disk no longer match the index, the audit stops and lists
what changed (`CHANGED` / `ADDED` / `REMOVED`). Re-run `ingest` if the change
was legitimate. `--allow-changed-sops` overrides this once.

## Tests

```bash
python -m unittest discover -s tests -t . -v
```
37 unit tests; the LLM and index are faked, so no Ollama, index or GPU needed.

Evaluation suite (needs steps 3-4 done; run from the `eval` folder):
```bash
cd eval
python evalkit/evalkit.py run --config eval.json
```
Cases are in `eval/cases.jsonl`; each is graded on shape (valid output) and
meaning (correct output). Results are written to `eval/runs/` (git-ignored).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No index found` | `python run_audit.py ingest` |
| `SOP files differ from the indexed copy` | Re-run `ingest` (or `--allow-changed-sops`) |
| `Could not reach Ollama` | Start Ollama; `ollama pull <model>` for each model in `config.py` |
| Ollama HTTP 500 "llama-server binary not found" | Reinstall or repair Ollama |
| `Open WebUI rejected the API key` | Check `OPENWEBUI_API_KEY`; confirm API keys are enabled |
| Model not found on Open WebUI | Copy the id exactly from `/api/models` |
| Retrieval service not healthy | See `data/retrieval_service.log`; run `ingest` first; the first start loads the embedding model |
| After re-running `ingest`, old results | Stop any `python run_audit.py serve` process and start it again |
| Many findings "Could not be evaluated automatically" | The model server is failing; run `check` |

## Controls, and what is NOT implemented

Implemented: retries with backoff and a circuit breaker on retrieval; retries
on LLM calls, plus fast-fail after 3 consecutive generation failures;
per-observation degradation (a failed observation becomes a low-confidence
"needs manual review" finding instead of losing the draft); schema and enum
validation; latest-revision filtering over the whole corpus with proper
revision ordering; fail-closed verifier; deterministic citation check;
corpus integrity manifest; screening of retrieved excerpts for instruction-like
text; check that each observation is grounded in the auditor's notes; human
review gate set in code, not by the model.

Not implemented: authentication or TLS on the retrieval service and the
Open WebUI link; any proof that an SOP was legitimate when it was ingested
(the manifest only detects change after ingest); the injection screen is a
heuristic and misses subtle edits; a relevance floor for retrieval
(`MIN_FUSED_SCORE` is 0.0 = off until tuned against a labelled set); a real
document-control revision lookup (date-based revision schemes are not
understood); an LLM circuit breaker beyond the fast-fail; persistent agent
memory; idempotency keys (each audit writes a new timestamped report).

## Layout

```
run_audit.py        CLI: ingest | check | audit | serve
config.py           paths, models, retries, thresholds
ingest/             parse, chunk, index, manifest
retrieval/          service, client, hybrid search, shared text helpers
inference/          LLM clients, orchestrator (generate_report), verifier
validation/         citation_check
eval/               cases.jsonl, checks.py, evalkit harness
tests/              unit tests
sample_data/        invented SOPs and sample notes
docs/evidence/      example draft reports
```
