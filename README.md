# chai1_mcp

FastMCP wrapper for Chai-1 co-folding predictions on Modal.

Wraps `~/biomodals/modal_chai1.py` via the Modal Python SDK so that calls
return immediately with a job id, and results (including parsed ipTM/pTM
scores) can be fetched later.

## Tools

- `chai1_predict(output_dir, input_faa_path | input_faa_str, ...)` — spawn a
  Chai-1 job on Modal; returns immediately with `job_id`.
- `chai1_get_status(job_id)` — poll Modal once, promote pending→running→
  completed/failed as appropriate.
- `chai1_get_result(job_id, parse_scores=True)` — write outputs to disk on
  first call, return file list and parsed `scores.model_idx_*.json` ranked
  by `aggregate_score`.
- `chai1_cancel(job_id)` — cancel via `modal.FunctionCall.cancel()`.
- `chai1_list_jobs(status=None, limit=20)` — list persisted jobs, newest first.

## Prerequisites

1. `modal` CLI installed and authenticated (`modal token new`).
2. **Deploy the Chai-1 app once** before using this MCP:
   ```bash
   modal deploy ~/biomodals/modal_chai1.py
   ```
   This registers the `chai1` app + `chai1` function so that the MCP can call
   `modal.Function.from_name("chai1", "chai1").spawn(...)`.

## Install

```bash
cd tool-mcps/chai1_mcp
bash quick_setup.sh
claude mcp add chai1 -- $(pwd)/env/bin/python $(pwd)/src/server.py
```

## Design notes

- All file paths must be absolute — relative paths are rejected at the schema
  layer before any Modal call is made.
- FASTA content is validated locally (must contain at least one
  `>protein|name=...` header with a non-empty body).
- Job state persists in `~/.cache/chai1_mcp/jobs/{job_id}.json` with fcntl
  locks (pattern borrowed from `src/mcp/status_cache.py`).
- See `~/.claude/docs/specs/2026-04-11-chai1-mcp-schema.md` for the full
  schema spec and design rationale.
