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

## MSA strategy

`chai1_predict` defaults to ESM-only (`use_msa_server=False`, no MSA) — fast,
but antigen pTM is often <0.5. For accurate antigen folding, supply MSA one of
two ways:

- `msa_a3m_by_seq={<chain_seq>: <a3m_content>}` — per-chain pre-computed MSA.
  `chai_lab` matches files by `sha256(seq.upper())`, so chains absent from the
  dict fall back to ESM automatically. **This is the recommended path for de
  novo VHH/antibody designs**: include only the antigen sequence so the antigen
  gets MSA while the VHH chain stays single-sequence. Supplying VHH MSA would
  pull CDR3 back to germline canonical templates and mask the designed binding
  mode.
- `use_msa_server=True` — live ColabFold MSA for **all** chains. Mutually
  exclusive with `msa_a3m_by_seq`. Because it contaminates VHH/binder chains,
  this combo is rejected with `MSA_ASSIGNMENT_MISSING` unless
  `allow_auto_msa_all_chains=True` is set — only safe when no VHH/binder chain
  is present.

## Design notes

- All file paths must be absolute — relative paths are rejected at the schema
  layer before any Modal call is made.
- FASTA content is validated locally (must contain at least one
  `>protein|name=...` header with a non-empty body).
- Job state persists in `~/.cache/chai1_mcp/jobs/{job_id}.json` with fcntl
  locks (pattern borrowed from `src/mcp/status_cache.py`).
- See `~/.claude/docs/specs/2026-04-11-chai1-mcp-schema.md` for the full
  schema spec and design rationale.
