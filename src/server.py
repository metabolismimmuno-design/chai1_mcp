"""FastMCP server for Chai-1 co-folding predictions on Modal.

Wraps `~/biomodals/modal_chai1.py` (deployed once via `modal deploy`) and
exposes 5 tools: predict, get_status, get_result, cancel, list_jobs.

Design highlights (see ~/.claude/docs/specs/2026-04-11-chai1-mcp-schema.md):
- All predictions are submitted via Modal SDK `Function.spawn()` — immediately
  returns a FunctionCall id used as job_id. No blocking.
- Schema layer rejects relative paths, missing files, bad FASTA before any
  Modal call is made (no GPU burn on bad inputs).
- Results parsed from Chai-1's `scores.model_idx_*.json` so callers never need
  to grep output dirs for ipTM.
- Job state persisted to ~/.cache/chai1_mcp/jobs/{job_id}.json with fcntl
  locks.

Requires: `modal deploy ~/biomodals/modal_chai1.py` once before first use, so
that `modal.Function.from_name("chai1", "chai1")` resolves.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

from utils import (
    JobStore,
    SchemaError,
    classify_modal_exception,
    ensure_cache_dirs,
    generate_job_id,
    job_path,
    log_path,
    make_error,
    make_success,
    parse_chai1_scores,
    require_absolute_path,
    require_existing_file,
    setup_paths,
    summarize_files,
    utcnow_iso,
    validate_fasta_content,
    validate_int_range,
    validate_kwargs_dict,
    validate_run_name,
)

setup_paths()
ensure_cache_dirs()

mcp = FastMCP("chai1_mcp")
store = JobStore()

CHAI1_APP_NAME = "chai1"
CHAI1_FN_NAME = "chai1"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _lookup_chai1_function():
    """Resolve the deployed Chai-1 Modal function. Import modal lazily so that
    schema-layer tests (which never hit Modal) can run without the SDK."""
    import modal  # noqa: WPS433 (lazy import)

    try:
        return modal.Function.from_name(CHAI1_APP_NAME, CHAI1_FN_NAME)
    except AttributeError:
        # modal < 0.70 used Function.lookup
        return modal.Function.lookup(CHAI1_APP_NAME, CHAI1_FN_NAME)


def _apply_runtime_overrides(fn, gpu: Optional[str], timeout_min: Optional[int]):
    """Apply GPU/timeout overrides via with_options if supported.

    Returns (fn_with_options, override_warnings). If the modal version does not
    support with_options for remote-lookup functions, we fall back to the
    deploy-time settings and emit a warning.
    """
    warnings: List[str] = []
    if gpu is None and timeout_min is None:
        return fn, warnings

    kwargs: Dict[str, Any] = {}
    if gpu is not None:
        kwargs["gpu"] = gpu
    if timeout_min is not None:
        kwargs["timeout"] = timeout_min * 60

    with_options = getattr(fn, "with_options", None)
    if with_options is None:
        warnings.append(
            "This modal version does not support with_options(); "
            f"falling back to deploy-time settings (requested: {kwargs})."
        )
        return fn, warnings

    try:
        return with_options(**kwargs), warnings
    except Exception as e:  # pragma: no cover - best effort
        warnings.append(
            f"with_options({kwargs}) failed: {type(e).__name__}: {e}. "
            "Falling back to deploy-time settings."
        )
        return fn, warnings


def _resolve_fasta_inputs(
    input_faa_path: Optional[str],
    input_faa_str: Optional[str],
) -> Dict[str, Any]:
    """Resolve exclusive FASTA inputs to a {content, source_path, name} dict."""
    filled = [x is not None and x != "" for x in (input_faa_path, input_faa_str)]
    if sum(filled) != 1:
        raise SchemaError(
            "INPUT_CONFLICT",
            "Exactly one of input_faa_path or input_faa_str must be provided.",
        )

    if input_faa_path:
        abs_path = require_absolute_path(input_faa_path, "input_faa_path")
        require_existing_file(abs_path, "input_faa_path", suffixes={".faa", ".fasta"})
        content = abs_path.read_text()
        validate_fasta_content(content)
        return {"content": content, "source_path": str(abs_path), "name": abs_path.name}

    content = input_faa_str or ""
    validate_fasta_content(content)
    return {"content": content, "source_path": None, "name": "input.faa"}


def _resolve_run_dir(output_dir: str, run_name: Optional[str]) -> Dict[str, Any]:
    out_abs = require_absolute_path(output_dir, "output_dir")
    out_abs.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        from datetime import datetime

        run_name = datetime.now().strftime("%y%m%d%H%M")
    else:
        validate_run_name(run_name)
    run_dir = (out_abs / run_name).resolve()
    return {"output_dir": str(out_abs), "run_name": run_name, "run_dir": str(run_dir)}


def _write_outputs_to_disk(run_dir: Path, outputs: List[Any]) -> None:
    """Write the list[(rel_path, bytes)] returned by modal_chai1.chai1 to run_dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for item in outputs:
        if not (isinstance(item, (list, tuple)) and len(item) == 2):
            continue
        rel_path, data = item
        dest = run_dir / Path(str(rel_path))
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, (bytes, bytearray)):
            dest.write_bytes(bytes(data))
        else:
            dest.write_text(str(data))


def _refresh_modal_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """For a pending/running job, poll Modal and update status if done.

    Returns the (possibly updated) job dict. Safe to call repeatedly.
    """
    if data.get("status") not in ("pending", "running"):
        return data

    call_id = data.get("modal_call_id")
    if not call_id:
        return data

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(call_id)
        try:
            outputs = call.get(timeout=0)
        except TimeoutError:
            # Still running — promote pending → running on first observation
            if data.get("status") == "pending":
                return store.update(data["job_id"], status="running")
            return data
        except Exception as exc:  # Modal-side failure
            err = classify_modal_exception(exc)
            return store.update(
                data["job_id"],
                status="failed",
                error=err,
                finished_at=utcnow_iso(),
            )

        # Completed — cache outputs bytes count and mark completed. We defer
        # writing bytes to disk until get_result is called (spec §2.3).
        return store.update(
            data["job_id"],
            status="completed",
            finished_at=utcnow_iso(),
            n_output_files=len(outputs) if hasattr(outputs, "__len__") else None,
            _outputs_in_memory=False,  # bytes are NOT persisted in the JSON
        )
    except ImportError:
        return store.update(
            data["job_id"],
            status="failed",
            error=make_error("MODAL_NOT_INSTALLED",
                              "modal python package not available in MCP env"),
            finished_at=utcnow_iso(),
        )


# ---------------------------------------------------------------------------
# Tool: chai1_predict
# ---------------------------------------------------------------------------

@mcp.tool()
def chai1_predict(
    output_dir: str,
    input_faa_path: Optional[str] = None,
    input_faa_str: Optional[str] = None,
    run_name: Optional[str] = None,
    num_trunk_recycles: int = 3,
    num_diffn_timesteps: int = 200,
    seed: int = 42,
    use_esm_embeddings: bool = True,
    use_msa_server: bool = False,
    msa_a3m_by_seq: Optional[Dict[str, str]] = None,
    allow_auto_msa_all_chains: bool = False,
    gpu: Optional[str] = None,
    timeout_min: Optional[int] = None,
    chai1_kwargs: Optional[dict] = None,
) -> dict:
    """Submit a Chai-1 co-folding prediction (detached, returns immediately).

    Exactly one of `input_faa_path` or `input_faa_str` must be provided.
    All file paths must be absolute.

    Args:
        output_dir: Absolute directory where per-run output folders are written.
        input_faa_path: Absolute path to a .faa / .fasta file. Mutually
            exclusive with input_faa_str.
        input_faa_str: FASTA content as a string. Must contain at least one
            '>protein|name=...' header.
        run_name: Sub-folder name under output_dir. Defaults to a YYMMDDHHMM
            timestamp. Must match ^[a-zA-Z0-9_\\-]{1,64}$.
        num_trunk_recycles: 1..20, default 3. Higher = more accurate, linear cost.
        num_diffn_timesteps: 10..1000, default 200. Diffusion step count.
        seed: Non-negative integer, default 42.
        use_esm_embeddings: Whether to use ESM embeddings (Chai-1 default True).
        use_msa_server: Whether to fetch MSA from ColabFold for antigen + binder
            (default False = ESM-only, fast but antigen pTM often <0.5). Set True
            for accurate antigen folding (~5-15 min slower but raises antigen pTM
            to ~0.7+). Required for cross-model comparison with Boltz-2 + MSA.
            **Mutually exclusive with msa_a3m_by_seq** — Chai-1 accepts either
            pre-computed msa_directory or live ColabFold, not both.
        msa_a3m_by_seq: Optional dict {chain_sequence: a3m_content_str} for
            per-chain pre-computed MSA. chai_lab matches files by sha256(seq.upper()),
            so chains absent from the dict naturally fall back to ESM. **Use this
            for "antigen MSA + VHH single-sequence"**: include only antigen
            sequence in the dict; the VHH chain falls back to ESM automatically.
            Critical for de novo VHH designs — supplying VHH MSA would pull
            CDR3 back to canonical templates and mask the designed binding mode.
        allow_auto_msa_all_chains: Explicit opt-in required when use_msa_server=True
            without msa_a3m_by_seq. Live ColabFold hits ALL chains indiscriminately,
            which contaminates VHH/binder chains (CDR3 → germline pull). Default
            False — the call is rejected with MSA_ASSIGNMENT_MISSING in this combo,
            steering you to the safe per-chain `msa_a3m_by_seq` workflow. Set True
            only when (a) no VHH/binder chain is present, OR (b) you've consciously
            accepted CDR contamination for this run.
        gpu: One of "A10G" | "A100" | "H100". If omitted, uses deploy-time
            setting. Applied via modal.Function.with_options when supported.
        timeout_min: 5..180. Modal function timeout. If omitted, uses
            deploy-time setting.
        chai1_kwargs: Escape-hatch dict forwarded to chai_lab.chai1.run_inference.
            Only primitive value types (int/float/str/bool) are allowed.

    Returns:
        On success: {"status": "ok", "job_id", "run_dir", "modal_call_id",
        "log_path", "warnings", "next_step"}.
        On schema rejection: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    # ---- schema-layer validation ----
    try:
        fasta = _resolve_fasta_inputs(input_faa_path, input_faa_str)
        run_info = _resolve_run_dir(output_dir, run_name)
        warnings.extend(validate_int_range(num_trunk_recycles, "num_trunk_recycles",
                                           1, 20, warn_above=10))
        warnings.extend(validate_int_range(num_diffn_timesteps, "num_diffn_timesteps",
                                           10, 1000, warn_above=500))
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise SchemaError("INVALID_PARAM", f"seed must be int >= 0, got {seed!r}")
        if gpu is not None and gpu not in {"A10G", "A100", "H100"}:
            raise SchemaError(
                "INVALID_PARAM",
                f"gpu must be one of 'A10G'|'A100'|'H100', got {gpu!r}",
            )
        if timeout_min is not None:
            warnings.extend(validate_int_range(timeout_min, "timeout_min", 5, 180))
        kwargs_clean = validate_kwargs_dict(chai1_kwargs)
        if msa_a3m_by_seq is not None:
            if not isinstance(msa_a3m_by_seq, dict) or not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in msa_a3m_by_seq.items()
            ):
                raise SchemaError(
                    "INVALID_PARAM",
                    "msa_a3m_by_seq must be Dict[str (chain sequence), str (a3m content)]",
                )
            if use_msa_server:
                raise SchemaError(
                    "INVALID_PARAM",
                    "msa_a3m_by_seq and use_msa_server=True are mutually exclusive — "
                    "Chai-1 accepts either pre-computed msa_directory OR live ColabFold.",
                )
            # Normalize keys to uppercase to match chai_lab's sha256(seq.upper()) lookup.
            msa_a3m_by_seq = {k.upper(): v for k, v in msa_a3m_by_seq.items()}
        # Hard guard: live ColabFold without per-chain control contaminates VHH.
        if use_msa_server and msa_a3m_by_seq is None and not allow_auto_msa_all_chains:
            raise SchemaError(
                "MSA_ASSIGNMENT_MISSING",
                "use_msa_server=True with no msa_a3m_by_seq: live ColabFold will fetch "
                "MSA for ALL chains in the FASTA, including any VHH/antibody/binder. "
                "This pulls CDR3 back to germline canonical templates and masks the "
                "designed binding mode. Do ONE of:\n"
                "  1. Set use_msa_server=False and pass msa_a3m_by_seq={<antigen_seq>: <a3m>} "
                "(antigen gets MSA, VHH falls back to ESM-only — RECOMMENDED for de novo VHH)\n"
                "  2. Set use_msa_server=False with no msa_a3m_by_seq (all chains ESM-only, fast)\n"
                "  3. Set allow_auto_msa_all_chains=True (only safe if NO VHH/binder chain is present)"
            )
    except SchemaError as e:
        return e.as_response()

    # ---- spawn on Modal ----
    job_id = generate_job_id()
    try:
        fn = _lookup_chai1_function()
    except Exception as e:
        return make_error(
            "MODAL_LOOKUP_FAILED",
            f"Could not resolve modal function '{CHAI1_APP_NAME}.{CHAI1_FN_NAME}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_chai1.py'? "
            f"Underlying error: {type(e).__name__}: {e}",
        )

    fn_opt, opt_warnings = _apply_runtime_overrides(fn, gpu, timeout_min)
    warnings.extend(opt_warnings)

    try:
        call = fn_opt.spawn(
            input_faa_str=fasta["content"],
            input_faa_name=fasta["name"],
            num_trunk_recycles=num_trunk_recycles,
            num_diffn_timesteps=num_diffn_timesteps,
            seed=seed,
            use_esm_embeddings=use_esm_embeddings,
            use_msa_server=use_msa_server,
            msa_a3m_by_seq=msa_a3m_by_seq,
            chai1_kwargs=kwargs_clean,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)

    created_at = utcnow_iso()
    data = {
        "job_id": job_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": "pending",
        "modal_call_id": modal_call_id,
        "input_faa_source": fasta["source_path"],
        "input_faa_name": fasta["name"],
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "run_dir": run_info["run_dir"],
        "params": {
            "num_trunk_recycles": num_trunk_recycles,
            "num_diffn_timesteps": num_diffn_timesteps,
            "seed": seed,
            "use_esm_embeddings": use_esm_embeddings,
            "use_msa_server": use_msa_server,
            "msa_a3m_by_seq_keys": (
                [k[:20] + "..." for k in msa_a3m_by_seq] if msa_a3m_by_seq else None
            ),
            "gpu": gpu,
            "timeout_min": timeout_min,
            "chai1_kwargs": kwargs_clean,
        },
        "log_path": str(log_path(job_id)),
        "warnings": warnings,
    }
    store.create(job_id, data)

    return make_success(
        job_id=job_id,
        state="pending",
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        log_path=str(log_path(job_id)),
        warnings=warnings,
        next_step=(
            f"Call chai1_get_status('{job_id}') to poll, "
            f"or chai1_get_result('{job_id}') when completed."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: chai1_get_status
# ---------------------------------------------------------------------------

@mcp.tool()
def chai1_get_status(job_id: str) -> dict:
    """Return the current status of a submitted Chai-1 job.

    Side effect: if the job is pending/running, polls Modal once; if the
    FunctionCall is finished, promotes the job to completed/failed and
    persists the new state.

    Args:
        job_id: The id returned from chai1_predict.

    Returns:
        {"status": "ok", "job_id", "state", "created_at", "elapsed_sec",
         "modal_call_id", "error" (if failed), "warnings"} or an error response.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id}")

    data = _refresh_modal_state(data)

    try:
        from datetime import datetime

        created = datetime.strptime(data["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        elapsed = int((datetime.utcnow() - created).total_seconds())
    except Exception:
        elapsed = None

    return make_success(
        job_id=job_id,
        state=data.get("status"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
        elapsed_sec=elapsed,
        modal_call_id=data.get("modal_call_id"),
        run_dir=data.get("run_dir"),
        error=data.get("error"),
        warnings=data.get("warnings", []),
    )


# ---------------------------------------------------------------------------
# Tool: chai1_get_result
# ---------------------------------------------------------------------------

@mcp.tool()
def chai1_get_result(job_id: str, parse_scores: bool = True) -> dict:
    """Fetch results for a completed Chai-1 job.

    On the first call after completion this writes Modal's returned bytes to
    run_dir. Subsequent calls just re-read from disk. If `parse_scores` is
    true, scores.model_idx_*.json files are parsed and ranked.

    Args:
        job_id: The id returned from chai1_predict.
        parse_scores: Parse scores.model_idx_*.json into a ranked list.

    Returns:
        {"status": "ok", "job_id", "run_dir", "files", "scores" (optional),
         "top_model_cif" (optional)} or an error response.
    """
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id}")

    data = _refresh_modal_state(data)
    if data.get("status") != "completed":
        return make_error(
            "JOB_NOT_COMPLETED",
            f"Job {job_id} is in state={data.get('status')}",
            state=data.get("status"),
            modal_error=data.get("error"),
        )

    run_dir = Path(data["run_dir"])

    # First-touch write-to-disk: if the run_dir is empty, re-fetch outputs
    # from Modal and write them.
    if not run_dir.exists() or not any(run_dir.iterdir()):
        try:
            import modal  # noqa: WPS433

            call = modal.FunctionCall.from_id(data["modal_call_id"])
            outputs = call.get(timeout=30)
        except Exception as e:
            return classify_modal_exception(e)
        try:
            _write_outputs_to_disk(run_dir, outputs)
        except Exception as e:
            return make_error(
                "RESULT_WRITE_FAILED",
                f"Failed to write outputs to {run_dir}: {type(e).__name__}: {e}",
            )

    files = summarize_files(run_dir)
    response: Dict[str, Any] = make_success(
        job_id=job_id,
        run_dir=str(run_dir),
        files=files,
    )

    if parse_scores:
        scores = parse_chai1_scores(run_dir)
        response["scores"] = scores
        if scores:
            # top by aggregate_score (None sorted last), stable by rank
            def _key(entry):
                s = entry.get("aggregate_score")
                return (s is None, -s if isinstance(s, (int, float)) else 0, entry["rank"])

            top = sorted(scores, key=_key)[0]
            response["top_model_cif"] = top.get("model_cif")
            response["top_iptm"] = top.get("iptm")
            response["top_ptm"] = top.get("ptm")

    return response


# ---------------------------------------------------------------------------
# Tool: chai1_cancel
# ---------------------------------------------------------------------------

@mcp.tool()
def chai1_cancel(job_id: str) -> dict:
    """Cancel a running Chai-1 job via modal.FunctionCall.cancel()."""
    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id}")

    if data.get("status") in ("completed", "failed", "cancelled"):
        return make_success(
            job_id=job_id,
            state=data["status"],
            message="Job is already terminal; nothing to cancel.",
        )

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(data["modal_call_id"])
        call.cancel()
    except Exception as e:
        return make_error(
            "CANCEL_FAILED",
            f"{type(e).__name__}: {e}",
            job_id=job_id,
        )

    store.update(job_id, status="cancelled", finished_at=utcnow_iso())
    return make_success(job_id=job_id, state="cancelled")


# ---------------------------------------------------------------------------
# Tool: chai1_list_jobs
# ---------------------------------------------------------------------------

@mcp.tool()
def chai1_list_jobs(status: Optional[str] = None, limit: int = 20) -> dict:
    """List Chai-1 jobs, newest first.

    Args:
        status: If provided, filter to one of
            pending|running|completed|failed|cancelled.
        limit: Max number of entries to return (default 20).

    Returns:
        {"status": "ok", "jobs": [ ...brief job records... ]}
    """
    if status is not None and status not in {
        "pending", "running", "completed", "failed", "cancelled",
    }:
        return make_error(
            "INVALID_PARAM",
            f"status must be one of pending|running|completed|failed|cancelled, got {status!r}",
        )
    if not isinstance(limit, int) or limit <= 0:
        return make_error("INVALID_PARAM", f"limit must be positive int, got {limit!r}")

    entries = store.list_all(status=status, limit=limit)
    brief = []
    for d in entries:
        brief.append({
            "job_id": d.get("job_id"),
            "state": d.get("status"),
            "created_at": d.get("created_at"),
            "run_dir": d.get("run_dir"),
            "modal_call_id": d.get("modal_call_id"),
            "run_name": d.get("run_name"),
        })
    return make_success(jobs=brief, count=len(brief))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
