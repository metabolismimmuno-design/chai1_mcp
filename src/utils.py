"""Shared utilities for chai1_mcp.

- Absolute-path and FASTA validation (schema-layer rejections)
- JSON-backed JobStore with fcntl locking (pattern from src/mcp/status_cache.py)
- Chai-1 score JSON parsing
- Unified error/success response formatting

All paths accepted or emitted by tools are absolute.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Path wiring
# ---------------------------------------------------------------------------

CACHE_ROOT = Path(os.environ.get("CHAI1_MCP_CACHE", Path.home() / ".cache" / "chai1_mcp"))
JOBS_DIR = CACHE_ROOT / "jobs"
LOGS_DIR = CACHE_ROOT / "logs"


def ensure_cache_dirs() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_paths() -> Dict[str, Path]:
    """Put src/ on sys.path so `tools.*` can be imported if needed."""
    src_dir = Path(__file__).parent.resolve()
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return {"src_dir": src_dir, "cache_root": CACHE_ROOT}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------

def make_error(error_code: str, message: str, **extra: Any) -> Dict[str, Any]:
    response = {"status": "error", "error_code": error_code, "message": message}
    response.update(extra)
    return response


def make_success(**data: Any) -> Dict[str, Any]:
    return {"status": "ok", **data}


# ---------------------------------------------------------------------------
# Schema-layer validation
# ---------------------------------------------------------------------------

_RUN_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")
_FASTA_SUFFIXES = {".faa", ".fasta"}
_PROTEIN_HEADER_RE = re.compile(r"^>protein\|name=[^\s]+", re.MULTILINE)
_LIGAND_HEADER_RE = re.compile(r"^>ligand\|name=[^\s]+", re.MULTILINE)
_AA_BODY_RE = re.compile(r"^[A-Za-z*]+$")


class SchemaError(Exception):
    """Raised on schema-layer rejections. Carries an error_code for mapping."""

    def __init__(self, error_code: str, message: str, **extra: Any):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.extra = extra

    def as_response(self) -> Dict[str, Any]:
        return make_error(self.error_code, self.message, **self.extra)


def require_absolute_path(path_str: str, field: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        raise SchemaError(
            "REL_PATH",
            f"{field} must be absolute, got: {path_str}. "
            f"Use e.g. str(pathlib.Path(x).resolve()).",
            field=field,
        )
    return p


def require_existing_file(path: Path, field: str, suffixes: Optional[set] = None) -> Path:
    if not path.exists():
        raise SchemaError("FILE_NOT_FOUND", f"{field} does not exist: {path}", field=field)
    if not path.is_file():
        raise SchemaError("FILE_NOT_FOUND", f"{field} is not a file: {path}", field=field)
    if suffixes is not None and path.suffix.lower() not in suffixes:
        raise SchemaError(
            "INVALID_FASTA",
            f"{field} has unsupported suffix {path.suffix}; expected one of {sorted(suffixes)}",
            field=field,
        )
    return path


def validate_fasta_content(content: str) -> None:
    """Validate a FASTA string meant for Chai-1.

    Rules:
    1. Must contain at least one `>protein|name=...` header
    2. Each header must be followed by a non-empty body line
    3. Protein body must be uppercase amino-acid letters (case-tolerant, `*` allowed)
    4. If a `>ligand|name=...` header is present, its body must be non-empty
       (SMILES content is not deep-parsed)
    """
    if not content or not content.strip():
        raise SchemaError("INVALID_FASTA", "FASTA content is empty")

    if not _PROTEIN_HEADER_RE.search(content):
        raise SchemaError(
            "INVALID_FASTA",
            "No '>protein|name=...' header found in FASTA content",
        )

    # Walk the FASTA line by line and verify each header has a body
    lines = content.splitlines()
    current_header: Optional[str] = None
    current_header_line: int = -1
    current_body_parts: List[str] = []
    n_headers = 0

    def _flush(header: Optional[str], header_line: int, body_parts: List[str]) -> None:
        if header is None:
            return
        body = "".join(body_parts).strip()
        if not body:
            raise SchemaError(
                "INVALID_FASTA",
                f"Header at line {header_line + 1} has empty body: {header}",
                line=header_line + 1,
            )
        if header.startswith(">protein|name="):
            if not _AA_BODY_RE.match(body):
                raise SchemaError(
                    "INVALID_FASTA",
                    f"Protein body at line {header_line + 2} contains non-amino-acid characters",
                    line=header_line + 2,
                )

    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            _flush(current_header, current_header_line, current_body_parts)
            current_header = s
            current_header_line = i
            current_body_parts = []
            n_headers += 1
        else:
            current_body_parts.append(s)

    _flush(current_header, current_header_line, current_body_parts)

    if n_headers == 0:
        raise SchemaError("INVALID_FASTA", "FASTA contains no headers")


def validate_run_name(name: str) -> str:
    if not _RUN_NAME_RE.match(name):
        raise SchemaError(
            "INVALID_RUN_NAME",
            f"run_name must match ^[a-zA-Z0-9_\\-]{{1,64}}$, got: {name!r}",
        )
    return name


def validate_int_range(value: int, field: str, lo: int, hi: int,
                        warn_above: Optional[int] = None) -> List[str]:
    warnings: List[str] = []
    if not isinstance(value, int) or isinstance(value, bool):
        raise SchemaError("INVALID_PARAM", f"{field} must be int, got {type(value).__name__}")
    if value < lo or value > hi:
        raise SchemaError(
            "INVALID_PARAM",
            f"{field}={value} out of range [{lo}, {hi}]",
        )
    if warn_above is not None and value > warn_above:
        warnings.append(f"{field}={value} is above recommended max {warn_above}")
    return warnings


def validate_kwargs_dict(d: Optional[dict]) -> dict:
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise SchemaError("INVALID_PARAM", f"chai1_kwargs must be a dict, got {type(d).__name__}")
    for k, v in d.items():
        if not isinstance(k, str):
            raise SchemaError("INVALID_PARAM", f"chai1_kwargs keys must be str, got {type(k).__name__}")
        if not isinstance(v, (int, float, str, bool)):
            raise SchemaError(
                "INVALID_PARAM",
                f"chai1_kwargs[{k!r}] has unsupported value type {type(v).__name__}; "
                f"allowed: int/float/str/bool",
            )
    return dict(d)


# ---------------------------------------------------------------------------
# Job identity
# ---------------------------------------------------------------------------

def generate_job_id() -> str:
    ts = datetime.now().strftime("%y%m%d_%H%M")
    suffix = secrets.token_hex(2)
    return f"chai1_{ts}_{suffix}"


def job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def log_path(job_id: str) -> Path:
    return LOGS_DIR / f"{job_id}.log"


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Job store (fcntl-locked JSON per job)
# ---------------------------------------------------------------------------

class JobStore:
    """Per-job JSON file with advisory file locks.

    Each job is a single file at JOBS_DIR/{job_id}.json. Read-modify-write is
    done under an exclusive fcntl lock on the file itself. This mirrors the
    pattern in src/mcp/status_cache.py.
    """

    def __init__(self):
        ensure_cache_dirs()

    def create(self, job_id: str, data: Dict[str, Any]) -> Path:
        p = job_path(job_id)
        if p.exists():
            raise RuntimeError(f"Job file already exists: {p}")
        with open(p, "w") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                json.dump(data, f, indent=2)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return p

    def load(self, job_id: str) -> Optional[Dict[str, Any]]:
        p = job_path(job_id)
        if not p.exists():
            return None
        with open(p, "r") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                return json.load(f)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def update(self, job_id: str, **fields: Any) -> Dict[str, Any]:
        p = job_path(job_id)
        if not p.exists():
            raise FileNotFoundError(f"Job {job_id} not found")
        with open(p, "r+") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                data = json.load(f)
                data.update(fields)
                data["updated_at"] = utcnow_iso()
                f.seek(0)
                f.truncate()
                json.dump(data, f, indent=2)
                return data
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def list_all(self, status: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        if not JOBS_DIR.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for p in JOBS_DIR.glob("chai1_*.json"):
            try:
                with open(p, "r") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                    try:
                        data = json.load(f)
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except (json.JSONDecodeError, OSError):
                continue
            if status and data.get("status") != status:
                continue
            entries.append(data)
        entries.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return entries[:limit]


# ---------------------------------------------------------------------------
# Chai-1 output parsing
# ---------------------------------------------------------------------------

def parse_chai1_scores(run_dir: Path) -> List[Dict[str, Any]]:
    """Parse all scores.model_idx_*.npz files in run_dir.

    Chai-1's `run_inference` writes per-model scores as numpy .npz with
    keys: aggregate_score, ptm, iptm, per_chain_ptm, per_chain_pair_iptm,
    has_inter_chain_clashes, chain_chain_clashes. Each scalar field is
    stored as a length-1 float32 array, which we collapse with .item().

    Returns a list sorted by rank (model_idx ascending). Missing files or
    fields are returned as None — we do NOT fabricate scores.
    """
    results: List[Dict[str, Any]] = []
    if not run_dir.exists():
        return results

    try:
        import numpy as np  # noqa: WPS433
    except ImportError:
        return results

    score_files = sorted(run_dir.glob("**/scores.model_idx_*.npz"))
    for sf in score_files:
        m = re.search(r"scores\.model_idx_(\d+)\.npz$", sf.name)
        if not m:
            continue
        rank = int(m.group(1))
        try:
            with np.load(sf) as raw:
                fields = {k: raw[k] for k in raw.files}
        except (OSError, ValueError):
            continue

        cif_candidate = sf.parent / f"pred.model_idx_{rank}.cif"
        entry = {
            "rank": rank,
            "aggregate_score": _scalar(fields.get("aggregate_score")),
            "ptm": _scalar(fields.get("ptm")),
            "iptm": _scalar(fields.get("iptm")),
            "has_inter_chain_clashes": _scalar(fields.get("has_inter_chain_clashes")),
            "model_cif": str(cif_candidate.resolve()) if cif_candidate.exists() else None,
            "score_path": str(sf.resolve()),
        }
        results.append(entry)

    results.sort(key=lambda e: e["rank"])
    return results


def _scalar(arr: Any) -> Any:
    """Collapse a length-1 numpy array to a Python scalar; pass through None."""
    if arr is None:
        return None
    try:
        # numpy array path
        if hasattr(arr, "item"):
            if getattr(arr, "size", 1) == 1:
                return arr.item()
            return arr.tolist()
    except Exception:
        pass
    return arr


def summarize_files(run_dir: Path) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    if not run_dir.exists():
        return files
    for p in sorted(run_dir.glob("**/*")):
        if p.is_file():
            try:
                size_kb = round(p.stat().st_size / 1024, 1)
            except OSError:
                size_kb = None
            files.append({
                "path": str(p.resolve()),
                "rel_path": str(p.relative_to(run_dir)),
                "size_kb": size_kb,
            })
    return files


# ---------------------------------------------------------------------------
# Modal error mapping (log-tail heuristic)
# ---------------------------------------------------------------------------

def classify_modal_exception(exc: BaseException, log_tail: str = "") -> Dict[str, Any]:
    """Map a Modal-side exception to a chai1_mcp error_code.

    We inspect the exception class name, message, and optional log tail for
    keywords. Order matters: first match wins.
    """
    name = type(exc).__name__
    msg = str(exc)
    blob = f"{name}: {msg}\n{log_tail}".lower()

    if "out of memory" in blob or "oom" in blob:
        return make_error(
            "OOM",
            "Chai-1 ran out of GPU memory.",
            suggestion="Lower num_diffn_timesteps or redeploy chai1 with GPU=H100.",
            exception_type=name,
        )
    if "modulenotfounderror" in blob or "no module named" in blob:
        return make_error(
            "IMAGE_BUILD_INCOMPLETE",
            "Chai-1 Modal image appears incomplete (missing module).",
            suggestion="Retry the job once; the image may be rebuilding.",
            exception_type=name,
        )
    if "authentication" in blob or "unauthorized" in blob or "auth" in name.lower():
        return make_error(
            "MODAL_AUTH",
            f"Modal authentication failed: {msg}",
            suggestion="Run 'modal token new' to refresh credentials.",
            exception_type=name,
        )
    if "deadline exceeded" in blob or "streamterminatederror" in blob:
        return make_error(
            "MODAL_STREAM_TERMINATED",
            f"Modal stream terminated unexpectedly: {msg}",
            suggestion="This should not happen with spawn()-based flow; file a bug.",
            exception_type=name,
        )
    return make_error(
        "CHAI1_RUNTIME_ERROR",
        f"{name}: {msg}",
        exception_type=name,
    )
