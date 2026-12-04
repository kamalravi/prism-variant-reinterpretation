"""
Local-file tracing processor for the PRISM agent pipeline.

Writes every trace start, span start, span end, and trace end event as a
JSONL record into `data/traces/run-{run_id}.jsonl`. This keeps the full
audit trail of every pipeline run on disk, locally — no third-party
observability dashboard is involved (a constraint for HMS / IRB given
that Reddit content is patient self-disclosure).

Usage:
    from src.agents.tracing import install_local_trace_processor
    install_local_trace_processor()

After install, every SDK Agent run automatically emits spans into the
trace file for the current run_id. The processor is idempotent: calling
install_local_trace_processor() multiple times replaces the active
processor list with the local one.

File layout:
    data/traces/
        run-{run_id}.jsonl    one file per pipeline run; lines append in
                              time order (trace_start, span_start, span_end,
                              ..., trace_end)

The trace_id is determined by the SDK (a UUID-like string per run). We use
the SDK's trace_id as the run_id by default, but callers may override by
setting the `metadata['run_id']` on the trace at the orchestrator level
(see src/workflow.py once it's wired up in H6).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agents.tracing import (
    Span,
    Trace,
    TracingProcessor,
    set_trace_processors,
)


# Default location for trace files. Overridable via PRISM_TRACE_DIR env var.
DEFAULT_TRACE_DIR = Path("data/traces")


def _trace_dir() -> Path:
    override = os.environ.get("PRISM_TRACE_DIR")
    if override:
        return Path(override)
    return DEFAULT_TRACE_DIR


def _run_file(trace_id: str) -> Path:
    return _trace_dir() / f"run-{trace_id}.jsonl"


def _append_line(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, default=str) + "\n")


class LocalFileTraceProcessor(TracingProcessor):
    """Append-only JSONL writer for trace and span events.

    Records emitted to disk:
        - event=trace_start  on_trace_start
        - event=span_start   on_span_start
        - event=span_end     on_span_end
        - event=trace_end    on_trace_end

    Each record carries the trace_id and the SDK-provided export() payload
    so that downstream tooling can reconstruct the full call tree.
    """

    def on_trace_start(self, trace: Trace) -> None:
        payload = {
            "event": "trace_start",
            "trace_id": trace.trace_id,
            "name": trace.name,
            "export": trace.export(),
        }
        _append_line(_run_file(trace.trace_id), payload)

    def on_trace_end(self, trace: Trace) -> None:
        payload = {
            "event": "trace_end",
            "trace_id": trace.trace_id,
            "name": trace.name,
            "export": trace.export(),
        }
        _append_line(_run_file(trace.trace_id), payload)

    def on_span_start(self, span: Span[Any]) -> None:
        payload = {
            "event": "span_start",
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "started_at": span.started_at,
            "export": span.export(),
        }
        _append_line(_run_file(span.trace_id), payload)

    def on_span_end(self, span: Span[Any]) -> None:
        payload = {
            "event": "span_end",
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "started_at": span.started_at,
            "ended_at": span.ended_at,
            "error": span.error,
            "export": span.export(),
        }
        _append_line(_run_file(span.trace_id), payload)

    def shutdown(self) -> None:
        # No persistent resources to release (file handles open/close per write).
        pass

    def force_flush(self) -> None:
        # All writes are flushed at append time (no buffering).
        pass


def install_local_trace_processor() -> LocalFileTraceProcessor:
    """Replace the active trace processor list with a single local-file processor.

    Returns the installed processor instance so callers can inspect / shut it
    down at process exit if needed.
    """
    processor = LocalFileTraceProcessor()
    set_trace_processors([processor])
    return processor


def trace_file_for(trace_id: str) -> Path:
    """Return the on-disk path where traces for a given trace_id are written."""
    return _run_file(trace_id)
