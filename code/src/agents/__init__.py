"""
PRISM agents package (Section "Method: The PRISM Pipeline").

On package import, installs a local-file trace processor so that all SDK
Agent runs write their traces to:

    data/traces/run-{trace_id}.jsonl

instead of being sent to a hosted tracing dashboard.

Rationale: the posts processed by the pipeline are patient self-disclosures,
so traces stay local. The install replaces all existing trace processors with
a single LocalFileTraceProcessor; the SDK's default hosted processor is not
used.

To bypass this (for example to debug SDK behavior against a hosted
dashboard), call `set_trace_processors(...)` after importing this package.
"""
from src.agents.tracing import install_local_trace_processor

# Idempotent: replaces the active processor list with a single local one.
install_local_trace_processor()
