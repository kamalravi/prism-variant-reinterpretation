"""
PRISM-Genetics agents package.

On package import, automatically installs the local-file trace processor
so that all SDK Agent runs write their traces to:

    data/traces/run-{trace_id}.jsonl

instead of being shipped to OpenAI's hosted dashboard.

Why this matters: Reddit posts processed by the pipeline are patient
self-disclosure. Per the Block H design doc §4, traces stay local for
HMS / IRB compliance. The local-file processor satisfies that constraint;
the default OpenAI-dashboard processor does NOT.

The install replaces all existing trace processors with a single
LocalFileTraceProcessor, so traces will NOT be uploaded to OpenAI even
though the SDK's default behavior would do so.

If you ever need to bypass this (e.g., debugging against OpenAI's dashboard
for SDK issues), call `set_trace_processors(...)` after importing this
package to override.
"""
from src.agents.tracing import install_local_trace_processor

# Idempotent: replaces the active processor list with a single local one.
# Runs once at first package import.
install_local_trace_processor()
