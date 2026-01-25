# src/observability/__init__.py
"""
Observability layer for Medical AI Agent System.

Exports:
- Structured logging helpers
- Tracing helpers (currently lightweight stubs)
"""

from src.observability.logging import (
    setup_logging,
    get_logger,
    log_pipeline_start,
    log_pipeline_end,
    log_error,
    log_llm_call,
    log_validation,
    log_audit,
    log_performance,
)

from src.observability.tracing import (
    setup_tracing,
    get_tracer,
    get_active_span,
    create_span,
)

__all__ = [
    # Logging
    "setup_logging",
    "get_logger",
    "log_pipeline_start",
    "log_pipeline_end",
    "log_error",
    "log_llm_call",
    "log_validation",
    "log_audit",
    "log_performance",
    # Tracing
    "setup_tracing",
    "get_tracer",
    "get_active_span",
    "create_span",
]
