# src/__init__.py
"""
Medical AI Agent System

Main package initialization.

Exports core modules and utilities:
- Configuration (settings, prompts)
- LLM Model Manager (Gemini API)
- Models (schemas, state)
- Pipeline (graph, nodes)
- Observability (logging, tracing)
- API (FastAPI app)
"""

# ============================================
# CONFIG MODULE
# ============================================
from src.config import (
    LLMSettings,
    ObservabilitySettings,
    Settings,
    get_settings,
    reload_settings,
    get_stage_1_prompt,
    get_stage_2_prompt,
    STAGE_1_SYSTEM_PROMPT,
    STAGE_2_SYSTEM_PROMPT,
)

# ============================================
# LLM MODULE
# ============================================
from src.llm.model_manager import (
    GeminiModelManager,
    get_model_manager,
    reset_model_manager,
)

# ============================================
# MODELS MODULE
# ============================================
from src.models.schemas import (
    PatientBasicInfo,
    VitalSigns,
    PatientInputStage1,
    PatientInputStage2,
    Symptom,
    Stage1Response,
    Diagnosis,
    Stage2Response,
    ErrorResponse,
    HealthCheckResponse,
)

from src.models.state import (
    AgentState,
    NodeExecutionLog,
    create_initial_state,
)

# ============================================
# PIPELINE MODULE
# ============================================
from src.pipeline.graph import (
    build_graph,
    build_stage_1_graph,
    build_stage_2_graph,
)

from src.pipeline.nodes import (
    validate_input,
    build_prompt,
    invoke_llm,
    parse_response,
    log_execution,
)

# ============================================
# OBSERVABILITY MODULE
# ============================================
from src.observability import (
    setup_logging,
    get_logger,
    get_tracer,
    create_span,
    log_pipeline_start,
    log_pipeline_end,
    log_error,
    log_llm_call,
    log_validation,
    log_audit,
    log_performance,
)

# ============================================
# API MODULE
# ============================================
from src.api.main import app

# ============================================
# VERSION & METADATA
# ============================================
__version__ = "0.1.0"
__author__ = "Medical AI Team"
__description__ = "RAG-based medical AI system for Indian healthcare"

# ============================================
# PUBLIC API
# ============================================
__all__ = [
    # Version
    "__version__",
    "__author__",
    "__description__",
    # Config
    "LLMSettings",
    "ObservabilitySettings",
    "Settings",
    "get_settings",
    "reload_settings",
    "get_stage_1_prompt",
    "get_stage_2_prompt",
    "STAGE_1_SYSTEM_PROMPT",
    "STAGE_2_SYSTEM_PROMPT",
    # LLM
    "GeminiModelManager",
    "get_model_manager",
    "reset_model_manager",
    # Models - Schemas
    "PatientBasicInfo",
    "VitalSigns",
    "PatientInputStage1",
    "PatientInputStage2",
    "Symptom",
    "Stage1Response",
    "Diagnosis",
    "Stage2Response",
    "ErrorResponse",
    "HealthCheckResponse",
    # Models - State
    "AgentState",
    "NodeExecutionLog",
    "create_initial_state",
    # Pipeline
    "build_graph",
    "build_stage_1_graph",
    "build_stage_2_graph",
    "validate_input",
    "build_prompt",
    "invoke_llm",
    "parse_response",
    "log_execution",
    # Observability
    "setup_observability",
    "get_logger",
    "get_tracer",
    "create_trace",
    "trace_context",
    "log_pipeline_start",
    "log_pipeline_end",
    "log_error",
    "log_llm_call",
    "log_validation",
    "log_audit",
    "log_performance",
    # API
    "app",
]
