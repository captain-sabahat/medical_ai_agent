# Structured JSON logging

"""
Structured logging for Medical AI Agent System.

Features:
- JSON formatted logs
- Contextual extra fields
- Audit trail logging
- Performance metrics
- Error tracking
"""

import json
import logging
import logging.handlers
from datetime import datetime
from typing import Any, Dict, Optional
import os

from src.config.settings import get_settings

# Global logger instances cache
_loggers: Dict[str, logging.Logger] = {}

# Log formatter for JSON output
class JSONFormatter(logging.Formatter):
    """Format logs as JSON for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON.
        
        Args:
            record: LogRecord to format
            
        Returns:
            JSON string with all context
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add extra fields
        if hasattr(record, '__dict__'):
            for key, value in record.__dict__.items():
                if key not in [
                    'name', 'msg', 'args', 'created', 'filename',
                    'funcName', 'levelname', 'levelno', 'lineno',
                    'module', 'msecs', 'message', 'pathname', 'process',
                    'processName', 'relativeCreated', 'thread', 'threadName',
                    'exc_info', 'exc_text', 'stack_info', 'getMessage'
                ]:
                    log_data[key] = value
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "value": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info)
            }
        
        return json.dumps(log_data)


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure logging for the application.
    
    Args:
        log_level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    # Create logs directory if it doesn't exist
    logs_dir = "logs"
    os.makedirs(logs_dir, exist_ok=True)
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level))
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create JSON formatter
    json_formatter = JSONFormatter()
    
    # Console handler (stdout)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level))
    console_handler.setFormatter(json_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (rotating)
    file_handler = logging.handlers.RotatingFileHandler(
        filename=f"{logs_dir}/medical_ai_agent.log",
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(json_formatter)
    root_logger.addHandler(file_handler)
    
    # Audit log handler (separate file)
    audit_handler = logging.FileHandler(f"{logs_dir}/audit.log")
    audit_handler.setLevel(logging.INFO)
    audit_handler.setFormatter(json_formatter)
    audit_logger = logging.getLogger("audit")
    audit_logger.addHandler(audit_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get or create a logger instance.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
    """
    if name not in _loggers:
        _loggers[name] = logging.getLogger(name)
    return _loggers[name]


def log_pipeline_start(
    trace_id: str,
    patient_id: str,
    stage: str,
    **kwargs
) -> None:
    """
    Log pipeline execution start.
    
    Args:
        trace_id: Unique trace identifier
        patient_id: Patient identifier
        stage: Pipeline stage (1 or 2)
        **kwargs: Additional context fields
    """
    logger = get_logger("pipeline")
    logger.info(
        f"Pipeline stage {stage} started",
        extra={
            "trace_id": trace_id,
            "patient_id": patient_id,
            "stage": stage,
            "event": "pipeline_start",
            **kwargs
        }
    )


def log_pipeline_end(
    trace_id: str,
    patient_id: str,
    stage: str,
    duration_ms: float,
    status: str = "success",
    **kwargs
) -> None:
    """
    Log pipeline execution end.
    
    Args:
        trace_id: Unique trace identifier
        patient_id: Patient identifier
        stage: Pipeline stage (1 or 2)
        duration_ms: Execution duration in milliseconds
        status: Execution status (success, failure)
        **kwargs: Additional context fields
    """
    logger = get_logger("pipeline")
    level = logging.INFO if status == "success" else logging.ERROR
    logger.log(
        level,
        f"Pipeline stage {stage} completed ({status})",
        extra={
            "trace_id": trace_id,
            "patient_id": patient_id,
            "stage": stage,
            "duration_ms": duration_ms,
            "status": status,
            "event": "pipeline_end",
            **kwargs
        }
    )


def log_error(
    trace_id: str,
    node: str,
    error: Exception,
    context: Optional[Dict[str, Any]] = None,
    **kwargs
) -> None:
    """
    Log error with full context.
    
    Args:
        trace_id: Unique trace identifier
        node: Node/function name where error occurred
        error: Exception instance
        context: Additional context dictionary
        **kwargs: Additional fields
    """
    logger = get_logger("pipeline")
    
    error_context = {
        "trace_id": trace_id,
        "node": node,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "event": "error",
    }
    
    if context:
        error_context["context"] = context
    
    error_context.update(kwargs)
    
    logger.exception(
        f"Error in node {node}",
        extra=error_context
    )


def log_llm_call(
    trace_id: str,
    model: str,
    prompt_length: int,
    response_length: int,
    duration_ms: float,
    tokens_used: Optional[Dict[str, int]] = None,
    **kwargs
) -> None:
    """
    Log LLM API call.
    
    Args:
        trace_id: Unique trace identifier
        model: Model name used
        prompt_length: Length of prompt
        response_length: Length of response
        duration_ms: Duration in milliseconds
        tokens_used: Dict with prompt_tokens, completion_tokens, total_tokens
        **kwargs: Additional fields
    """
    logger = get_logger("llm")
    logger.info(
        "LLM call completed",
        extra={
            "trace_id": trace_id,
            "model": model,
            "prompt_length": prompt_length,
            "response_length": response_length,
            "duration_ms": duration_ms,
            "tokens": tokens_used or {},
            "event": "llm_call",
            **kwargs
        }
    )


def log_validation(
    trace_id: str,
    entity: str,
    valid: bool,
    errors: Optional[list] = None,
    **kwargs
) -> None:
    """
    Log validation result.
    
    Args:
        trace_id: Unique trace identifier
        entity: Entity being validated
        valid: Whether validation passed
        errors: List of validation errors (if any)
        **kwargs: Additional fields
    """
    logger = get_logger("validation")
    level = logging.INFO if valid else logging.WARNING
    logger.log(
        level,
        f"Validation {'passed' if valid else 'failed'} for {entity}",
        extra={
            "trace_id": trace_id,
            "entity": entity,
            "valid": valid,
            "errors": errors or [],
            "event": "validation",
            **kwargs
        }
    )


def log_audit(
    trace_id: str,
    action: str,
    patient_id: str,
    user_id: Optional[str] = None,
    result: str = "success",
    **kwargs
) -> None:
    """
    Log audit trail entry (compliance).
    
    Args:
        trace_id: Unique trace identifier
        action: Action performed
        patient_id: Patient identifier
        user_id: User/actor identifier
        result: Action result (success, failure)
        **kwargs: Additional fields
    """
    logger = get_logger("audit")
    logger.info(
        f"Audit: {action}",
        extra={
            "trace_id": trace_id,
            "action": action,
            "patient_id": patient_id,
            "user_id": user_id,
            "result": result,
            "event": "audit",
            "timestamp": datetime.utcnow().isoformat(),
            **kwargs
        }
    )


def log_performance(
    trace_id: str,
    component: str,
    duration_ms: float,
    metric: Optional[Dict[str, float]] = None,
    **kwargs
) -> None:
    """
    Log performance metrics.
    
    Args:
        trace_id: Unique trace identifier
        component: Component name
        duration_ms: Execution duration
        metric: Additional metrics dict
        **kwargs: Additional fields
    """
    logger = get_logger("performance")
    
    # Warn if slow
    slow = duration_ms > 5000  # > 5 seconds
    level = logging.WARNING if slow else logging.DEBUG
    
    logger.log(
        level,
        f"Performance: {component} completed in {duration_ms}ms",
        extra={
            "trace_id": trace_id,
            "component": component,
            "duration_ms": duration_ms,
            "is_slow": slow,
            "metrics": metric or {},
            "event": "performance",
            **kwargs
        }
    )