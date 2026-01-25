# LangFuse tracing integration

"""
Distributed tracing for Medical AI Agent System.

Features:
- Span creation and tracking
- Trace context propagation
- Performance timing
- Event recording
- Integrations (OpenTelemetry, Jaeger)
"""

import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Optional, Generator, List
from dataclasses import dataclass, field

# Global tracer instance
_tracer: Optional['SimpleTracer'] = None

# Global active trace context
_trace_context: Dict[str, Any] = {}


@dataclass
class Span:
    """
    Represents a single span in a trace.
    
    Attributes:
        span_id: Unique span identifier
        trace_id: Parent trace identifier
        name: Operation name
        start_time: When span started (Unix timestamp)
        end_time: When span ended (Unix timestamp, or None if active)
        duration_ms: Duration in milliseconds
        status: success, error, or running
        attributes: Custom attributes/tags
        events: List of events that occurred
        parent_span_id: Parent span ID (if nested)
    """
    span_id: str
    trace_id: str
    name: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    status: str = "running"
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    parent_span_id: Optional[str] = None
    
    def end(self, status: str = "success") -> None:
        """
        End the span.
        
        Args:
            status: Span completion status
        """
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000
        self.status = status
    
    def add_event(self, name: str, **attributes) -> None:
        """
        Record an event within the span.
        
        Args:
            name: Event name
            **attributes: Event attributes
        """
        self.events.append({
            "name": name,
            "timestamp": datetime.utcnow().isoformat(),
            "attributes": attributes
        })
    
    def set_attribute(self, key: str, value: Any) -> None:
        """Set a span attribute."""
        self.attributes[key] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert span to dictionary."""
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events,
            "parent_span_id": self.parent_span_id,
        }


class SimpleTracer:
    """
    Simple tracer for distributed tracing.
    
    Tracks spans and manages trace context.
    """
    
    def __init__(self, sample_rate: float = 1.0):
        """
        Initialize tracer.
        
        Args:
            sample_rate: Fraction of traces to sample (0.0-1.0)
        """
        self.sample_rate = sample_rate
        self.active_spans: Dict[str, Span] = {}
        self.completed_spans: List[Span] = []
    
    def create_trace(self) -> str:
        """
        Create a new trace.
        
        Returns:
            New trace ID
        """
        trace_id = str(uuid.uuid4())
        _trace_context['trace_id'] = trace_id
        _trace_context['start_time'] = time.time()
        return trace_id
    
    def create_span(
        self,
        name: str,
        trace_id: str,
        parent_span_id: Optional[str] = None,
        **attributes
    ) -> Span:
        """
        Create a new span.
        
        Args:
            name: Span name/operation
            trace_id: Parent trace ID
            parent_span_id: Parent span ID (for nesting)
            **attributes: Span attributes
            
        Returns:
            Created span
        """
        span_id = str(uuid.uuid4())[:8]
        span = Span(
            span_id=span_id,
            trace_id=trace_id,
            name=name,
            start_time=time.time(),
            parent_span_id=parent_span_id,
            attributes=attributes
        )
        self.active_spans[span_id] = span
        return span
    
    def end_span(self, span: Span, status: str = "success") -> None:
        """
        End a span.
        
        Args:
            span: Span to end
            status: Completion status
        """
        span.end(status=status)
        self.active_spans.pop(span.span_id, None)
        self.completed_spans.append(span)
    
    def get_active_span(self) -> Optional[Span]:
        """Get the most recently created active span."""
        if self.active_spans:
            return list(self.active_spans.values())[-1]
        return None
    
    def get_trace_context(self) -> Dict[str, Any]:
        """Get current trace context."""
        return _trace_context.copy()


def setup_tracing(sample_rate: float = 1.0) -> None:
    """
    Initialize tracing.
    
    Args:
        sample_rate: Fraction of traces to sample
    """
    global _tracer
    _tracer = SimpleTracer(sample_rate=sample_rate)


def get_tracer() -> SimpleTracer:
    """
    Get the global tracer instance.
    
    Returns:
        Global tracer
        
    Raises:
        RuntimeError: If tracing not initialized
    """
    if _tracer is None:
        raise RuntimeError(
            "Tracing not initialized. Call setup_tracing() first."
        )
    return _tracer


def create_trace() -> str:
    """
    Create a new trace.
    
    Returns:
        Trace ID
    """
    tracer = get_tracer()
    return tracer.create_trace()


def create_span(
    name: str,
    trace_id: str,
    parent_span_id: Optional[str] = None,
    **attributes
) -> Span:
    """
    Create a new span.
    
    Args:
        name: Span operation name
        trace_id: Trace ID
        parent_span_id: Parent span ID (for nesting)
        **attributes: Span attributes
        
    Returns:
        Created span
    """
    tracer = get_tracer()
    return tracer.create_span(
        name=name,
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        **attributes
    )


def end_span(span: Span, status: str = "success") -> None:
    """
    End a span.
    
    Args:
        span: Span to end
        status: Completion status
    """
    tracer = get_tracer()
    tracer.end_span(span, status=status)


def get_active_span() -> Optional[Span]:
    """Get the currently active span."""
    tracer = get_tracer()
    return tracer.get_active_span()


@contextmanager
def trace_context(
    name: str,
    trace_id: str,
    parent_span_id: Optional[str] = None,
    **attributes
) -> Generator[Span, None, None]:
    """
    Context manager for span creation and tracking.
    
    Args:
        name: Span name
        trace_id: Trace ID
        parent_span_id: Parent span ID
        **attributes: Span attributes
        
    Yields:
        Created span
        
    Example:
        ```python
        with trace_context("validate_input", trace_id, patient_id="P001") as span:
            # Do work
            span.add_event("validation_passed")
        # Span automatically ended
        ```
    """
    tracer = get_tracer()
    span = tracer.create_span(
        name=name,
        trace_id=trace_id,
        parent_span_id=parent_span_id,
        **attributes
    )
    
    try:
        yield span
        tracer.end_span(span, status="success")
    except Exception as e:
        span.add_event("error", error=str(e), error_type=type(e).__name__)
        tracer.end_span(span, status="error")
        raise


def record_event(
    name: str,
    trace_id: str,
    **attributes
) -> None:
    """
    Record an event in the current trace.
    
    Args:
        name: Event name
        trace_id: Trace ID
        **attributes: Event attributes
    """
    tracer = get_tracer()
    span = tracer.get_active_span()
    
    if span:
        span.add_event(name, **attributes)


def set_span_attribute(key: str, value: Any) -> None:
    """
    Set an attribute on the active span.
    
    Args:
        key: Attribute name
        value: Attribute value
    """
    tracer = get_tracer()
    span = tracer.get_active_span()
    
    if span:
        span.set_attribute(key, value)


def get_trace_summary(trace_id: str) -> Dict[str, Any]:
    """
    Get summary of completed trace.
    
    Args:
        trace_id: Trace ID
        
    Returns:
        Trace summary with all spans
    """
    tracer = get_tracer()
    
    # Filter spans by trace_id
    spans = [s for s in tracer.completed_spans if s.trace_id == trace_id]
    
    total_duration = 0
    if spans:
        earliest_start = min(s.start_time for s in spans)
        latest_end = max(s.end_time for s in spans if s.end_time)
        total_duration = (latest_end - earliest_start) * 1000
    
    return {
        "trace_id": trace_id,
        "span_count": len(spans),
        "total_duration_ms": total_duration,
        "spans": [s.to_dict() for s in spans],
        "timestamp": datetime.utcnow().isoformat(),
    }


def export_trace(trace_id: str) -> Dict[str, Any]:
    """
    Export a complete trace for external systems.
    
    Args:
        trace_id: Trace ID to export
        
    Returns:
        Complete trace data
    """
    return get_trace_summary(trace_id)