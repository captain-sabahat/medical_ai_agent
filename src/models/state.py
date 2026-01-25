# AgentState (LangGraph state management)

"""
LangGraph State Management
Central state container for pipeline
"""

from dataclasses import dataclass, field
from typing import Optional, List
from datetime import datetime
import uuid

@dataclass
class NodeExecutionLog:
    """Log entry for node execution"""
    node_name: str
    status: str  # success, error, skipped
    duration_ms: float
    timestamp: str
    error_message: Optional[str] = None

@dataclass
class AgentState:
    """
    Central state container for LangGraph
    Manages patient data and pipeline results
    
    Philosophy:
    - Immutable fields: patient_info, vitals, medical_history (input data)
    - Mutable fields: responses, logs (computed results)
    - User override: confirmed_symptoms (user interaction point)
    """
    
    # ===== INPUT DATA (Immutable across stages) =====
    patient_info: object  # PatientBasicInfo
    vitals: object  # VitalSigns
    medical_history: str
    known_allergies: str
    chief_complaint: Optional[str] = None
    
    # ===== STAGE 1 OUTPUT =====
    stage_1_response: Optional[object] = None  # Stage1Response
    stage_1_error: Optional[str] = None
    stage_1_context: Optional[str] = None
    stage_1_raw_response: Optional[str] = None
    
    # ===== STAGE 2 INPUT/OUTPUT =====
    confirmed_symptoms: Optional[List[str]] = None  # User override
    confirmed_by: str = "doctor"
    stage_2_response: Optional[object] = None  # Stage2Response
    stage_2_error: Optional[str] = None
    stage_2_context: Optional[str] = None
    stage_2_raw_response: Optional[str] = None
    
    # ===== OBSERVABILITY =====
    execution_log: List[NodeExecutionLog] = field(default_factory=list)
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # ===== TIMESTAMPS =====
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    
    def log_node_execution(
        self,
        node_name: str,
        status: str,
        duration_ms: float,
        error: Optional[str] = None
    ) -> None:
        """
        Log a node's execution
        
        Args:
            node_name: Name of node
            status: success, error, or skipped
            duration_ms: Execution time in milliseconds
            error: Error message if failed
        """
        self.execution_log.append(
            NodeExecutionLog(
                node_name=node_name,
                status=status,
                duration_ms=duration_ms,
                timestamp=datetime.utcnow().isoformat(),
                error_message=error
            )
        )
        self.updated_at = datetime.utcnow().isoformat()
    
    def get_execution_summary(self) -> dict:
        """Get execution summary for logging"""
        total_duration = sum(log.duration_ms for log in self.execution_log)
        return {
            "trace_id": self.trace_id,
            "total_duration_ms": total_duration,
            "node_count": len(self.execution_log),
            "nodes": [
                {
                    "name": log.node_name,
                    "status": log.status,
                    "duration_ms": log.duration_ms,
                    "error": log.error_message
                }
                for log in self.execution_log
            ]
        }

def create_initial_state(patient_input) -> AgentState:
    """
    Factory function to create initial state
    
    Args:
        patient_input: PatientInputStage1 object
        
    Returns:
        Initialized AgentState
    """
    return AgentState(
        patient_info=patient_input.patient_info,
        vitals=patient_input.vitals,
        medical_history=patient_input.medical_history,
        known_allergies=patient_input.known_allergies,
        chief_complaint=getattr(patient_input, 'chief_complaint', None)
    )
