
# src/models/__init__.py
"""
Data models package for the Medical AI Agent System.

Provides Pydantic data validation models for:
- Input validation (PatientInputStage1, PatientInputStage2)
- Response serialization (Stage1Response, Stage2Response)
- Agent state management (AgentState)
- Individual domain models (VitalSigns, Symptom, Diagnosis, etc.)

Exports:
- Input models: PatientInputStage1, PatientInputStage2
- Response models: Stage1Response, Stage2Response
- Domain models: VitalSigns, PatientBasicInfo, Symptom, Diagnosis
- State models: AgentState
- Error models: ErrorResponse, HealthCheckResponse
"""

from .schemas import (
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
from .state import AgentState, create_initial_state

__all__ = [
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
    "AgentState",
    "create_initial_state",
]

__version__ = "0.1.0"