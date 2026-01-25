# src/api/routes.py
"""
API routes for Medical AI Agent System.

Implements endpoints for:
- Stage 1: Symptom suggestion
- Stage 2: Diagnosis suggestion
"""

from typing import Optional
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, status

from src.config.settings import get_settings
from src.models.schemas import (
    PatientInputStage1,
    PatientInputStage2,
    Stage1Response,
    Stage2Response,
    HealthCheckResponse,
    ErrorResponse
)
from src.models.state import create_initial_state, AgentState
from src.pipeline.graph import build_graph
from src.observability.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()
router = APIRouter(tags=["Medical AI Agent"])


# ==================== STAGE 1: SYMPTOM SUGGESTION ====================

@router.post(
    "/stage1",
    response_model=Stage1Response,
    summary="Stage 1: Symptom Suggestion",
    description="Analyze patient data and suggest potential symptoms based on vitals and history.",
    responses={
        200: {"description": "Successfully generated symptom suggestions"},
        400: {"description": "Invalid input data", "model": ErrorResponse},
        500: {"description": "Internal server error", "model": ErrorResponse}
    }
)
async def stage1_symptom_suggestion(payload: PatientInputStage1) -> Stage1Response:
    """
    Stage 1: Symptom Suggestion
    
    Takes patient information (demographics, vitals, history, allergies) and 
    uses an LLM to suggest 5-7 potential symptoms with confidence scores.
    
    Args:
        payload: PatientInputStage1 object with patient data
        
    Returns:
        Stage1Response with suggested symptoms
        
    Raises:
        HTTPException: On validation or processing errors
    """
    
    trace_id = str(uuid.uuid4())
    logger.info(
        "Stage 1 request received",
        extra={
            "trace_id": trace_id,
            "patient_id": payload.patient_info.patient_id,
            "age": payload.patient_info.age_years,
            "sex": payload.patient_info.sex
        }
    )
    
    try:
        # 1. Validate input
        logger.debug(
            "Validating Stage 1 input",
            extra={"trace_id": trace_id}
        )
        
        # Check patient ID
        if not payload.patient_info.patient_id or len(payload.patient_info.patient_id.strip()) == 0:
            raise ValueError("Patient ID cannot be empty")
        
        # Check age
        if payload.patient_info.age_years < 0 or payload.patient_info.age_years > 150:
            raise ValueError("Age must be between 0 and 150 years")
        
        # Check medical history
        if not payload.medical_history or len(payload.medical_history.strip()) == 0:
            raise ValueError("Medical history cannot be empty")
        
        # Check vital signs ranges (basic validation)
        if payload.vitals.temperature_celsius < 35 or payload.vitals.temperature_celsius > 45:
            raise ValueError("Temperature must be between 35°C and 45°C")
        
        if payload.vitals.heart_rate_bpm < 30 or payload.vitals.heart_rate_bpm > 200:
            raise ValueError("Heart rate must be between 30 and 200 bpm")
        
        if payload.vitals.oxygen_saturation_percent < 50 or payload.vitals.oxygen_saturation_percent > 100:
            raise ValueError("Oxygen saturation must be between 50% and 100%")
        
        logger.debug(
            "Input validation passed",
            extra={"trace_id": trace_id}
        )
        
        # 2. Create initial state
        logger.debug(
            "Creating initial state",
            extra={"trace_id": trace_id}
        )
        
        state = create_initial_state(
            patient_info=payload.patient_info,
            vitals=payload.vitals,
            medical_history=payload.medical_history,
            known_allergies=payload.known_allergies,
            additional_context=payload.additional_context
        )
        
        # Add trace ID to state
        state.trace_id = trace_id
        
        # 3. Execute pipeline
        logger.info(
            "Executing Stage 1 pipeline",
            extra={"trace_id": trace_id}
        )
        
        graph = build_graph()
        result_state = await graph.ainvoke(
            state.to_dict(),
            config={"stage": "stage_1"}
        )
        
        # Convert result back to state
        final_state = AgentState(**result_state)
        
        logger.info(
            "Stage 1 completed successfully",
            extra={
                "trace_id": trace_id,
                "patient_id": payload.patient_info.patient_id,
                "symptoms_count": len(final_state.stage_1_response.suggested_symptoms)
            }
        )
        
        # 4. Return response
        return final_state.stage_1_response
        
    except ValueError as e:
        logger.warning(
            "Stage 1 validation failed",
            extra={
                "trace_id": trace_id,
                "error": str(e),
                "patient_id": payload.patient_info.patient_id
            }
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.error(
            "Stage 1 processing failed",
            extra={
                "trace_id": trace_id,
                "error": str(e),
                "patient_id": payload.patient_info.patient_id
            },
            exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process Stage 1 request. Please try again."
        )


# ==================== STAGE 2: DIAGNOSIS SUGGESTION ====================

@router.post(
    "/stage2",
    response_model=Stage2Response,
    summary="Stage 2: Diagnosis Suggestion",
    description="Generate differential diagnoses based on confirmed symptoms and patient data.",
    responses={
        200: {"description": "Successfully generated diagnoses"},
        400: {"description": "Invalid input data", "model": ErrorResponse},
        500: {"description": "Internal server error", "model": ErrorResponse}
    }
)
async def stage2_diagnosis_suggestion(payload: PatientInputStage2) -> Stage2Response:
    """
    Stage 2: Diagnosis Suggestion
    
    Takes patient information and confirmed symptoms, then uses an LLM to suggest
    top 3-5 differential diagnoses with supporting features, investigations needed,
    and red flags.
    
    Args:
        payload: PatientInputStage2 object with patient data and confirmed symptoms
        
    Returns:
        Stage2Response with differential diagnoses
        
    Raises:
        HTTPException: On validation or processing errors
    """
    
    trace_id = str(uuid.uuid4())
    logger.info(
        "Stage 2 request received",
        extra={
            "trace_id": trace_id,
            "patient_id": payload.patient_info.patient_id,
            "symptoms_count": len(payload.confirmed_symptoms) if payload.confirmed_symptoms else 0
        }
    )
    
    try:
        # 1. Validate input
        logger.debug(
            "Validating Stage 2 input",
            extra={"trace_id": trace_id}
        )
        
        # Check patient ID
        if not payload.patient_info.patient_id or len(payload.patient_info.patient_id.strip()) == 0:
            raise ValueError("Patient ID cannot be empty")
        
        # Check age
        if payload.patient_info.age_years < 0 or payload.patient_info.age_years > 150:
            raise ValueError("Age must be between 0 and 150 years")
        
        # Check medical history
        if not payload.medical_history or len(payload.medical_history.strip()) == 0:
            raise ValueError("Medical history cannot be empty")
        
        # Check confirmed symptoms
        if not payload.confirmed_symptoms or len(payload.confirmed_symptoms) == 0:
            raise ValueError("At least one confirmed symptom is required")
        
        if len(payload.confirmed_symptoms) > 20:
            raise ValueError("Cannot have more than 20 confirmed symptoms")
        
        # Check vital signs ranges
        if payload.vitals.temperature_celsius < 35 or payload.vitals.temperature_celsius > 45:
            raise ValueError("Temperature must be between 35°C and 45°C")
        
        if payload.vitals.heart_rate_bpm < 30 or payload.vitals.heart_rate_bpm > 200:
            raise ValueError("Heart rate must be between 30 and 200 bpm")
        
        if payload.vitals.oxygen_saturation_percent < 50 or payload.vitals.oxygen_saturation_percent > 100:
            raise ValueError("Oxygen saturation must be between 50% and 100%")
        
        # Check confirmed_by field
        if payload.confirmed_by not in ["doctor", "patient"]:
            raise ValueError("confirmed_by must be 'doctor' or 'patient'")
        
        logger.debug(
            "Input validation passed",
            extra={"trace_id": trace_id}
        )
        
        # 2. Create initial state
        logger.debug(
            "Creating state with confirmed symptoms",
            extra={
                "trace_id": trace_id,
                "symptoms": payload.confirmed_symptoms
            }
        )
        
        state = create_initial_state(
            patient_info=payload.patient_info,
            vitals=payload.vitals,
            medical_history=payload.medical_history,
            known_allergies=payload.known_allergies,
            additional_context=payload.additional_context
        )
        
        # Add confirmed symptoms and trace ID
        state.confirmed_symptoms = payload.confirmed_symptoms
        state.confirmed_by = payload.confirmed_by
        state.trace_id = trace_id
        
        # 3. Execute pipeline
        logger.info(
            "Executing Stage 2 pipeline",
            extra={
                "trace_id": trace_id,
                "confirmed_by": payload.confirmed_by
            }
        )
        
        graph = build_graph()
        result_state = await graph.ainvoke(
            state.to_dict(),
            config={"stage": "stage_2"}
        )
        
        # Convert result back to state
        final_state = AgentState(**result_state)
        
        logger.info(
            "Stage 2 completed successfully",
            extra={
                "trace_id": trace_id,
                "patient_id": payload.patient_info.patient_id,
                "diagnoses_count": len(final_state.stage_2_response.differential_diagnoses)
            }
        )
        
        # 4. Return response
        return final_state.stage_2_response
        
    except ValueError as e:
        logger.warning(
            "Stage 2 validation failed",
            extra={
                "trace_id": trace_id,
                "error": str(e),
                "patient_id": payload.patient_info.patient_id
            }
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.error(
            "Stage 2 processing failed",
            extra={
                "trace_id": trace_id,
                "error": str(e),
                "patient_id": payload.patient_info.patient_id
            },
            exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process Stage 2 request. Please try again."
        )


# ==================== HEALTH CHECK ====================

@router.get(
    "/health",
    response_model=dict,
    summary="Health Check",
    description="Check if the API and its components are healthy."
)
async def health_check_endpoint():
    """
    Health check endpoint.
    
    Returns:
        dict: Health status with component information
    """
    try:
        logger.debug("Health check requested")
        
        from src.llm.model_manager import get_model_manager
        
        settings = get_settings()
        llm_manager = get_model_manager()
        
        response = {
            "status": "healthy",
            "version": "0.1.0",
            "environment": settings.env,
            "timestamp": datetime.utcnow().isoformat(),
            "components": {
                "api": "✅ running",
                "config": "✅ loaded",
                "llm": "✅ initialized" if llm_manager else "⚠️ warning",
                "logging": "✅ active"
            },
            "llm_provider": settings.llm.provider,
            "llm_model": settings.llm.model_name
        }
        
        logger.info("Health check passed")
        return response
        
    except Exception as e:
        logger.error(
            "Health check failed",
            extra={"error": str(e)},
            exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        )