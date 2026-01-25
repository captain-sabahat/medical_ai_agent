"""
Pipeline nodes for Medical AI Agent System.

Each node is an async function that processes state.
All logic unchanged - only function names refactored (stage_1_ prefix removed).
"""

import time
import json
import logging
from typing import Optional
from datetime import datetime

from src.models.state import AgentState
from src.config.settings import get_settings
from src.config.prompts import get_stage_1_prompt, get_stage_2_prompt
from src.llm.model_manager import get_model_manager
from src.models.schemas import Symptom, Stage1Response, Diagnosis, Stage2Response
from pydantic import ValidationError

logger = logging.getLogger("medical_ai_agent.pipeline")

# ===== STAGE 1 NODES =====

async def validate_input(state: AgentState) -> AgentState:
    """
    Node 1: Validate patient input data
    
    Checks:
    - Age within physiological range (1-150)
    - Vitals within expected ranges
    - Required fields present and non-empty
    - No data type mismatches
    
    Returns:
        Updated state (unchanged if valid)
        
    Raises:
        ValueError: If validation fails
    """
    start_time = time.time()
    try:
        # Validate age
        if not (1 <= state.patient_info.age_years <= 150):
            raise ValueError(
                f"Age {state.patient_info.age_years} out of physiological range (1-150)"
            )
        
        # Validate temperature
        if not (35 <= state.vitals.temperature_celsius <= 42):
            raise ValueError(
                f"Temperature {state.vitals.temperature_celsius}°C out of range (35-42)"
            )
        
        # Validate heart rate
        if not (40 <= state.vitals.heart_rate_bpm <= 200):
            raise ValueError(
                f"Heart rate {state.vitals.heart_rate_bpm} out of range (40-200)"
            )
        
        # Validate blood pressure
        if not (80 <= state.vitals.blood_pressure_systolic <= 200):
            raise ValueError(
                f"BP systolic {state.vitals.blood_pressure_systolic} out of range"
            )
        
        # Validate respiratory rate
        if not (8 <= state.vitals.respiratory_rate_bpm <= 40):
            raise ValueError(
                f"RR {state.vitals.respiratory_rate_bpm} out of range (8-40)"
            )
        
        # Validate oxygen saturation
        if not (70 <= state.vitals.oxygen_saturation_percent <= 100):
            raise ValueError(
                f"O2 {state.vitals.oxygen_saturation_percent}% out of range (70-100)"
            )
        
        # Validate medical history
        if not state.medical_history or len(state.medical_history.strip()) == 0:
            raise ValueError("Medical history is required (cannot be empty)")
        
        # Log success
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("validate_input", "success", duration_ms)
        
        logger.info(
            f"✅ Input validation passed",
            extra={
                "patient_id": state.patient_info.patient_id,
                "age": state.patient_info.age_years,
                "temp": state.vitals.temperature_celsius
            }
        )
        
        return state
        
    except ValueError as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_1_error = str(e)
        state.log_node_execution("validate_input", "error", duration_ms, str(e))
        logger.error(f"❌ Input validation failed: {e}")
        raise


async def build_prompt(state: AgentState) -> AgentState:
    """
    Node 2: Build LLM prompt from patient data
    
    Creates human-readable context string with all patient info.
    This context is injected into LLM prompt template.
    
    Returns:
        Updated state with prompt context stored
    """
    start_time = time.time()
    try:
        # Build patient context dictionary
        patient_context = {
            "age": state.patient_info.age_years,
            "sex": state.patient_info.sex,
            "occupation": state.patient_info.occupation,
            "location": state.patient_info.location,
            "temperature": state.vitals.temperature_celsius,
            "heart_rate": state.vitals.heart_rate_bpm,
            "bp_systolic": state.vitals.blood_pressure_systolic,
            "bp_diastolic": state.vitals.blood_pressure_diastolic,
            "respiratory_rate": state.vitals.respiratory_rate_bpm,
            "oxygen_saturation": state.vitals.oxygen_saturation_percent,
            "medical_history": state.medical_history,
            "allergies": state.known_allergies,
            "chief_complaint": state.chief_complaint or "Not specified"
        }
        
        # Get system and user prompts
        system_prompt, user_prompt = get_stage_1_prompt(patient_context)
        
        # Store in state (for invoke_llm node)
        state.stage_1_system_prompt = system_prompt
        state.stage_1_user_prompt = user_prompt
        state.stage_1_context = json.dumps(patient_context)
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("build_prompt", "success", duration_ms)
        
        logger.debug(
            f"📝 Prompt built",
            extra={
                "context_size": len(state.stage_1_context),
                "duration_ms": duration_ms
            }
        )
        
        return state
        
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_1_error = str(e)
        state.log_node_execution("build_prompt", "error", duration_ms, str(e))
        logger.error(f"❌ Prompt building failed: {e}")
        raise


async def invoke_llm(state: AgentState) -> AgentState:
    """
    Node 3: Invoke LLM with patient context
    
    Calls LLM with:
    - System prompt (role definition)
    - User prompt (patient context + task)
    
    LLM returns JSON with suggested symptoms or diagnoses.
    
    Returns:
        Updated state with raw LLM response stored
    """
    start_time = time.time()
    try:
        # Get model manager
        model_manager = get_model_manager()
        
        # Invoke LLM (with automatic retry)
        llm_response = await model_manager.invoke(
            system_prompt=state.stage_1_system_prompt,
            user_message=state.stage_1_user_prompt,
            max_retries=get_settings().llm.max_retries
        )
        
        # Store raw response
        state.stage_1_raw_response = llm_response
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("invoke_llm", "success", duration_ms)
        
        logger.info(
            f"🤖 LLM invocation successful",
            extra={
                "model": get_settings().llm.model_name,
                "duration_ms": duration_ms,
                "response_length": len(llm_response)
            }
        )
        
        return state
        
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_1_error = str(e)
        state.log_node_execution("invoke_llm", "error", duration_ms, str(e))
        logger.error(f"❌ LLM invocation failed: {e}")
        raise


async def parse_response(state: AgentState) -> AgentState:
    """
    Node 4: Parse LLM response into structured format
    
    Process:
    1. Parse JSON from LLM response
    2. Validate structure (required fields)
    3. Map to Pydantic models (with validation)
    4. Create Stage1Response object
    
    Returns:
        Updated state with parsed response
    """
    start_time = time.time()
    try:
        # Parse JSON
        try:
            response_data = json.loads(state.stage_1_raw_response)
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM response is not valid JSON: {e}")
        
        # Validate required fields
        if "suggested_symptoms" not in response_data:
            raise ValueError("LLM response missing 'suggested_symptoms' field")
        
        if not isinstance(response_data["suggested_symptoms"], list):
            raise ValueError("'suggested_symptoms' must be a list")
        
        if len(response_data["suggested_symptoms"]) == 0:
            raise ValueError("'suggested_symptoms' list is empty")
        
        # Map to Pydantic models (validates each symptom)
        symptoms = []
        for symptom_data in response_data["suggested_symptoms"]:
            try:
                symptom = Symptom(**symptom_data)
                symptoms.append(symptom)
            except ValidationError as e:
                raise ValueError(f"Invalid symptom object: {e}")
        
        # Create Stage1Response
        state.stage_1_response = Stage1Response(
            patient_id=state.patient_info.patient_id,
            suggested_symptoms=symptoms,
            clinical_notes=response_data.get("clinical_notes", ""),
            timestamp=datetime.utcnow().isoformat(),
            model_used=get_settings().llm.model_name,
            trace_id=state.trace_id
        )
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("parse_response", "success", duration_ms)
        
        logger.info(
            f"✅ Response parsed successfully",
            extra={
                "symptom_count": len(symptoms),
                "duration_ms": duration_ms
            }
        )
        
        return state
        
    except (json.JSONDecodeError, ValidationError, ValueError) as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_1_error = str(e)
        state.log_node_execution("parse_response", "error", duration_ms, str(e))
        logger.error(f"❌ Response parsing failed: {e}")
        raise


async def log_execution(state: AgentState) -> AgentState:
    """
    Node 5: Log execution details
    
    Logs to:
    - Application logger (JSON structured)
    - Audit log (compliance)
    - LangFuse (optional, for UI debugging)
    
    Returns:
        Updated state (unchanged, logging is side effect)
    """
    start_time = time.time()
    try:
        # Get execution summary
        summary = state.get_execution_summary()
        
        # Log to structured logger
        logger.info(
            "Pipeline execution completed",
            extra={
                "trace_id": state.trace_id,
                "patient_id": state.patient_info.patient_id,
                "execution_summary": summary,
                "total_duration_ms": summary.get("total_duration_ms")
            }
        )
        
        # Log to audit
        logger.info(
            "Audit log entry",
            extra={
                "audit_type": "patient_analysis",
                "trace_id": state.trace_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        )
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("log_execution", "success", duration_ms)
        
        return state
        
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("log_execution", "error", duration_ms, str(e))
        logger.error(f"❌ Logging failed: {e}")
        raise


# ===== STAGE 2 NODES =====

async def confirm_symptoms(state: AgentState) -> AgentState:
    """
    Node: Validate confirmed symptoms for Stage 2
    
    Validates:
    - confirmed_symptoms list not empty
    - Each symptom matches format
    - confirmed_by is valid (doctor/patient)
    
    Returns:
        Updated state with validated symptoms
        
    Raises:
        ValueError: If validation fails
    """
    start_time = time.time()
    try:
        # Validate confirmed_symptoms
        if not state.confirmed_symptoms or len(state.confirmed_symptoms) == 0:
            raise ValueError("Confirmed symptoms list is empty")
        
        if not isinstance(state.confirmed_symptoms, list):
            raise ValueError("Confirmed symptoms must be a list")
        
        # Validate each symptom
        for symptom in state.confirmed_symptoms:
            if not isinstance(symptom, str) or len(symptom.strip()) == 0:
                raise ValueError(f"Invalid symptom format: {symptom}")
        
        # Validate confirmed_by
        if state.confirmed_by not in ["doctor", "patient"]:
            raise ValueError(f"Invalid confirmed_by value: {state.confirmed_by}")
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("confirm_symptoms", "success", duration_ms)
        
        logger.info(
            f"✅ Symptoms confirmed",
            extra={
                "symptom_count": len(state.confirmed_symptoms),
                "confirmed_by": state.confirmed_by
            }
        )
        
        return state
        
    except ValueError as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_2_error = str(e)
        state.log_node_execution("confirm_symptoms", "error", duration_ms, str(e))
        logger.error(f"❌ Symptom confirmation failed: {e}")
        raise


async def build_diagnosis_prompt(state: AgentState) -> AgentState:
    """
    Node: Build LLM prompt for Stage 2 (diagnosis)
    
    Creates context with:
    - Patient baseline (from Stage 1)
    - Confirmed symptoms
    - Medical history
    - Previous analysis
    
    Returns:
        Updated state with diagnosis prompt stored
    """
    start_time = time.time()
    try:
        # Build diagnosis context
        diagnosis_context = {
            "age": state.patient_info.age_years,
            "sex": state.patient_info.sex,
            "vitals": {
                "temperature": state.vitals.temperature_celsius,
                "heart_rate": state.vitals.heart_rate_bpm,
                "bp": f"{state.vitals.blood_pressure_systolic}/{state.vitals.blood_pressure_diastolic}",
                "oxygen_saturation": state.vitals.oxygen_saturation_percent
            },
            "medical_history": state.medical_history,
            "allergies": state.known_allergies,
            "confirmed_symptoms": state.confirmed_symptoms,
            "confirmed_by": state.confirmed_by,
            "stage_1_findings": state.stage_1_response.suggested_symptoms if state.stage_1_response else []
        }
        
        # Get diagnosis prompts
        system_prompt, user_prompt = get_stage_2_prompt(diagnosis_context)
        
        # Store in state
        state.stage_2_system_prompt = system_prompt
        state.stage_2_user_prompt = user_prompt
        state.stage_2_context = json.dumps(diagnosis_context)
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("build_diagnosis_prompt", "success", duration_ms)
        
        logger.debug(
            f"📝 Diagnosis prompt built",
            extra={
                "context_size": len(state.stage_2_context),
                "symptom_count": len(state.confirmed_symptoms)
            }
        )
        
        return state
        
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_2_error = str(e)
        state.log_node_execution("build_diagnosis_prompt", "error", duration_ms, str(e))
        logger.error(f"❌ Diagnosis prompt building failed: {e}")
        raise


async def parse_diagnoses(state: AgentState) -> AgentState:
    """
    Node: Parse LLM diagnosis response into structured format
    
    Process:
    1. Parse JSON from LLM response
    2. Validate structure
    3. Map to Diagnosis objects
    4. Create Stage2Response
    
    Returns:
        Updated state with parsed diagnoses
    """
    start_time = time.time()
    try:
        # Parse JSON
        try:
            response_data = json.loads(state.stage_2_raw_response)
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM response is not valid JSON: {e}")
        
        # Validate required fields
        if "differential_diagnoses" not in response_data:
            raise ValueError("LLM response missing 'differential_diagnoses' field")
        
        if not isinstance(response_data["differential_diagnoses"], list):
            raise ValueError("'differential_diagnoses' must be a list")
        
        if len(response_data["differential_diagnoses"]) == 0:
            raise ValueError("'differential_diagnoses' list is empty")
        
        # Map to Pydantic models
        diagnoses = []
        for diagnosis_data in response_data["differential_diagnoses"]:
            try:
                diagnosis = Diagnosis(**diagnosis_data)
                diagnoses.append(diagnosis)
            except ValidationError as e:
                raise ValueError(f"Invalid diagnosis object: {e}")
        
        # Create Stage2Response
        state.stage_2_response = Stage2Response(
            patient_id=state.patient_info.patient_id,
            differential_diagnoses=diagnoses,
            clinical_priority=response_data.get("clinical_priority", "moderate"),
            next_steps=response_data.get("next_steps", ""),
            timestamp=datetime.utcnow().isoformat(),
            model_used=get_settings().llm.model_name,
            trace_id=state.trace_id
        )
        
        duration_ms = (time.time() - start_time) * 1000
        state.log_node_execution("parse_diagnoses", "success", duration_ms)
        
        logger.info(
            f"✅ Diagnoses parsed successfully",
            extra={
                "diagnosis_count": len(diagnoses),
                "clinical_priority": response_data.get("clinical_priority", "moderate")
            }
        )
        
        return state
        
    except (json.JSONDecodeError, ValidationError, ValueError) as e:
        duration_ms = (time.time() - start_time) * 1000
        state.stage_2_error = str(e)
        state.log_node_execution("parse_diagnoses", "error", duration_ms, str(e))
        logger.error(f"❌ Diagnosis parsing failed: {e}")
        raise