# LangGraph definition & execution

"""
LangGraph workflow orchestration for Medical AI Agent System.

Defines:
- Stage 1 pipeline (symptom suggestion)
- Stage 2 pipeline (diagnosis suggestion)
- Error handling and conditional routing
- Execution functions
"""

import logging
from typing import Any, Dict

from langgraph.graph import StateGraph, START, END

from src.models.state import AgentState
from src.pipeline.nodes import (
    validate_input,
    build_prompt,
    invoke_llm,
    parse_response,
    log_execution,
    confirm_symptoms,
    build_diagnosis_prompt,
    parse_diagnoses,
)
from src.config.settings import get_settings

logger = logging.getLogger("medical_ai_agent.pipeline")

# ============================================
# STAGE 1 PIPELINE (Symptom Suggestion)
# ============================================

def build_stage_1_graph() -> StateGraph:
    """
    Build Stage 1 (Symptom Suggestion) workflow.
    
    Flow:
    1. validate_input - Check data validity
    2. build_prompt - Prepare LLM context
    3. invoke_llm - Call LLM with prompts
    4. parse_response - Parse and validate LLM output
    5. log_execution - Log execution details
    
    Returns:
        StateGraph: Compiled workflow
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("build_prompt", build_prompt)
    workflow.add_node("invoke_llm", invoke_llm)
    workflow.add_node("parse_response", parse_response)
    workflow.add_node("log_execution", log_execution)
    
    # Define edges (linear flow)
    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "build_prompt")
    workflow.add_edge("build_prompt", "invoke_llm")
    workflow.add_edge("invoke_llm", "parse_response")
    workflow.add_edge("parse_response", "log_execution")
    workflow.add_edge("log_execution", END)
    
    return workflow.compile()


def build_stage_2_graph() -> StateGraph:
    """
    Build Stage 2 (Diagnosis Suggestion) workflow.
    
    Flow:
    1. validate_input - Check data validity
    2. confirm_symptoms - Validate confirmed symptoms
    3. build_diagnosis_prompt - Prepare diagnosis context
    4. invoke_llm - Call LLM for diagnosis
    5. parse_diagnoses - Parse and validate diagnoses
    6. log_execution - Log execution details
    
    Returns:
        StateGraph: Compiled workflow
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("confirm_symptoms", confirm_symptoms)
    workflow.add_node("build_diagnosis_prompt", build_diagnosis_prompt)
    workflow.add_node("invoke_llm", invoke_llm)
    workflow.add_node("parse_diagnoses", parse_diagnoses)
    workflow.add_node("log_execution", log_execution)
    
    # Define edges (linear flow)
    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "confirm_symptoms")
    workflow.add_edge("confirm_symptoms", "build_diagnosis_prompt")
    workflow.add_edge("build_diagnosis_prompt", "invoke_llm")
    workflow.add_edge("invoke_llm", "parse_diagnoses")
    workflow.add_edge("parse_diagnoses", "log_execution")
    workflow.add_edge("log_execution", END)
    
    return workflow.compile()


# ============================================
# UNIFIED GRAPH (Stage 1 + Stage 2)
# ============================================

def build_graph() -> StateGraph:
    """
    Build complete unified workflow (Stage 1 + Stage 2).
    
    Flow:
    Stage 1:
    1. validate_input
    2. build_prompt
    3. invoke_llm
    4. parse_response
    
    Stage 2 (if enabled):
    5. confirm_symptoms
    6. build_diagnosis_prompt
    7. invoke_llm (reused)
    8. parse_diagnoses
    
    End: log_execution
    
    Returns:
        StateGraph: Compiled unified workflow
    """
    workflow = StateGraph(AgentState)
    
    # ===== STAGE 1 NODES =====
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("build_prompt", build_prompt)
    workflow.add_node("invoke_llm", invoke_llm)
    workflow.add_node("parse_response", parse_response)
    
    # ===== STAGE 2 NODES =====
    workflow.add_node("confirm_symptoms", confirm_symptoms)
    workflow.add_node("build_diagnosis_prompt", build_diagnosis_prompt)
    workflow.add_node("parse_diagnoses", parse_diagnoses)
    
    # ===== FINAL NODE =====
    workflow.add_node("log_execution", log_execution)
    
    # ===== STAGE 1 EDGES =====
    workflow.add_edge(START, "validate_input")
    workflow.add_edge("validate_input", "build_prompt")
    workflow.add_edge("build_prompt", "invoke_llm")
    workflow.add_edge("invoke_llm", "parse_response")
    
    # ===== CONDITIONAL ROUTING =====
    # If stage_2_enabled, go to Stage 2, else go to log
    workflow.add_conditional_edges(
        "parse_response",
        lambda state: "confirm_symptoms" if state.stage_2_enabled else "log_execution",
        {
            "confirm_symptoms": "confirm_symptoms",
            "log_execution": "log_execution"
        }
    )
    
    # ===== STAGE 2 EDGES =====
    workflow.add_edge("confirm_symptoms", "build_diagnosis_prompt")
    workflow.add_edge("build_diagnosis_prompt", "invoke_llm")
    workflow.add_edge("invoke_llm", "parse_diagnoses")
    workflow.add_edge("parse_diagnoses", "log_execution")
    
    # ===== FINAL EDGE =====
    workflow.add_edge("log_execution", END)
    
    return workflow.compile()


# ============================================
# EXECUTION FUNCTIONS
# ============================================

async def execute_stage_1(state: AgentState) -> AgentState:
    """
    Execute Stage 1 pipeline (Symptom Suggestion).
    
    Args:
        state: AgentState with patient input
        
    Returns:
        AgentState: Updated with stage_1_response
        
    Raises:
        ValueError: If any node fails
    """
    try:
        graph = build_stage_1_graph()
        
        logger.info(
            "Executing Stage 1 pipeline",
            extra={
                "trace_id": state.trace_id,
                "patient_id": state.patient_info.patient_id
            }
        )
        
        # Execute graph
        result = await graph.ainvoke(state, config={"run_name": f"stage_1_{state.trace_id}"})
        
        logger.info(
            "Stage 1 pipeline completed successfully",
            extra={
                "trace_id": state.trace_id,
                "symptom_count": len(result.stage_1_response.suggested_symptoms) if result.stage_1_response else 0
            }
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Stage 1 pipeline failed: {e}",
            extra={"trace_id": state.trace_id},
            exc_info=True
        )
        raise


async def execute_stage_2(state: AgentState) -> AgentState:
    """
    Execute Stage 2 pipeline (Diagnosis Suggestion).
    
    Requires:
    - stage_1_response completed
    - confirmed_symptoms populated
    
    Args:
        state: AgentState with Stage 1 results and confirmed symptoms
        
    Returns:
        AgentState: Updated with stage_2_response
        
    Raises:
        ValueError: If Stage 1 not completed or any node fails
    """
    try:
        if not state.stage_1_response:
            raise ValueError("Stage 1 response not found. Run Stage 1 first.")
        
        if not state.confirmed_symptoms:
            raise ValueError("Confirmed symptoms not provided for Stage 2.")
        
        graph = build_stage_2_graph()
        
        logger.info(
            "Executing Stage 2 pipeline",
            extra={
                "trace_id": state.trace_id,
                "patient_id": state.patient_info.patient_id,
                "symptom_count": len(state.confirmed_symptoms)
            }
        )
        
        # Execute graph
        result = await graph.ainvoke(state, config={"run_name": f"stage_2_{state.trace_id}"})
        
        logger.info(
            "Stage 2 pipeline completed successfully",
            extra={
                "trace_id": state.trace_id,
                "diagnosis_count": len(result.stage_2_response.differential_diagnoses) if result.stage_2_response else 0
            }
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Stage 2 pipeline failed: {e}",
            extra={"trace_id": state.trace_id},
            exc_info=True
        )
        raise


async def execute_unified(state: AgentState) -> AgentState:
    """
    Execute complete unified pipeline (Stage 1 -> Stage 2 if enabled).
    
    Args:
        state: AgentState with patient input
        
    Returns:
        AgentState: Updated with both responses (if applicable)
        
    Raises:
        ValueError: If any node fails
    """
    try:
        graph = build_graph()
        
        logger.info(
            "Executing unified pipeline",
            extra={
                "trace_id": state.trace_id,
                "patient_id": state.patient_info.patient_id,
                "stage_2_enabled": state.stage_2_enabled
            }
        )
        
        # Execute graph
        result = await graph.ainvoke(state, config={"run_name": f"unified_{state.trace_id}"})
        
        logger.info(
            "Unified pipeline completed successfully",
            extra={
                "trace_id": state.trace_id,
                "stage_1_complete": result.stage_1_response is not None,
                "stage_2_complete": result.stage_2_response is not None
            }
        )
        
        return result
        
    except Exception as e:
        logger.error(
            f"Unified pipeline failed: {e}",
            extra={"trace_id": state.trace_id},
            exc_info=True
        )
        raise