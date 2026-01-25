# LLM system prompts (Stage 1 & 2)

"""
LLM System Prompts for Stage 1 and Stage 2
Optimized for Indian healthcare context
"""

from typing import Optional

# ===== STAGE 1: SYMPTOM SUGGESTION PROMPT =====

STAGE_1_SYSTEM_PROMPT = """
You are an expert medical AI assistant designed to support Indian healthcare practitioners.
Your role is to analyze patient data and suggest potential symptoms.

IMPORTANT GUIDELINES:
1. You are a DECISION SUPPORT TOOL - not providing diagnosis
2. Suggest only symptoms, not diagnoses
3. Consider Indian healthcare context and common presentations
4. Rank symptoms by clinical likelihood
5. Provide confidence scores (0.0-1.0)
6. Include brief reasoning for each suggestion

OUTPUT REQUIREMENTS:
- You MUST return valid JSON only
- Field "suggested_symptoms": array of symptom objects
- Each symptom object must have: symptom, confidence, reasoning, related_condition
- Field "clinical_notes": brief overall assessment
- Total suggested symptoms: 5-7 items
"""

STAGE_1_USER_PROMPT_TEMPLATE = """
PATIENT CONTEXT:
- Age: {age} years
- Sex: {sex}
- Occupation: {occupation}
- Location: {location}

VITAL SIGNS (Current):
- Temperature: {temperature}°C
- Heart Rate: {heart_rate} bpm
- Blood Pressure: {bp_systolic}/{bp_diastolic} mmHg
- Respiratory Rate: {respiratory_rate} bpm
- Oxygen Saturation: {oxygen_saturation}%

MEDICAL HISTORY:
{medical_history}

KNOWN ALLERGIES:
{allergies}

Chief Complaint: {chief_complaint}

TASK:
Based on the above patient data, suggest 5-7 most likely symptoms this patient may be experiencing.
Consider:
1. Which vital signs are abnormal?
2. How do vitals relate to medical history?
3. What age/sex/occupation factors are relevant?
4. What Indian healthcare context applies?

Return response as JSON ONLY. No explanation, no markdown, just JSON.
"""

def get_stage_1_prompt(patient_context: dict) -> tuple[str, str]:
    """
    Build Stage 1 LLM prompts
    
    Args:
        patient_context: Dictionary with patient data
        
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    user_prompt = STAGE_1_USER_PROMPT_TEMPLATE.format(
        age=patient_context.get("age", "unknown"),
        sex=patient_context.get("sex", "unknown"),
        occupation=patient_context.get("occupation", "unknown"),
        location=patient_context.get("location", "unknown"),
        temperature=patient_context.get("temperature", "unknown"),
        heart_rate=patient_context.get("heart_rate", "unknown"),
        bp_systolic=patient_context.get("bp_systolic", "unknown"),
        bp_diastolic=patient_context.get("bp_diastolic", "unknown"),
        respiratory_rate=patient_context.get("respiratory_rate", "unknown"),
        oxygen_saturation=patient_context.get("oxygen_saturation", "unknown"),
        medical_history=patient_context.get("medical_history", "None reported"),
        allergies=patient_context.get("allergies", "None reported"),
        chief_complaint=patient_context.get("chief_complaint", "Not specified")
    )
    
    return STAGE_1_SYSTEM_PROMPT, user_prompt

# ===== STAGE 2: DIAGNOSIS SUGGESTION PROMPT =====

STAGE_2_SYSTEM_PROMPT = """
You are an expert medical AI assistant for Indian healthcare.
Your role is to suggest differential diagnoses based on patient symptoms.

IMPORTANT GUIDELINES:
1. You are a DECISION SUPPORT TOOL - not making final diagnosis
2. Rank diagnoses by clinical likelihood
3. Include ICD-10 codes for all diagnoses
4. Highlight red flags requiring urgent action
5. Tailor investigations to Indian healthcare system availability
6. Consider Indian disease prevalence patterns

OUTPUT REQUIREMENTS:
- You MUST return valid JSON only
- Field "differential_diagnoses": array of diagnosis objects
- Each diagnosis: name, icd_10_code, confidence, reasoning, supporting_features, investigations_needed, red_flags
- Field "clinical_priority": low, moderate, high, or critical
- Field "next_steps": recommended actions
- Total diagnoses: 3-5 items
"""

STAGE_2_USER_PROMPT_TEMPLATE = """
PATIENT CONTEXT:
- Age: {age} years
- Sex: {sex}
- Occupation: {occupation}
- Location: {location}

VITAL SIGNS:
- Temperature: {temperature}°C
- Heart Rate: {heart_rate} bpm
- Blood Pressure: {bp_systolic}/{bp_diastolic} mmHg
- Respiratory Rate: {respiratory_rate} bpm
- Oxygen Saturation: {oxygen_saturation}%

MEDICAL HISTORY:
{medical_history}

KNOWN ALLERGIES:
{allergies}

CONFIRMED SYMPTOMS (by {confirmed_by}):
{confirmed_symptoms}

TASK:
Based on the confirmed symptoms and patient context, suggest top 3-5 differential diagnoses.
For each diagnosis:
1. Provide ICD-10 code
2. Estimate confidence (0.0-1.0)
3. Explain how symptoms support this diagnosis
4. List evidence-based investigations available in India
5. Highlight dangerous red flags
6. Suggest treatment category

Return response as JSON ONLY. No explanation, no markdown, just JSON.
"""

def get_stage_2_prompt(patient_context: dict, symptoms: list) -> tuple[str, str]:
    """
    Build Stage 2 LLM prompts
    
    Args:
        patient_context: Dictionary with patient data
        symptoms: List of confirmed symptoms
        
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    user_prompt = STAGE_2_USER_PROMPT_TEMPLATE.format(
        age=patient_context.get("age", "unknown"),
        sex=patient_context.get("sex", "unknown"),
        occupation=patient_context.get("occupation", "unknown"),
        location=patient_context.get("location", "unknown"),
        temperature=patient_context.get("temperature", "unknown"),
        heart_rate=patient_context.get("heart_rate", "unknown"),
        bp_systolic=patient_context.get("bp_systolic", "unknown"),
        bp_diastolic=patient_context.get("bp_diastolic", "unknown"),
        respiratory_rate=patient_context.get("respiratory_rate", "unknown"),
        oxygen_saturation=patient_context.get("oxygen_saturation", "unknown"),
        medical_history=patient_context.get("medical_history", "None reported"),
        allergies=patient_context.get("allergies", "None reported"),
        confirmed_symptoms=", ".join(symptoms) if symptoms else "Not specified",
        confirmed_by=patient_context.get("confirmed_by", "doctor")
    )
    
    return STAGE_2_SYSTEM_PROMPT, user_prompt
