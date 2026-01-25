# Pydantic models (input/output validation)

"""
Pydantic v2 data models for the Medical AI Agent System.

Provides validation for:
- Patient input data (demographics, vitals, history)
- Stage 1 and Stage 2 responses
- Error responses
- Health check responses

All models use Pydantic v2 with strict validation.
"""

from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class PatientBasicInfo(BaseModel):
    """Patient demographics and basic information."""
    
    patient_id: str = Field(
        min_length=1,
        max_length=50,
        description="Unique patient identifier"
    )
    age_years: int = Field(
        ge=0,
        le=150,
        description="Patient age in years"
    )
    sex: str = Field(
        pattern="^(M|F|Other)$",
        description="Biological sex: M, F, or Other"
    )
    occupation: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Patient occupation for context"
    )
    location: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Geographic location for endemic disease context"
    )
    
    class Config:
        """Pydantic config for PatientBasicInfo."""
        json_schema_extra = {
            "example": {
                "patient_id": "P001",
                "age_years": 45,
                "sex": "M",
                "occupation": "Engineer",
                "location": "Delhi, India"
            }
        }


class VitalSigns(BaseModel):
    """Patient vital signs and measurements."""
    
    temperature_celsius: float = Field(
        ge=35.0,
        le=45.0,
        description="Body temperature in Celsius"
    )
    heart_rate_bpm: int = Field(
        ge=30,
        le=200,
        description="Heart rate in beats per minute"
    )
    blood_pressure_systolic: int = Field(
        ge=50,
        le=250,
        description="Systolic blood pressure in mmHg"
    )
    blood_pressure_diastolic: int = Field(
        ge=30,
        le=150,
        description="Diastolic blood pressure in mmHg"
    )
    respiratory_rate_bpm: int = Field(
        ge=8,
        le=60,
        description="Respiratory rate in breaths per minute"
    )
    oxygen_saturation_percent: float = Field(
        ge=50.0,
        le=100.0,
        description="Oxygen saturation as percentage"
    )
    weight_kg: Optional[float] = Field(
        default=None,
        ge=0.1,
        le=500.0,
        description="Body weight in kilograms"
    )
    height_cm: Optional[float] = Field(
        default=None,
        ge=50.0,
        le=300.0,
        description="Height in centimeters"
    )
    
    @field_validator("blood_pressure_systolic", "blood_pressure_diastolic")
    @classmethod
    def validate_blood_pressure(cls, v):
        """Validate blood pressure values."""
        return v
    
    class Config:
        """Pydantic config for VitalSigns."""
        json_schema_extra = {
            "example": {
                "temperature_celsius": 38.5,
                "heart_rate_bpm": 88,
                "blood_pressure_systolic": 125,
                "blood_pressure_diastolic": 82,
                "respiratory_rate_bpm": 18,
                "oxygen_saturation_percent": 96.0,
                "weight_kg": 70.0,
                "height_cm": 175.0
            }
        }


class PatientInputStage1(BaseModel):
    """Input data for Stage 1: Symptom Suggestion."""
    
    patient_info: PatientBasicInfo = Field(
        description="Patient demographics"
    )
    vitals: VitalSigns = Field(
        description="Patient vital signs"
    )
    medical_history: str = Field(
        min_length=1,
        max_length=1000,
        description="Medical history and current conditions"
    )
    known_allergies: str = Field(
        default="None",
        max_length=500,
        description="Known drug and food allergies"
    )
    additional_context: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Additional clinical context"
    )
    
    class Config:
        """Pydantic config for PatientInputStage1."""
        json_schema_extra = {
            "example": {
                "patient_info": {
                    "patient_id": "P001",
                    "age_years": 45,
                    "sex": "M",
                    "occupation": "Engineer",
                    "location": "Delhi, India"
                },
                "vitals": {
                    "temperature_celsius": 38.5,
                    "heart_rate_bpm": 88,
                    "blood_pressure_systolic": 125,
                    "blood_pressure_diastolic": 82,
                    "respiratory_rate_bpm": 18,
                    "oxygen_saturation_percent": 96.0,
                    "weight_kg": 70.0,
                    "height_cm": 175.0
                },
                "medical_history": "Hypertension (controlled), Type 2 Diabetes",
                "known_allergies": "Penicillin",
                "additional_context": "Recent fever, recent travel to endemic area"
            }
        }


class Symptom(BaseModel):
    """A suggested symptom with confidence and reasoning."""
    
    symptom: str = Field(
        min_length=1,
        max_length=100,
        description="Name of the symptom"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0)"
    )
    reasoning: str = Field(
        min_length=1,
        max_length=500,
        description="Clinical reasoning for the symptom suggestion"
    )
    related_condition: Optional[str] = Field(
        default=None,
        max_length=300,
        description="Related conditions or differential considerations"
    )
    
    class Config:
        """Pydantic config for Symptom."""
        json_schema_extra = {
            "example": {
                "symptom": "Fever",
                "confidence": 0.95,
                "reasoning": "Patient temperature elevated to 38.5 degrees Celsius with associated tachycardia",
                "related_condition": "Viral infection, Malaria, Dengue, Typhoid"
            }
        }


class Stage1Response(BaseModel):
    """Response from Stage 1: Symptom Suggestion."""
    
    patient_id: str = Field(
        description="Patient identifier"
    )
    suggested_symptoms: List[Symptom] = Field(
        min_items=1,
        max_items=10,
        description="List of suggested symptoms"
    )
    clinical_notes: str = Field(
        description="Overall clinical assessment and observations"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response generation timestamp"
    )
    model_used: str = Field(
        description="LLM model used for generation"
    )
    trace_id: str = Field(
        description="Unique request identifier for tracing"
    )
    
    class Config:
        """Pydantic config for Stage1Response."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class PatientInputStage2(BaseModel):
    """Input data for Stage 2: Diagnosis Suggestion."""
    
    patient_info: PatientBasicInfo = Field(
        description="Patient demographics"
    )
    vitals: VitalSigns = Field(
        description="Patient vital signs"
    )
    medical_history: str = Field(
        min_length=1,
        max_length=1000,
        description="Medical history and current conditions"
    )
    known_allergies: str = Field(
        default="None",
        max_length=500,
        description="Known drug and food allergies"
    )
    confirmed_symptoms: List[str] = Field(
        min_items=1,
        max_items=20,
        description="Symptoms confirmed by doctor or patient"
    )
    confirmed_by: str = Field(
        pattern="^(doctor|patient)$",
        description="Who confirmed the symptoms: doctor or patient"
    )
    additional_context: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Additional clinical context"
    )
    
    class Config:
        """Pydantic config for PatientInputStage2."""
        json_schema_extra = {
            "example": {
                "patient_info": {
                    "patient_id": "P001",
                    "age_years": 45,
                    "sex": "M"
                },
                "vitals": {
                    "temperature_celsius": 38.5,
                    "heart_rate_bpm": 88,
                    "blood_pressure_systolic": 125,
                    "blood_pressure_diastolic": 82,
                    "respiratory_rate_bpm": 18,
                    "oxygen_saturation_percent": 96.0
                },
                "medical_history": "Hypertension, Type 2 Diabetes",
                "known_allergies": "Penicillin",
                "confirmed_symptoms": ["Fever", "Chills", "Body aches", "Malaise"],
                "confirmed_by": "doctor",
                "additional_context": "Recent travel to endemic region"
            }
        }


class Diagnosis(BaseModel):
    """A differential diagnosis with clinical details."""
    
    diagnosis: str = Field(
        min_length=1,
        max_length=200,
        description="Name of the diagnosis"
    )
    icd_10_code: Optional[str] = Field(
        default=None,
        pattern="^[A-Z][0-9]{2}(\.[0-9]{1,2})?$",
        description="ICD-10 code for the diagnosis"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0)"
    )
    reasoning: str = Field(
        min_length=1,
        max_length=500,
        description="Clinical reasoning for the diagnosis"
    )
    supporting_features: List[str] = Field(
        description="Clinical features supporting this diagnosis"
    )
    contradicting_features: List[str] = Field(
        default_factory=list,
        description="Features that argue against this diagnosis"
    )
    investigations_needed: List[str] = Field(
        min_items=1,
        description="Investigations recommended to confirm diagnosis"
    )
    red_flags: List[str] = Field(
        default_factory=list,
        description="Red flags indicating urgency or severity"
    )
    treatment_category: str = Field(
        description="Category of treatment: supportive, antimicrobial, antiparasitic, etc."
    )
    
    class Config:
        """Pydantic config for Diagnosis."""
        json_schema_extra = {
            "example": {
                "diagnosis": "Malaria (P. Falciparum)",
                "icd_10_code": "B51.9",
                "confidence": 0.88,
                "reasoning": "High fever pattern with chills in endemic region traveler",
                "supporting_features": ["Fever", "Chills", "Malaise", "Headache"],
                "contradicting_features": [],
                "investigations_needed": ["Thick blood smear", "RDT", "Complete blood count"],
                "red_flags": ["Temperature >39 C", "Persistent >3 days"],
                "treatment_category": "anti-parasitic"
            }
        }


class Stage2Response(BaseModel):
    """Response from Stage 2: Diagnosis Suggestion."""
    
    patient_id: str = Field(
        description="Patient identifier"
    )
    differential_diagnoses: List[Diagnosis] = Field(
        min_items=1,
        max_items=5,
        description="List of differential diagnoses"
    )
    clinical_priority: str = Field(
        pattern="^(low|moderate|high|urgent)$",
        description="Clinical priority level"
    )
    next_steps: str = Field(
        description="Recommended next clinical steps"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response generation timestamp"
    )
    model_used: str = Field(
        description="LLM model used for generation"
    )
    trace_id: str = Field(
        description="Unique request identifier for tracing"
    )
    
    class Config:
        """Pydantic config for Stage2Response."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class ErrorResponse(BaseModel):
    """Error response model."""
    
    error: str = Field(
        description="Error type"
    )
    detail: str = Field(
        description="Detailed error message"
    )
    type: Optional[str] = Field(
        default=None,
        description="Error category"
    )


class HealthCheckResponse(BaseModel):
    """Health check response model."""
    
    status: str = Field(
        pattern="^(healthy|unhealthy)$",
        description="Health status"
    )
    version: str = Field(
        description="API version"
    )
    environment: str = Field(
        description="Environment name"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Check timestamp"
    )
    components: dict = Field(
        description="Status of individual components"
    )
    llm_provider: Optional[str] = Field(
        default=None,
        description="LLM provider in use"
    )
    llm_model: Optional[str] = Field(
        default=None,
        description="LLM model in use"
    )