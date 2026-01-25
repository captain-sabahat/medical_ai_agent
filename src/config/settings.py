# Pydantic Settings (6+ environment configs)

"""
Configuration management using Pydantic v2
Loads from .env file at startup
Provides singleton pattern for global access
"""

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Optional
import os

class LLMSettings(BaseModel):
    """LLM Provider Configuration"""
    provider: str = Field(
        default="openai",
        description="LLM provider: openai, anthropic, ollama"
    )
    api_key: str = Field(
        default="",
        description="API key for LLM provider"
    )
    model_name: str = Field(
        default="gpt-4-turbo",
        description="Model identifier"
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Sampling temperature"
    )
    max_tokens: int = Field(
        default=2000,
        ge=100,
        le=4000,
        description="Maximum tokens in response"
    )
    timeout_seconds: int = Field(
        default=30,
        ge=10,
        le=120,
        description="API call timeout"
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum retry attempts"
    )

class ObservabilitySettings(BaseModel):
    """Logging and Monitoring Configuration"""
    log_level: str = Field(
        default="INFO",
        description="Logging level: DEBUG, INFO, WARNING, ERROR"
    )
    json_logs: bool = Field(
        default=True,
        description="Format logs as JSON"
    )
    langfuse_enabled: bool = Field(
        default=True,
        description="Enable LangFuse tracing"
    )
    langfuse_public_key: Optional[str] = Field(
        default=None,
        description="LangFuse public key"
    )
    langfuse_secret_key: Optional[str] = Field(
        default=None,
        description="LangFuse secret key"
    )

class ApiSettings(BaseModel):
    cors_origins: list[str] = Field(default_factory=list, description="Allowed CORS origins")
    cors_credentials: bool = True
    cors_methods: list[str] = Field(default_factory=lambda: ["*"])
    cors_headers: list[str] = Field(default_factory=lambda: ["*"])

class Settings(BaseSettings):
    """Master Settings Container"""
    env: str = Field(default="development")
    debug: bool = Field(default=False)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    api: ApiSettings = Field(default_factory=ApiSettings) 
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        nested_delimiter = "__"  # LLM__PROVIDER for nested fields

# Global settings instance
_settings: Optional[Settings] = None

def get_settings() -> Settings:
    """
    Get singleton settings instance
    Lazy loads on first call
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings

def reload_settings() -> Settings:
    """Reload settings from environment (for testing)"""
    global _settings
    _settings = Settings()
    return _settings
