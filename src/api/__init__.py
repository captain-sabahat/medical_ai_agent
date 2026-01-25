# src/api/__init__.py
"""
API module for Medical AI Agent System.

This module provides HTTP endpoints for:
- Stage 1: Symptom suggestion
- Stage 2: Diagnosis suggestion
- Health checks
"""

from .main import app
from .routes import router

__all__ = ["app", "router"]
__version__ = "0.1.0"