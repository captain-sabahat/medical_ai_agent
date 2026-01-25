# FastAPI app + health check

# src/api/main.py
"""
FastAPI application entry point.

This module initializes the FastAPI app with:
- CORS configuration
- Exception handlers
- Route registration
- Middleware setup
"""

from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.config.settings import get_settings
from src.observability.logging import setup_logging, get_logger
from .routes import router

# Setup logging
logger = get_logger(__name__)
settings = get_settings()


# Lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI app.
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("🚀 Medical AI Agent API starting", extra={"env": settings.env})
    
    yield
    
    # Shutdown
    logger.info("🛑 Medical AI Agent API shutting down")


# Create FastAPI app
app = FastAPI(
    title="Medical AI Agent System",
    description="Production-ready AI agent for medical diagnosis support",
    version="0.1.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins if settings.api.cors_origins else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle ValueError with proper response."""
    logger.warning(
        "Validation error",
        extra={"error": str(exc), "path": request.url.path}
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "error": "Validation Error",
            "detail": str(exc),
            "type": "validation_error"
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(
        "Unexpected error",
        extra={"error": str(exc), "path": request.url.path},
        exc_info=True
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred",
            "type": "server_error"
        },
    )


# Include routes
app.include_router(router, prefix="/api")


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Medical AI Agent System",
        "version": "0.1.0",
        "status": "🏥 Ready",
        "docs": "/api/docs",
        "endpoints": {
            "stage1": "POST /api/stage1",
            "stage2": "POST /api/stage2",
            "health": "GET /api/health"
        }
    }


# Health check endpoint
@app.get("/api/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        dict: Health status with component checks
    """
    try:
        from src.config.settings import get_settings
        from src.llm.model_manager import get_model_manager
        
        settings = get_settings()
        llm_manager = get_model_manager()
        
        return {
            "status": "healthy",
            "version": "0.1.0",
            "environment": settings.env,
            "components": {
                "api": "✅ running",
                "config": "✅ loaded",
                "llm": "✅ initialized" if llm_manager else "⚠️ warning",
                "logging": "✅ active"
            },
            "llm_provider": settings.llm.provider,
            "llm_model": settings.llm.model_name,
            "timestamp": __import__("datetime").datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error("Health check failed", extra={"error": str(e)}, exc_info=True)
        return {
            "status": "unhealthy",
            "error": str(e)
        }, 503


# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all HTTP requests."""
    import time
    
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    
    logger.info(
        "HTTP request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(process_time * 1000, 2)
        }
    )
    
    return response


if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting server", extra={
        "host": "0.0.0.0",
        "port": settings.api.port,
        "reload": settings.env == "development"
    })
    
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=settings.api.port,
        reload=settings.env == "development",
        log_level="info"
    )