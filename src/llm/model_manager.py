# src/llm/model_manager.py
"""
LLM Model Manager for Google Gemini API

Handles:
- Gemini API client initialization
- Prompt invocation with retry logic
- Response parsing and validation
- Error handling and logging
"""

import os
import json
import asyncio
import logging
from typing import Optional

from google import genai
from google.genai import types
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src.config.settings import get_settings

logger = logging.getLogger("medical_ai_agent.llm")


class GeminiModelManager:
    """Manages Gemini API interactions with retry logic"""

    def __init__(self):
        """Initialize Gemini client with API key from environment"""
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")

        # Initialize Gemini client
        genai.configure(api_key=self.api_key)
        self.client = genai.Client()

        # Load settings
        self.settings = get_settings()
        self.model_name = self.settings.gemini_model
        self.temperature = self.settings.gemini_temperature
        self.max_output_tokens = self.settings.gemini_max_output_tokens
        self.max_retries = self.settings.gemini_max_retries

        logger.info(
            f"✓ Gemini client initialized",
            extra={
                "model": self.model_name,
                "temperature": self.temperature,
                "max_tokens": self.max_output_tokens,
            },
        )

    @retry(
        retry=retry_if_exception_type((Exception,)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Invoke Gemini API with system and user prompts

        Args:
            system_prompt: System role/instructions
            user_prompt: User query/context

        Returns:
            Model response text

        Raises:
            Exception: On API error (retried automatically)
        """
        try:
            # Combine prompts for Gemini (no separate system message)
            combined_prompt = f"{system_prompt}\n\n{user_prompt}"

            # Call Gemini API
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=combined_prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                ),
            )

            # Extract text response
            if response.text:
                logger.debug(
                    f"✓ Gemini response received",
                    extra={
                        "model": self.model_name,
                        "response_length": len(response.text),
                    },
                )
                return response.text
            else:
                raise ValueError("Gemini returned empty response")

        except Exception as e:
            logger.error(
                f"❌ Gemini API error: {e}",
                extra={"model": self.model_name, "error": str(e)},
            )
            raise

    async def invoke_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: Optional[int] = None,
    ) -> str:
        """
        Async wrapper for invoke with custom retry count

        Args:
            system_prompt: System instructions
            user_prompt: User query
            max_retries: Override max retries (optional)

        Returns:
            Model response text
        """
        retries = max_retries or self.max_retries

        # Retry loop with exponential backoff
        for attempt in range(1, retries + 1):
            try:
                return self.invoke(system_prompt, user_prompt)
            except Exception as e:
                if attempt == retries:
                    logger.error(
                        f"❌ Max retries ({retries}) reached",
                        extra={
                            "model": self.model_name,
                            "error": str(e),
                            "attempt": attempt,
                        },
                    )
                    raise
                logger.warning(
                    f"⚠️ Retry attempt {attempt}/{retries}",
                    extra={"error": str(e)},
                )
                await asyncio.sleep(2 ** attempt)  # Exponential backoff


# Global instance
_model_manager = None


def get_model_manager() -> GeminiModelManager:
    """Get or create global model manager instance (singleton)"""
    global _model_manager
    if _model_manager is None:
        _model_manager = GeminiModelManager()
    return _model_manager


def reset_model_manager():
    """Reset model manager instance (for testing)"""
    global _model_manager
    _model_manager = None
