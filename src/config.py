"""Application configuration via Pydantic Settings.

Loads API keys and runtime parameters from environment variables or a .env file.
All secrets are read lazily so the application starts even when some providers
are not configured -- those providers simply raise at call time.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Immutable application settings sourced from the environment.

    Attributes:
        openai_api_key: API key for the OpenAI embeddings endpoint.
        google_api_key: API key for the Google / Gemini embeddings endpoint.
        cohere_api_key: API key for the Cohere embeddings endpoint.
        batch_size: Number of texts to embed in a single API call.
        max_retries: Maximum retry attempts for transient HTTP errors.
        retry_base_delay: Base delay in seconds between retries (exponential backoff).
        request_timeout: HTTP request timeout in seconds.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
    )

    # --- Provider API keys (optional so local-only runs still work) ---
    openai_api_key: str = Field(default="", description="OpenAI API key")
    google_api_key: str = Field(default="", description="Google / Gemini API key")
    cohere_api_key: str = Field(default="", description="Cohere API key")

    # --- Runtime parameters ---
    batch_size: int = Field(default=64, ge=1, le=2048, description="Texts per API call")
    max_retries: int = Field(default=3, ge=0, le=10, description="Retry ceiling")
    retry_base_delay: float = Field(default=1.0, ge=0.1, description="Backoff base (s)")
    request_timeout: float = Field(default=30.0, ge=1.0, description="HTTP timeout (s)")


def get_settings() -> Settings:
    """Return a frozen ``Settings`` instance.

    Returns:
        Settings: Validated, immutable configuration object.

    Complexity:
        O(1) -- reads environment variables once.
    """
    return Settings()
