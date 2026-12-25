"""Configuration and provider presets for the PDF RAG chatbot."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderPreset:
    """Default models and environment variable name for a model provider."""

    label: str
    chat_model: str
    embedding_model: str
    env_var: str


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        label="OpenAI",
        chat_model="gpt-4o-mini",
        embedding_model="text-embedding-3-small",
        env_var="OPENAI_API_KEY",
    ),
    "gemini": ProviderPreset(
        label="Google Gemini",
        chat_model="gemini-3.5-flash-lite",
        embedding_model="gemini-embedding-001",
        env_var="GEMINI_API_KEY",
    ),
}

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_MAX_REWRITES = 1
