"""Factory helpers for OpenAI and Google Gemini chat/embedding clients."""

import os
from typing import Tuple

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from src.config import PROVIDER_PRESETS


def resolve_api_key(provider: str, explicit_key: str | None = None) -> str:
    """Return an explicit API key or read it from the provider's environment variable."""
    key = (explicit_key or "").strip()
    if key:
        return key

    preset = PROVIDER_PRESETS.get(provider)
    if not preset:
        raise ValueError(f"Unsupported provider: {provider}")

    env_val = os.getenv(preset.env_var, "").strip()
    if not env_val and provider == "gemini":
        env_val = os.getenv("GOOGLE_API_KEY", "").strip()

    if not env_val:
        raise ValueError(f"Missing API key for {preset.label}. Set {preset.env_var} or enter it in the UI.")
    return env_val


def build_clients(
    provider: str,
    api_key: str | None = None,
    chat_model: str | None = None,
    embedding_model: str | None = None,
) -> Tuple[BaseChatModel, Embeddings]:
    """Instantiate the chat model and embedding model for OpenAI or Gemini."""
    normalized = provider.lower().strip()
    if normalized not in PROVIDER_PRESETS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose 'openai' or 'gemini'.")

    preset = PROVIDER_PRESETS[normalized]
    resolved_key = resolve_api_key(normalized, api_key)
    selected_chat = (chat_model or preset.chat_model).strip()
    selected_embed = (embedding_model or preset.embedding_model).strip()

    if normalized == "openai":
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        llm = ChatOpenAI(model=selected_chat, temperature=0, api_key=resolved_key)
        embeddings = OpenAIEmbeddings(model=selected_embed, api_key=resolved_key)
        return llm, embeddings

    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    llm = ChatGoogleGenerativeAI(model=selected_chat, google_api_key=resolved_key)
    embeddings = GoogleGenerativeAIEmbeddings(model=selected_embed, google_api_key=resolved_key)
    return llm, embeddings
