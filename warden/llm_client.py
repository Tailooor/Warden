"""LLM client factory supporting all frontier providers via Pydantic AI."""

from __future__ import annotations

import os
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from warden.providers import ModelInfo, REGISTRY


# Mapping of provider prefixes to their required env vars
PROVIDER_KEYS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "xai": "XAI_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "cohere": "COHERE_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "opencode": "OPENCODE_API_KEY",
}

# Default base URLs for OpenAI-compatible providers
# NOTE: opencode base URL is a placeholder — update if you have the real endpoint
PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "opencode": "https://api.opencode.ai/v1",
}


def _detect_provider(model_id: str) -> tuple[str, str]:
    """Extract provider and raw model name from a model ID.

    Supports special formats:
        - provider:model-id           (native pydantic-ai routing)
        - openrouter:model-id         (OpenRouter via OpenAI-compatible API)
        - custom:url|model-id         (Any OpenAI-compatible endpoint)

    Returns:
        (provider, raw_model_name)
    """
    if model_id.startswith("custom:"):
        # Format: custom:https://api.example.com/v1|model-name
        rest = model_id[len("custom:") :]
        if "|" in rest:
            base_url, model_name = rest.split("|", 1)
            return f"custom:{base_url}", model_name
        raise ValueError(
            "Custom provider format must be: custom:https://api.example.com/v1|model-name"
        )

    if model_id.startswith("openrouter:"):
        return "openrouter", model_id.split(":", 1)[1]

    if ":" in model_id:
        parts = model_id.split(":", 1)
        return parts[0], parts[1]

    # Default to openai if no prefix given
    return "openai", model_id


def _validate_provider_setup(provider: str, model_id: str) -> None:
    """Check that the required API key is set for the chosen provider."""
    # Strip custom: prefix for key lookup
    clean_provider = (
        provider.split(":", 1)[0] if provider.startswith("custom:") else provider
    )
    env_var = PROVIDER_KEYS.get(clean_provider)
    if not env_var:
        return  # Unknown provider, let pydantic-ai handle it

    api_key = os.getenv(env_var)
    if not api_key:
        raise RuntimeError(
            f"Missing API key for provider '{clean_provider}'.\n"
            f"  Model: {model_id}\n"
            f"  Required env var: {env_var}\n"
            f"  Add it to your .env file: {env_var}=your-key-here"
        )


def create_agent(
    model_id: str | None = None,
    system_prompt: str | None = None,
    **kwargs: Any,
) -> Agent:
    """Create a Pydantic AI Agent with the specified model.

    Supports models from OpenAI, Anthropic, Google, xAI, Mistral, Cohere,
    DeepSeek, OpenRouter, and any OpenAI-compatible API endpoint.

    Model ID format examples:
        - openai:gpt-4.1
        - anthropic:claude-sonnet-4
        - google:gemini-2.0-flash
        - openrouter:openai/gpt-4.1-mini
        - openrouter:moonshotai/kimi-k2.6
        - openrouter:deepseek/deepseek-v4-flash
        - deepseek:deepseek-chat
        - custom:https://api.example.com/v1|my-model
    """
    resolved = model_id or os.getenv(
        "WARDEN_MODEL", "openrouter:google/gemma-4-26b-a4b-it:free"
    )

    provider, raw_model = _detect_provider(resolved)

    # Validate API key is present
    _validate_provider_setup(provider, resolved)

    if provider.startswith("custom:"):
        base_url = provider[len("custom:") :]
        return _create_openai_compatible_agent(
            raw_model, base_url, system_prompt, **kwargs
        )

    if provider == "openrouter":
        # Cap max_tokens for low-credit OpenRouter accounts
        if "model_settings" not in kwargs:
            kwargs["model_settings"] = ModelSettings(max_tokens=4000)
        return _create_openrouter_agent(raw_model, system_prompt, **kwargs)

    if provider in PROVIDER_BASE_URLS:
        return _create_openai_compatible_agent(
            raw_model,
            PROVIDER_BASE_URLS[provider],
            system_prompt,
            api_key_env=PROVIDER_KEYS[provider],
            **kwargs,
        )

    # Native provider routing via pydantic-ai shorthand
    return Agent(resolved, system_prompt=system_prompt, **kwargs)


def _create_openai_compatible_agent(
    model: str,
    base_url: str,
    system_prompt: str | None = None,
    api_key_env: str | None = None,
    **kwargs: Any,
) -> Agent:
    """Create an agent for any OpenAI-compatible API endpoint."""
    api_key = os.getenv(api_key_env) if api_key_env else None
    if not api_key:
        # Try common env var names
        for env in ("OPENAI_API_KEY", "API_KEY", "LLM_API_KEY"):
            api_key = os.getenv(env)
            if api_key:
                break

    if not api_key:
        raise RuntimeError(
            f"API key required for endpoint {base_url}.\n"
            f"Set one of these env vars: {api_key_env or 'OPENCODE_API_KEY / OPENAI_API_KEY / API_KEY'}"
        )

    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    model_instance = OpenAIChatModel(model, provider=provider)
    return Agent(model_instance, system_prompt=system_prompt, **kwargs)


def _create_openrouter_agent(
    model: str, system_prompt: str | None = None, **kwargs: Any
) -> Agent:
    """Create an agent that routes through OpenRouter."""
    return _create_openai_compatible_agent(
        model,
        "https://openrouter.ai/api/v1",
        system_prompt,
        api_key_env="OPENROUTER_API_KEY",
        **kwargs,
    )


def resolve_model_info(model_id: str) -> ModelInfo | None:
    """Resolve a model identifier to its metadata."""
    # Strip pydantic-ai prefix if present
    clean = model_id
    if ":" in clean and not clean.startswith("openrouter:"):
        clean = clean.split(":", 1)[1]
    if clean.startswith("openrouter:"):
        clean = clean.split(":", 1)[1]
    return REGISTRY.get(clean)
