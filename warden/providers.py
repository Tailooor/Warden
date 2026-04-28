"""Provider and model metadata for frontier LLM providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class ModelInfo:
    """Information about a specific LLM model."""
    id: str
    name: str
    provider: str
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None
    context_window: int | None = None
    is_free: bool = False
    is_reasoning: bool = False
    is_vision: bool = False
    description: str = ""


# ---------------------------------------------------------------------------
# Frontier Providers & Models
# ---------------------------------------------------------------------------

OPENAI_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gpt-4.1",
        name="GPT-4.1",
        provider="openai",
        input_cost_per_1m=2.00,
        output_cost_per_1m=8.00,
        context_window=1_047_576,
        description="Latest GPT-4.1 flagship model",
    ),
    ModelInfo(
        id="gpt-4.1-mini",
        name="GPT-4.1 Mini",
        provider="openai",
        input_cost_per_1m=0.40,
        output_cost_per_1m=1.60,
        context_window=1_047_576,
        description="Smaller, faster GPT-4.1 variant",
    ),
    ModelInfo(
        id="gpt-4.1-nano",
        name="GPT-4.1 Nano",
        provider="openai",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        context_window=1_047_576,
        description="Fastest, cheapest GPT-4.1 variant",
    ),
    ModelInfo(
        id="gpt-4o",
        name="GPT-4o",
        provider="openai",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        context_window=128_000,
        is_vision=True,
        description="GPT-4o omnimodal model",
    ),
    ModelInfo(
        id="gpt-4o-mini",
        name="GPT-4o Mini",
        provider="openai",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        context_window=128_000,
        is_vision=True,
        description="Affordable, fast GPT-4o variant",
    ),
    ModelInfo(
        id="o3-mini",
        name="o3-mini",
        provider="openai",
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        context_window=200_000,
        is_reasoning=True,
        description="OpenAI reasoning model (mini)",
    ),
    ModelInfo(
        id="o1",
        name="o1",
        provider="openai",
        input_cost_per_1m=15.00,
        output_cost_per_1m=60.00,
        context_window=200_000,
        is_reasoning=True,
        description="OpenAI full reasoning model",
    ),
    ModelInfo(
        id="o1-mini",
        name="o1-mini",
        provider="openai",
        input_cost_per_1m=1.10,
        output_cost_per_1m=4.40,
        context_window=128_000,
        is_reasoning=True,
        description="OpenAI reasoning model (mini)",
    ),
]

ANTHROPIC_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="claude-opus-4",
        name="Claude Opus 4",
        provider="anthropic",
        input_cost_per_1m=15.00,
        output_cost_per_1m=75.00,
        context_window=200_000,
        is_vision=True,
        description="Anthropic's most capable model",
    ),
    ModelInfo(
        id="claude-sonnet-4",
        name="Claude Sonnet 4",
        provider="anthropic",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        context_window=200_000,
        is_vision=True,
        description="Balanced performance and cost",
    ),
    ModelInfo(
        id="claude-sonnet-4-20250514",
        name="Claude Sonnet 4 (2025-05-14)",
        provider="anthropic",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        context_window=200_000,
        is_vision=True,
        description="Latest Sonnet snapshot",
    ),
    ModelInfo(
        id="claude-sonnet-4-5-20250929",
        name="Claude Sonnet 4.5",
        provider="anthropic",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        context_window=200_000,
        is_vision=True,
        description="Claude Sonnet 4.5",
    ),
    ModelInfo(
        id="claude-3-5-haiku-20241022",
        name="Claude 3.5 Haiku",
        provider="anthropic",
        input_cost_per_1m=0.80,
        output_cost_per_1m=4.00,
        context_window=200_000,
        description="Fast, cost-effective Haiku",
    ),
    ModelInfo(
        id="claude-3-haiku-20240307",
        name="Claude 3 Haiku",
        provider="anthropic",
        input_cost_per_1m=0.25,
        output_cost_per_1m=1.25,
        context_window=200_000,
        description="Fastest Anthropic model",
    ),
]

GOOGLE_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gemini-2.5-pro-preview-03-25",
        name="Gemini 2.5 Pro Preview",
        provider="google",
        input_cost_per_1m=1.25,
        output_cost_per_1m=10.00,
        context_window=1_048_576,
        is_vision=True,
        is_reasoning=True,
        description="Google's most capable Gemini model",
    ),
    ModelInfo(
        id="gemini-2.5-flash-preview-04-17",
        name="Gemini 2.5 Flash Preview",
        provider="google",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        context_window=1_048_576,
        is_vision=True,
        description="Fast, efficient Gemini model",
    ),
    ModelInfo(
        id="gemini-2.0-flash-001",
        name="Gemini 2.0 Flash",
        provider="google",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        context_window=1_048_576,
        is_vision=True,
        description="Production Gemini 2.0 Flash",
    ),
    ModelInfo(
        id="gemini-2.0-flash-lite-001",
        name="Gemini 2.0 Flash Lite",
        provider="google",
        input_cost_per_1m=0.075,
        output_cost_per_1m=0.30,
        context_window=1_048_576,
        is_vision=True,
        description="Ultra-lightweight Gemini",
    ),
    ModelInfo(
        id="gemini-1.5-pro",
        name="Gemini 1.5 Pro",
        provider="google",
        input_cost_per_1m=1.25,
        output_cost_per_1m=5.00,
        context_window=2_097_152,
        is_vision=True,
        description="Long-context Gemini 1.5 Pro",
    ),
    ModelInfo(
        id="gemini-1.5-flash",
        name="Gemini 1.5 Flash",
        provider="google",
        input_cost_per_1m=0.075,
        output_cost_per_1m=0.30,
        context_window=1_048_576,
        is_vision=True,
        description="Fast Gemini 1.5 Flash",
    ),
]

XAI_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="grok-4",
        name="Grok 4",
        provider="xai",
        input_cost_per_1m=5.00,
        output_cost_per_1m=15.00,
        context_window=128_000,
        is_vision=True,
        description="xAI Grok 4 flagship",
    ),
    ModelInfo(
        id="grok-4-fast",
        name="Grok 4 Fast",
        provider="xai",
        input_cost_per_1m=3.00,
        output_cost_per_1m=9.00,
        context_window=128_000,
        is_vision=True,
        description="Faster Grok 4 variant",
    ),
    ModelInfo(
        id="grok-3-beta",
        name="Grok 3 Beta",
        provider="xai",
        input_cost_per_1m=3.00,
        output_cost_per_1m=15.00,
        context_window=131_072,
        description="xAI Grok 3",
    ),
    ModelInfo(
        id="grok-3-mini-beta",
        name="Grok 3 Mini Beta",
        provider="xai",
        input_cost_per_1m=0.30,
        output_cost_per_1m=0.50,
        context_window=131_072,
        is_reasoning=True,
        description="Reasoning-capable mini Grok",
    ),
]

MISTRAL_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="mistral-large-2411",
        name="Mistral Large",
        provider="mistral",
        input_cost_per_1m=2.00,
        output_cost_per_1m=6.00,
        context_window=128_000,
        description="Mistral's largest model",
    ),
    ModelInfo(
        id="mistral-medium",
        name="Mistral Medium",
        provider="mistral",
        input_cost_per_1m=0.40,
        output_cost_per_1m=1.20,
        context_window=128_000,
        description="Balanced Mistral model",
    ),
    ModelInfo(
        id="mistral-small",
        name="Mistral Small",
        provider="mistral",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.30,
        context_window=128_000,
        description="Fast, cheap Mistral model",
    ),
    ModelInfo(
        id="codestral-2501",
        name="Codestral",
        provider="mistral",
        input_cost_per_1m=0.30,
        output_cost_per_1m=0.90,
        context_window=256_000,
        description="Code-specialized Mistral",
    ),
]

COHERE_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="command-a-03-2025",
        name="Command A",
        provider="cohere",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        context_window=256_000,
        description="Cohere's top-tier model",
    ),
    ModelInfo(
        id="command-r-plus-08-2024",
        name="Command R+",
        provider="cohere",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
        context_window=128_000,
        description="Cohere Command R+",
    ),
    ModelInfo(
        id="command-r-08-2024",
        name="Command R",
        provider="cohere",
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
        context_window=128_000,
        description="Cohere Command R",
    ),
]

DEEPSEEK_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="deepseek-chat",
        name="DeepSeek V3",
        provider="deepseek",
        input_cost_per_1m=0.27,
        output_cost_per_1m=1.10,
        context_window=64_000,
        description="DeepSeek V3 chat model",
    ),
    ModelInfo(
        id="deepseek-reasoner",
        name="DeepSeek R1",
        provider="deepseek",
        input_cost_per_1m=0.55,
        output_cost_per_1m=2.19,
        context_window=64_000,
        is_reasoning=True,
        description="DeepSeek R1 reasoning model",
    ),
]

OPENROUTER_FREE_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="openrouter/quasar-alpha",
        name="Quasar Alpha",
        provider="openrouter",
        is_free=True,
        context_window=1_000_000,
        description="Free model via OpenRouter",
    ),
    ModelInfo(
        id="openrouter/optimus-alpha",
        name="Optimus Alpha",
        provider="openrouter",
        is_free=True,
        context_window=1_000_000,
        description="Free model via OpenRouter",
    ),
    ModelInfo(
        id="deepseek/deepseek-chat:free",
        name="DeepSeek V3 (Free)",
        provider="openrouter",
        is_free=True,
        context_window=64_000,
        description="Free DeepSeek V3 via OpenRouter",
    ),
    ModelInfo(
        id="deepseek/deepseek-r1:free",
        name="DeepSeek R1 (Free)",
        provider="openrouter",
        is_free=True,
        context_window=64_000,
        is_reasoning=True,
        description="Free DeepSeek R1 via OpenRouter",
    ),
    ModelInfo(
        id="google/gemini-2.5-pro-preview-03-25:free",
        name="Gemini 2.5 Pro (Free)",
        provider="openrouter",
        is_free=True,
        context_window=1_048_576,
        is_vision=True,
        description="Free Gemini 2.5 Pro via OpenRouter",
    ),
    ModelInfo(
        id="google/gemini-2.0-flash-001:free",
        name="Gemini 2.0 Flash (Free)",
        provider="openrouter",
        is_free=True,
        context_window=1_048_576,
        is_vision=True,
        description="Free Gemini 2.0 Flash via OpenRouter",
    ),
    ModelInfo(
        id="meta-llama/llama-4-maverick:free",
        name="Llama 4 Maverick (Free)",
        provider="openrouter",
        is_free=True,
        context_window=256_000,
        description="Free Llama 4 Maverick via OpenRouter",
    ),
    ModelInfo(
        id="meta-llama/llama-4-scout:free",
        name="Llama 4 Scout (Free)",
        provider="openrouter",
        is_free=True,
        context_window=128_000,
        description="Free Llama 4 Scout via OpenRouter",
    ),
    ModelInfo(
        id="nvidia/llama-3.1-nemotron-ultra:free",
        name="Llama 3.1 Nemotron Ultra (Free)",
        provider="openrouter",
        is_free=True,
        context_window=128_000,
        description="Free Nemotron Ultra via OpenRouter",
    ),
    ModelInfo(
        id="qwen/qwen-2.5-72b-instruct:free",
        name="Qwen 2.5 72B (Free)",
        provider="openrouter",
        is_free=True,
        context_window=128_000,
        description="Free Qwen 2.5 via OpenRouter",
    ),
    ModelInfo(
        id="qwen/qwq-32b:free",
        name="Qwen QwQ 32B (Free)",
        provider="openrouter",
        is_free=True,
        context_window=128_000,
        is_reasoning=True,
        description="Free Qwen reasoning model via OpenRouter",
    ),
    ModelInfo(
        id="thudm/glm-4-32b:free",
        name="GLM-4 32B (Free)",
        provider="openrouter",
        is_free=True,
        context_window=128_000,
        description="Free GLM-4 via OpenRouter",
    ),
]

ALL_MODELS: list[ModelInfo] = (
    OPENAI_MODELS
    + ANTHROPIC_MODELS
    + GOOGLE_MODELS
    + XAI_MODELS
    + MISTRAL_MODELS
    + COHERE_MODELS
    + DEEPSEEK_MODELS
    + OPENROUTER_FREE_MODELS
)


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

class ModelRegistry:
    """Registry for looking up model information."""

    def __init__(self) -> None:
        self._models: dict[str, ModelInfo] = {}
        for model in ALL_MODELS:
            self._models[model.id.lower()] = model
            # Also index by short name without provider prefix
            if "/" in model.id:
                short = model.id.split("/")[-1].lower()
                self._models.setdefault(short, model)

    def get(self, model_id: str) -> ModelInfo | None:
        """Look up a model by ID (case-insensitive)."""
        lookup = model_id.lower()
        if lookup in self._models:
            return self._models[lookup]
        # Fuzzy: remove version/date suffixes
        for key, info in self._models.items():
            if lookup in key or key in lookup:
                return info
        return None

    def find_cheaper_alternatives(
        self, model_id: str, require_vision: bool = False, require_reasoning: bool = False
    ) -> list[ModelInfo]:
        """Find cheaper alternatives to a given model."""
        current = self.get(model_id)
        if current is None:
            return []

        current_cost = current.input_cost_per_1m or 0.0
        alternatives: list[tuple[float, ModelInfo]] = []

        for model in ALL_MODELS:
            if model.id == current.id:
                continue
            if require_vision and not model.is_vision:
                continue
            if require_reasoning and not model.is_reasoning:
                continue

            alt_cost = model.input_cost_per_1m
            if alt_cost is None:
                # Free models always win
                if model.is_free:
                    alternatives.append((0.0, model))
                continue

            if alt_cost < current_cost:
                alternatives.append((alt_cost, model))

        alternatives.sort(key=lambda x: x[0])
        return [m for _, m in alternatives]

    def all_models(self) -> Iterator[ModelInfo]:
        """Iterate over all known models."""
        yield from ALL_MODELS

    def free_models(self) -> Iterator[ModelInfo]:
        """Iterate over all free models."""
        for model in ALL_MODELS:
            if model.is_free:
                yield model

    def by_provider(self, provider: str) -> list[ModelInfo]:
        """Get all models for a given provider."""
        return [m for m in ALL_MODELS if m.provider.lower() == provider.lower()]


# Global singleton
REGISTRY = ModelRegistry()
