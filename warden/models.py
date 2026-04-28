"""Pydantic models for Warden analysis and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    """Severity levels for findings."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class LLMCallType(str, Enum):
    """Types of LLM API calls."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OPENROUTER = "openrouter"
    OTHER = "other"


class PromptInjectionPattern(str, Enum):
    """Known prompt injection patterns."""
    IGNORE_PREVIOUS = "ignore_previous"
    ROLE_OVERRIDE = "role_override"
    DELIMITER_INJECTION = "delimiter_injection"
    SYSTEM_LEAK = "system_leak"
    INDIRECT_INJECTION = "indirect_injection"
    FORMAT_STRING_ATTACK = "format_string_attack"
    JAILBREAK = "jailbreak"


# ---------------------------------------------------------------------------
# Extracted code structures
# ---------------------------------------------------------------------------

class ExtractedPrompt(BaseModel):
    """A prompt template extracted from Python source code."""
    name: str | None = Field(None, description="Variable or function name holding the prompt")
    template: str = Field(..., description="The prompt template text")
    line_number: int = Field(..., description="Line number in source file")
    uses_f_string: bool = Field(False, description="Whether the template uses f-string interpolation")
    uses_format: bool = Field(False, description="Whether the template uses .format() interpolation")
    uses_concatenation: bool = Field(False, description="Whether the template uses string concatenation")
    input_variables: list[str] = Field(default_factory=list, description="Detected input variable names")


class ExtractedLLMCall(BaseModel):
    """An LLM API call extracted from Python source code."""
    call_type: LLMCallType = Field(..., description="Type of LLM API call")
    model_name: str | None = Field(None, description="Model name used in the call")
    line_number: int = Field(..., description="Line number in source file")
    temperature: float | None = Field(None, description="Temperature parameter if present")
    max_tokens: int | None = Field(None, description="Max tokens parameter if present")
    prompt_reference: str | None = Field(None, description="Variable name or literal of the prompt")
    has_system_prompt: bool = Field(False, description="Whether a system prompt is present")


# ---------------------------------------------------------------------------
# Security findings
# ---------------------------------------------------------------------------

class SecurityFinding(BaseModel):
    """A security finding from the security auditor."""
    severity: Severity = Field(..., description="Severity of the finding")
    pattern: PromptInjectionPattern | str = Field(..., description="Matched vulnerability pattern")
    description: str = Field(..., description="Human-readable description")
    line_number: int | None = Field(None, description="Line number if applicable")
    prompt_name: str | None = Field(None, description="Name of affected prompt")
    recommendation: str = Field(..., description="Recommended fix")
    confidence: float = Field(0.9, ge=0.0, le=1.0, description="Confidence score")


# ---------------------------------------------------------------------------
# Cost optimization
# ---------------------------------------------------------------------------

class CostEstimate(BaseModel):
    """Estimated cost for a model usage."""
    model_id: str = Field(..., description="Model identifier")
    input_cost_per_1m: float | None = Field(None, description="Input cost per 1M tokens in USD")
    output_cost_per_1m: float | None = Field(None, description="Output cost per 1M tokens in USD")
    is_free: bool = Field(False, description="Whether the model is free")


class CostSuggestion(BaseModel):
    """A cost optimization suggestion."""
    current_model: str = Field(..., description="Current model being used")
    suggested_model: str = Field(..., description="Suggested cheaper alternative")
    estimated_savings_percent: float = Field(..., ge=0.0, le=100.0, description="Estimated savings percentage")
    reasoning: str = Field(..., description="Why this alternative is suitable")
    current_cost: CostEstimate | None = None
    suggested_cost: CostEstimate | None = None


# ---------------------------------------------------------------------------
# Fix / patch
# ---------------------------------------------------------------------------

class PromptFix(BaseModel):
    """A fix for a specific prompt."""
    original_prompt_name: str | None = Field(None, description="Name of the original prompt")
    original_prompt: str = Field(..., description="Original prompt text")
    fixed_prompt: str = Field(..., description="Fixed prompt text")
    fixes_applied: list[str] = Field(default_factory=list, description="List of fixes applied")


class GitPatch(BaseModel):
    """A generated Git patch."""
    filename: str = Field(..., description="Target filename")
    patch_content: str = Field(..., description="Git patch content")
    description: str = Field(..., description="Description of the patch")


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------

class SecurityReport(BaseModel):
    """Security audit report section."""
    score: int = Field(..., ge=0, le=100, description="Security score out of 100")
    findings: list[SecurityFinding] = Field(default_factory=list)
    summary: str = Field(..., description="Executive summary")


class CostReport(BaseModel):
    """Cost optimization report section."""
    current_estimated_monthly_cost: float | None = Field(None, description="Estimated monthly cost in USD")
    suggestions: list[CostSuggestion] = Field(default_factory=list)
    summary: str = Field(..., description="Executive summary")


class FixesReport(BaseModel):
    """Fixes and patches report section."""
    prompt_fixes: list[PromptFix] = Field(default_factory=list)
    patches: list[GitPatch] = Field(default_factory=list)
    summary: str = Field(..., description="Executive summary")


class WardenReport(BaseModel):
    """Complete Warden audit report."""
    filename: str = Field(..., description="Analyzed filename")
    extracted_prompts: list[ExtractedPrompt] = Field(default_factory=list)
    extracted_llm_calls: list[ExtractedLLMCall] = Field(default_factory=list)
    security: SecurityReport
    cost: CostReport
    fixes: FixesReport
    overall_score: int = Field(..., ge=0, le=100, description="Overall score out of 100")
    executive_summary: str = Field(..., description="High-level executive summary")


# ---------------------------------------------------------------------------
# Agent output models (used by pydantic-ai agents)
# ---------------------------------------------------------------------------

class StaticAnalysisOutput(BaseModel):
    """Output from the static analysis agent."""
    prompts: list[ExtractedPrompt] = Field(default_factory=list)
    llm_calls: list[ExtractedLLMCall] = Field(default_factory=list)
    summary: str = Field("", description="Summary of what was found")


class SecurityAuditOutput(BaseModel):
    """Output from the security auditor agent."""
    score: int = Field(..., ge=0, le=100)
    findings: list[SecurityFinding] = Field(default_factory=list)
    summary: str = Field("", description="Executive summary")


class CostOptimizationOutput(BaseModel):
    """Output from the cost optimizer agent."""
    suggestions: list[CostSuggestion] = Field(default_factory=list)
    summary: str = Field("", description="Executive summary")


class FixerOutput(BaseModel):
    """Output from the fixer agent."""
    prompt_fixes: list[PromptFix] = Field(default_factory=list)
    patches: list[GitPatch] = Field(default_factory=list)
    summary: str = Field("", description="Executive summary")
