"""Command-line interface for Warden."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from warden.agents import run_warden_audit
from warden.models import WardenReport

# Load environment variables from .env file if present
load_dotenv()


def _print_report(report: WardenReport, format: str) -> None:
    if format == "json":
        print(report.model_dump_json(indent=2))
        return

    # Markdown / pretty print
    print("# Warden Security & Efficiency Report\n")
    print(f"**File:** `{report.filename}`\n")
    print(f"**Overall Score:** {report.overall_score}/100\n")
    print("---\n")

    print("## Executive Summary\n")
    print(report.executive_summary)
    print()

    print("## Extracted Prompts\n")
    if report.extracted_prompts:
        for p in report.extracted_prompts:
            print(f"### {p.name or 'unnamed'} (line {p.line_number})")
            print(f"```\n{p.template}\n```")
            print(
                f"- f-string: {p.uses_f_string}, .format(): {p.uses_format}, concat: {p.uses_concatenation}"
            )
            print(f"- Input variables: {p.input_variables}\n")
    else:
        print("No prompt templates detected.\n")

    print("## Extracted LLM Calls\n")
    if report.extracted_llm_calls:
        for c in report.extracted_llm_calls:
            print(
                f"- **Line {c.line_number}**: `{c.call_type.value}` -> `{c.model_name or 'unknown'}`"
            )
            print(
                f"  - temp={c.temperature}, max_tokens={c.max_tokens}, system_prompt={c.has_system_prompt}"
            )
        print()
    else:
        print("No LLM API calls detected.\n")

    print("## Security Audit\n")
    print(f"**Score:** {report.security.score}/100\n")
    print(report.security.summary + "\n")
    if report.security.findings:
        for f in report.security.findings:
            emoji = {
                "critical": "[CRIT]",
                "high": "[HIGH]",
                "medium": "[MED]",
                "low": "[LOW]",
                "info": "[INFO]",
            }.get(f.severity.value, "[*]")
            print(f"{emoji} **[{f.severity.value.upper()}]** {f.pattern}")
            print(f"   {f.description}")
            print(f"   [TIP] *Recommendation:* {f.recommendation}")
            if f.confidence < 1.0:
                print(f"   [CONF] Confidence: {f.confidence:.0%}")
            print()
    else:
        print("No security issues found.\n")

    print("## Cost Optimization\n")
    print(report.cost.summary + "\n")
    if report.cost.suggestions:
        for s in report.cost.suggestions:
            current_cost = s.current_cost
            suggested_cost = s.suggested_cost
            current_price = (
                f"${current_cost.input_cost_per_1m}/1M" if current_cost else "unknown"
            )
            suggested_price = (
                "FREE"
                if (suggested_cost and suggested_cost.is_free)
                else (
                    f"${suggested_cost.input_cost_per_1m}/1M"
                    if suggested_cost
                    else "unknown"
                )
            )
            print(
                f"- **{s.current_model}** ({current_price}) -> **{s.suggested_model}** ({suggested_price})"
            )
            print(f"  [$] Estimated savings: **{s.estimated_savings_percent:.0f}%**")
            print(f"  [NOTE] {s.reasoning}\n")
    else:
        print("No cost optimization suggestions.\n")

    print("## Fixes & Patches\n")
    print(report.fixes.summary + "\n")
    if report.fixes.patches:
        for patch in report.fixes.patches:
            print(f"### {patch.description}")
            print(f"```diff\n{patch.patch_content}\n```\n")
    else:
        print("No automatic patches generated.\n")


def _env_help() -> str:
    lines = [
        "Environment variables:",
        "  WARDEN_MODEL      Model to use for analysis (default: openrouter:google/gemini-2.0-flash-001:free)",
        "  OPENROUTER_API_KEY Required when using OpenRouter models",
        "  OPENAI_API_KEY    Required when using OpenAI models directly",
        "  ANTHROPIC_API_KEY Required when using Anthropic models directly",
        "  GOOGLE_API_KEY    Required when using Google models directly",
        "  XAI_API_KEY       Required when using xAI models directly",
        "  MISTRAL_API_KEY   Required when using Mistral models directly",
        "  COHERE_API_KEY    Required when using Cohere models directly",
        "  DEEPSEEK_API_KEY  Required when using DeepSeek models directly",
    ]
    return "\n".join(lines)


async def _audit_file(path: Path, output_format: str) -> int:
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1
    if not path.suffix == ".py":
        print(f"Warning: expected .py file, got {path.suffix}", file=sys.stderr)

    source = path.read_text(encoding="utf-8")
    report = await run_warden_audit(source, path.name)
    _print_report(report, output_format)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="warden",
        description="Warden - Automated AI Safety & Cost Auditor for LLM Applications",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_env_help(),
    )
    parser.add_argument("file", type=Path, help="Python file to audit")
    parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output format (default: markdown)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("WARDEN_MODEL"),
        help="Override the model used for analysis",
    )
    args = parser.parse_args()

    if args.model:
        os.environ["WARDEN_MODEL"] = args.model

    try:
        exit_code = asyncio.run(_audit_file(args.file, args.format))
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
