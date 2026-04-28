"""Static Analysis Agent - parses Python code to extract prompts and LLM calls."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from warden.models import (
    ExtractedLLMCall,
    ExtractedPrompt,
    LLMCallType,
    StaticAnalysisOutput,
)


class StaticAnalyzer:
    """Parses Python source code to extract prompts and LLM API calls."""

    def __init__(self) -> None:
        self._prompts: list[ExtractedPrompt] = []
        self._llm_calls: list[ExtractedLLMCall] = []

    def analyze_file(self, path: Path) -> StaticAnalysisOutput:
        """Analyze a Python file and return extracted structures."""
        source = path.read_text(encoding="utf-8")
        return self.analyze(source)

    def analyze(self, source: str) -> StaticAnalysisOutput:
        """Analyze Python source code string."""
        self._prompts = []
        self._llm_calls = []

        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return StaticAnalysisOutput(
                summary=f"Syntax error in source: {exc}"
            )

        self._walk_ast(tree, source)
        self._regex_fallback(source)

        return StaticAnalysisOutput(
            prompts=self._prompts,
            llm_calls=self._llm_calls,
            summary=(
                f"Found {len(self._prompts)} prompt(s) and "
                f"{len(self._llm_calls)} LLM call(s)."
            ),
        )

    # ------------------------------------------------------------------
    # AST walking
    # ------------------------------------------------------------------

    def _walk_ast(self, tree: ast.AST, source: str) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                self._handle_assignment(node, source)
            elif isinstance(node, ast.Call):
                self._handle_call(node, source)

    def _handle_assignment(self, node: ast.Assign, source: str) -> None:
        """Detect prompt string assignments."""
        for target in node.targets:
            name = self._get_name(target)
            if name is None:
                continue

            prompt = self._extract_prompt_from_expr(node.value, source)
            if prompt:
                self._prompts.append(
                    ExtractedPrompt(
                        name=name,
                        template=prompt["text"],
                        line_number=node.lineno,
                        uses_f_string=prompt["uses_f_string"],
                        uses_format=prompt["uses_format"],
                        uses_concatenation=prompt["uses_concatenation"],
                        input_variables=prompt["input_variables"],
                    )
                )

    def _handle_call(self, node: ast.Call, source: str) -> None:
        """Detect LLM API calls."""
        call_type, model_name = self._detect_llm_call_type(node, source)
        if call_type is None:
            return

        line_number = node.lineno
        temperature = None
        max_tokens = None
        prompt_reference = None
        has_system_prompt = False

        for keyword in node.keywords:
            if keyword.arg == "model":
                model_name = self._get_str_value(keyword.value, source)
            elif keyword.arg == "temperature":
                temperature = self._get_num_value(keyword.value)
            elif keyword.arg == "max_tokens" or keyword.arg == "max_completion_tokens":
                max_tokens = self._get_int_value(keyword.value)
            elif keyword.arg in ("messages", "prompt", "contents"):
                prompt_reference = self._get_prompt_reference(keyword.value, source)
                if keyword.arg == "messages":
                    has_system_prompt = self._has_system_message(keyword.value, source)

        self._llm_calls.append(
            ExtractedLLMCall(
                call_type=call_type,
                model_name=model_name,
                line_number=line_number,
                temperature=temperature,
                max_tokens=max_tokens,
                prompt_reference=prompt_reference,
                has_system_prompt=has_system_prompt,
            )
        )

    # ------------------------------------------------------------------
    # Detectors
    # ------------------------------------------------------------------

    def _detect_llm_call_type(
        self, node: ast.Call, source: str
    ) -> tuple[LLMCallType | None, str | None]:
        """Identify which LLM library is being called."""
        func_str = ast.unparse(node.func) if hasattr(ast, "unparse") else ""

        if not func_str:
            # Fallback heuristic
            line = source.splitlines()[node.lineno - 1] if node.lineno > 0 else ""
            if "openai" in line.lower() or "chat.completions.create" in line:
                return LLMCallType.OPENAI, None
            if "anthropic" in line.lower():
                return LLMCallType.ANTHROPIC, None
            if "google" in line.lower() or "gemini" in line.lower():
                return LLMCallType.GOOGLE, None
            if "openrouter" in line.lower():
                return LLMCallType.OPENROUTER, None
            return None, None

        lower = func_str.lower()
        if "openai" in lower or "chat.completions" in lower:
            return LLMCallType.OPENAI, None
        if "anthropic" in lower:
            return LLMCallType.ANTHROPIC, None
        if "google" in lower or "genai" in lower:
            return LLMCallType.GOOGLE, None
        if "openrouter" in lower:
            return LLMCallType.OPENROUTER, None

        return None, None

    def _extract_prompt_from_expr(
        self, node: ast.expr, source: str
    ) -> dict[str, Any] | None:
        """Extract prompt text and metadata from an AST expression."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {
                "text": node.value,
                "uses_f_string": False,
                "uses_format": False,
                "uses_concatenation": False,
                "input_variables": [],
            }

        if isinstance(node, ast.JoinedStr):
            text = ast.unparse(node) if hasattr(ast, "unparse") else ""
            input_variables = [
                ast.unparse(fmt.value) if hasattr(ast, "unparse") else ""
                for fmt in node.values
                if isinstance(fmt, ast.FormattedValue)
            ]
            return {
                "text": text,
                "uses_f_string": True,
                "uses_format": False,
                "uses_concatenation": False,
                "input_variables": input_variables,
            }

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            # String concatenation
            parts = self._collect_concat_parts(node)
            text = "".join(parts)
            return {
                "text": text,
                "uses_f_string": False,
                "uses_format": False,
                "uses_concatenation": True,
                "input_variables": [],
            }

        if isinstance(node, ast.Call):
            func_str = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
            if func_str and (".format(" in func_str or "format(" in func_str):
                text = ast.unparse(node.func.value) if hasattr(ast, "unparse") else ""
                input_variables = [
                    ast.unparse(kw.value) if hasattr(ast, "unparse") else ""
                    for kw in node.keywords
                ]
                input_variables += [
                    ast.unparse(arg) if hasattr(ast, "unparse") else ""
                    for arg in node.args
                ]
                return {
                    "text": text,
                    "uses_f_string": False,
                    "uses_format": True,
                    "uses_concatenation": False,
                    "input_variables": input_variables,
                }

        return None

    def _collect_concat_parts(self, node: ast.BinOp) -> list[str]:
        """Collect all string parts from a concatenation chain."""
        parts: list[str] = []
        self._collect_concat_parts_recursive(node, parts)
        return parts

    def _collect_concat_parts_recursive(self, node: ast.AST, parts: list[str]) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts.append(node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            self._collect_concat_parts_recursive(node.left, parts)
            self._collect_concat_parts_recursive(node.right, parts)
        elif hasattr(ast, "unparse"):
            parts.append(ast.unparse(node))

    def _has_system_message(self, node: ast.expr, source: str) -> bool:
        """Check if messages list contains a system message."""
        if not isinstance(node, ast.List):
            return False
        for elt in node.elts:
            if isinstance(elt, ast.Dict):
                for key, value in zip(elt.keys, elt.values):
                    key_str = self._get_str_value(key, source)
                    if key_str == "role":
                        val_str = self._get_str_value(value, source)
                        if val_str == "system":
                            return True
            if isinstance(elt, ast.Call):
                func_str = ast.unparse(elt.func) if hasattr(ast, "unparse") else ""
                if "systemmessage" in func_str.lower():
                    return True
        return False

    def _get_prompt_reference(self, node: ast.expr, source: str) -> str | None:
        """Get a string reference to a prompt argument."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value[:80] + "..." if len(node.value) > 80 else node.value
        if hasattr(ast, "unparse"):
            return ast.unparse(node)[:80]
        return None

    def _get_str_value(self, node: ast.expr, source: str) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    def _get_num_value(self, node: ast.expr) -> float | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        return None

    def _get_int_value(self, node: ast.expr) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        return None

    def _get_name(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        return None

    # ------------------------------------------------------------------
    # Regex fallback for things AST might miss
    # ------------------------------------------------------------------

    def _regex_fallback(self, source: str) -> None:
        lines = source.splitlines()
        existing_lines = {p.line_number for p in self._prompts}

        # Pattern: triple-quoted string assignments
        prompt_pattern = re.compile(
            r'^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*("""|\'\'\')(.*?)\3',
            re.DOTALL | re.MULTILINE,
        )
        for match in prompt_pattern.finditer(source):
            line_num = source[: match.start()].count("\n") + 1
            if line_num in existing_lines:
                continue
            name = match.group(2)
            text = match.group(4)
            self._prompts.append(
                ExtractedPrompt(
                    name=name,
                    template=text,
                    line_number=line_num,
                    uses_f_string="{" in text and "}" in text,
                    uses_format=False,
                    uses_concatenation=False,
                    input_variables=[],
                )
            )

        # Detect raw API calls on lines we missed
        existing_call_lines = {c.line_number for c in self._llm_calls}
        for i, line in enumerate(lines, start=1):
            if i in existing_call_lines:
                continue
            lower = line.lower()
            call_type: LLMCallType | None = None
            if "chat.completions.create" in lower or ".completions.create" in lower:
                call_type = LLMCallType.OPENAI
            elif "messages.create" in lower and "anthropic" in source.lower():
                call_type = LLMCallType.ANTHROPIC
            elif "openrouter" in lower:
                call_type = LLMCallType.OPENROUTER
            elif "gemini" in lower or "generatecontent" in lower:
                call_type = LLMCallType.GOOGLE

            if call_type:
                # Try to extract model name from the line
                model_match = re.search(r"model\s*=\s*['\"]([^'\"]+)['\"]", line)
                model_name = model_match.group(1) if model_match else None
                self._llm_calls.append(
                    ExtractedLLMCall(
                        call_type=call_type,
                        model_name=model_name,
                        line_number=i,
                    )
                )
