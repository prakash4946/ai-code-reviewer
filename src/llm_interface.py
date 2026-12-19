"""Optional LLM explanation layer -- defined, NOT used in demo/tests.

A real deployment could pass findings to an LLM to generate a plain-English
explanation and a suggested patch. That requires an API key and network
access, neither of which this demo uses; the class below documents the
interface and fails loudly if called without a client, rather than faking
LLM output.
"""
from __future__ import annotations

from typing import Protocol

from .reviewer import Finding


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str: ...


class LLMExplainer:
    def __init__(self, client: LLMClient | None = None):
        self.client = client

    def explain(self, finding: Finding, source: str) -> str:
        if self.client is None:
            raise RuntimeError(
                "LLMExplainer has no client configured; the demo runs "
                "fully offline with AST rules only.")
        prompt = (f"Explain this code-review finding and suggest a fix.\n"
                  f"Rule: {finding.rule} (line {finding.line}): {finding.message}\n"
                  f"Source:\n{source}")
        return self.client.complete(prompt)
