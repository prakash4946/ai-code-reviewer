# ai-code-reviewer

Static-analysis code reviewer for Python built on the stdlib `ast` module:
12 explainable rules emitting structured JSON findings with severity,
evaluated for precision/recall on labelled synthetic snippets.

## Problem

Teams want fast, deterministic feedback on common defects (mutable default
arguments, bare `except:`, `eval`, unused imports, ...) before human review.
AST rules are cheap, offline, and explainable; an LLM layer can later turn
findings into prose explanations and patches.

## Approach

- **Rules** (`src/reviewer.py`): unused-import, wildcard-import,
  bare-except, broad-except, mutable-default-arg, long-function (>25 lines),
  too-many-args (>5), dangerous-call (`eval`/`exec`/`__import__`),
  shadow-builtin, missing-docstring, debug-print, none-comparison.
  Thresholds are configurable via `ReviewConfig`; syntax errors are
  reported as findings, not crashes.
- **Output:** `Finding(rule, severity, line, message, filename)` with
  severities error/warning/info, serialisable to JSON via `review_dicts()`.
- **Optional LLM layer** (`src/llm_interface.py`): an `LLMExplainer`
  interface for turning findings into explanations. **Not used in the demo
  or tests** — it raises if called without a client rather than faking
  output. No LLM is involved in any result below.
- **Evaluation data (synthetic):** 26 hand-written snippets labelled by
  intent (`src/dataset.py`), including clean code and two tricky cases
  (name used only in a string annotation; side-effect import) where a naive
  AST scan is expected to false-positive. Scoring unit is a
  (snippet, rule) pair.

## How to run

```bash
python3 demo.py                              # writes results.json (stdlib only)
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

- **Overall: precision 0.9130, recall 1.0000, F1 0.9545** (TP=21, FP=2, FN=0)
- Every rule scores P=1.00/R=1.00 except **unused-import (P=0.50, R=1.00)**:
  both false positives are the deliberately tricky snippets above
  (`annotation_string_use`, `side_effect_import`). Fixing them needs
  string-annotation parsing and `noqa` comment handling — noted, not hidden.

## Limitations

- 26 synthetic snippets is a smoke test, not a benchmark; real codebases
  have cross-file usage, dynamic imports, and framework magic this
  single-file AST scan cannot see.
- No data-flow analysis: e.g. `x = eval; x(code)` or shadowing via
  comprehensions/walrus are missed.
- Rules are stylistic/defect heuristics; severity assignments are opinionated
  defaults, configurable only for the two thresholds.
