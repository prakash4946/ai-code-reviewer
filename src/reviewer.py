"""AST-based static analysis reviewer (stdlib ``ast`` only).

Rules are deliberately simple, explainable AST checks -- the same family as
flake8/pylint checks -- emitting structured findings with severity. An
optional LLM explanation layer is defined in ``llm_interface.py`` and is
NOT used by the demo or tests.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

SEVERITIES = {
    "unused-import": "warning", "wildcard-import": "warning",
    "bare-except": "error", "broad-except": "warning",
    "mutable-default-arg": "error", "long-function": "warning",
    "too-many-args": "warning", "dangerous-call": "error",
    "shadow-builtin": "warning", "missing-docstring": "info",
    "debug-print": "info", "none-comparison": "warning",
    "syntax-error": "error",
}
BUILTINS = {"list", "dict", "set", "str", "int", "float", "bool", "type",
            "id", "input", "format", "range", "object", "sum", "min", "max"}
DANGEROUS = {"eval", "exec", "__import__"}


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    line: int
    message: str
    filename: str = "<snippet>"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ReviewConfig:
    max_function_lines: int = 25
    max_args: int = 5


class _Visitor(ast.NodeVisitor):
    def __init__(self, config: ReviewConfig, filename: str):
        self.config, self.filename = config, filename
        self.findings: list[Finding] = []
        self.imports: list[tuple[str, int]] = []   # (bound name, line)
        self.used_names: set[str] = set()

    def _add(self, rule: str, line: int, message: str) -> None:
        self.findings.append(Finding(rule, SEVERITIES[rule], line, message, self.filename))

    # -- name usage (for unused-import) ------------------------------------
    def visit_Name(self, node: ast.Name) -> None:
        self.used_names.add(node.id)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        # Names listed in __all__ = [...] count as used (re-export).
        self.generic_visit(node)

    # -- imports ------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append((alias.asname or alias.name.split(".")[0], node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self._add("wildcard-import", node.lineno,
                          f"wildcard import from {node.module!r} hides names")
            else:
                self.imports.append((alias.asname or alias.name, node.lineno))

    # -- functions ----------------------------------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node)
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def _check_function(self, node) -> None:
        span = (node.end_lineno or node.lineno) - node.lineno + 1
        if span > self.config.max_function_lines:
            self._add("long-function", node.lineno,
                      f"function {node.name!r} is {span} lines "
                      f"(limit {self.config.max_function_lines})")
        args = node.args
        params = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
        effective = [p for p in params if p not in ("self", "cls")]
        if len(effective) > self.config.max_args:
            self._add("too-many-args", node.lineno,
                      f"function {node.name!r} has {len(effective)} parameters "
                      f"(limit {self.config.max_args}); consider a dataclass")
        for default in list(args.defaults) + [d for d in args.kw_defaults if d]:
            if isinstance(default, (ast.List, ast.Dict, ast.Set,
                                    ast.ListComp, ast.DictComp, ast.SetComp)):
                self._add("mutable-default-arg", default.lineno,
                          f"mutable default argument in {node.name!r} is shared "
                          "across calls; use None and create inside")
        for param in params:
            if param in BUILTINS:
                self._add("shadow-builtin", node.lineno,
                          f"parameter {param!r} shadows a builtin")
        if not node.name.startswith("_") and ast.get_docstring(node) is None:
            self._add("missing-docstring", node.lineno,
                      f"public function {node.name!r} has no docstring")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if not node.name.startswith("_") and ast.get_docstring(node) is None:
            self._add("missing-docstring", node.lineno,
                      f"public class {node.name!r} has no docstring")
        self.generic_visit(node)

    # -- statements / expressions ------------------------------------------
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None:
            self._add("bare-except", node.lineno,
                      "bare 'except:' also catches KeyboardInterrupt/SystemExit")
        elif isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"):
            self._add("broad-except", node.lineno,
                      f"broad 'except {node.type.id}' may hide bugs; catch specific errors")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id in DANGEROUS:
                self._add("dangerous-call", node.lineno,
                          f"{node.func.id}() executes arbitrary code; "
                          "use a parser (e.g. ast.literal_eval) instead")
            elif node.func.id == "print":
                self._add("debug-print", node.lineno,
                          "print() in library code; use logging instead")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in BUILTINS:
                self._add("shadow-builtin", node.lineno,
                          f"assignment to {target.id!r} shadows a builtin")
            if (isinstance(target, ast.Name) and target.id == "__all__"
                    and isinstance(node.value, (ast.List, ast.Tuple))):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        self.used_names.add(elt.value)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left] + node.comparators
        if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops) and \
                any(isinstance(o, ast.Constant) and o.value is None for o in operands):
            self._add("none-comparison", node.lineno,
                      "compare to None with 'is' / 'is not', not == / !=")
        self.generic_visit(node)

    def finish(self) -> list[Finding]:
        for name, line in self.imports:
            if name not in self.used_names:
                self._add("unused-import", line, f"imported name {name!r} is never used")
        return sorted(self.findings, key=lambda f: (f.line, f.rule))


class CodeReviewer:
    """Review Python source; returns structured findings (JSON-ready)."""

    def __init__(self, config: ReviewConfig | None = None):
        self.config = config or ReviewConfig()

    def review(self, source: str, filename: str = "<snippet>") -> list[Finding]:
        try:
            tree = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            return [Finding("syntax-error", "error", exc.lineno or 1,
                            f"cannot parse: {exc.msg}", filename)]
        visitor = _Visitor(self.config, filename)
        visitor.visit(tree)
        return visitor.finish()

    def review_dicts(self, source: str, filename: str = "<snippet>") -> list[dict]:
        return [f.to_dict() for f in self.review(source, filename)]

    @staticmethod
    def summarise(findings: list[Finding]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for f in findings:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return counts
