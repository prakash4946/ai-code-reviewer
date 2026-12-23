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
    "syntax-error": "error", "input-too-large": "error",
    "recursion-error": "error",
}
BUILTINS = {"list", "dict", "set", "str", "int", "float", "bool", "type",
            "id", "input", "format", "range", "object", "sum", "min", "max"}
DANGEROUS = {"eval", "exec", "__import__", "compile"}
# Canonical dotted call -> why it is dangerous.
DANGEROUS_DOTTED = {
    "builtins.eval": "executes arbitrary code",
    "builtins.exec": "executes arbitrary code",
    "builtins.__import__": "imports arbitrary modules",
    "builtins.compile": "compiles arbitrary code for execution",
    "os.system": "runs a shell command",
    "os.popen": "runs a shell command",
    "pickle.load": "deserialises untrusted data (code execution)",
    "pickle.loads": "deserialises untrusted data (code execution)",
    "subprocess.getoutput": "runs a shell command",
    "subprocess.getstatusoutput": "runs a shell command",
}
# from <module> import <name> bindings that are dangerous under any alias.
DANGEROUS_IMPORTS = {
    ("builtins", "eval"), ("builtins", "exec"),
    ("builtins", "__import__"), ("builtins", "compile"),
    ("os", "system"), ("os", "popen"),
    ("pickle", "load"), ("pickle", "loads"),
}
SUBPROCESS_FUNCS = {"run", "call", "check_call", "check_output", "Popen"}
MAX_SOURCE_CHARS = 200_000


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
    max_source_chars: int = MAX_SOURCE_CHARS


class _Visitor(ast.NodeVisitor):
    def __init__(self, config: ReviewConfig, filename: str):
        self.config, self.filename = config, filename
        self.findings: list[Finding] = []
        self.imports: list[tuple[str, int]] = []   # (bound name, line)
        self.used_names: set[str] = set()
        self.module_aliases: dict[str, str] = {}   # local name -> real module
        self.call_aliases: dict[str, str] = {}     # local name -> canonical call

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
            bound = alias.asname or alias.name.split(".")[0]
            self.imports.append((bound, node.lineno))
            # `import os.path as p` binds p->os.path; `import os.path` binds os->os.
            self.module_aliases[bound] = alias.name if alias.asname else bound

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self._add("wildcard-import", node.lineno,
                          f"wildcard import from {node.module!r} hides names")
            else:
                bound = alias.asname or alias.name
                self.imports.append((bound, node.lineno))
                if (node.module, alias.name) in DANGEROUS_IMPORTS:
                    self.call_aliases[bound] = f"{node.module}.{alias.name}"
                elif node.module == "yaml" and alias.name == "load":
                    self.call_aliases[bound] = "yaml.load"
                elif node.module == "subprocess" and alias.name in SUBPROCESS_FUNCS:
                    self.call_aliases[bound] = f"subprocess.{alias.name}"
                elif node.module:
                    # e.g. `from os import path as p` -> p resolves as os.path
                    self.module_aliases[bound] = f"{node.module}.{alias.name}"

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

    # -- dangerous-call resolution ------------------------------------------
    def _dotted(self, node) -> str | None:
        """Resolve Name/Attribute chain to a canonical dotted path."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        root = self.module_aliases.get(node.id, node.id)
        return ".".join([root, *reversed(parts)])

    def _getattr_target(self, node) -> str | None:
        """getattr(builtins, 'eval') -> 'builtins.eval' (constant attr only)."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "getattr" and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)):
            return None
        base = self._dotted(node.args[0])
        return f"{base}.{node.args[1].value}" if base else None

    def _canonical_call(self, func) -> str | None:
        if isinstance(func, ast.Name):
            if func.id in self.call_aliases:
                return self.call_aliases[func.id]
            return f"builtins.{func.id}" if func.id in DANGEROUS else None
        if isinstance(func, ast.Attribute):
            return self._dotted(func)
        if isinstance(func, ast.Call):  # getattr(builtins, 'eval')(...)
            return self._getattr_target(func)
        return None

    @staticmethod
    def _shell_true(node: ast.Call) -> bool:
        return any(kw.arg == "shell" and isinstance(kw.value, ast.Constant)
                   and kw.value.value is True for kw in node.keywords)

    @staticmethod
    def _yaml_uses_safe_loader(node: ast.Call) -> bool:
        loader = next((kw.value for kw in node.keywords if kw.arg == "Loader"), None)
        if loader is None and len(node.args) >= 2:
            loader = node.args[1]
        name = (loader.attr if isinstance(loader, ast.Attribute)
                else loader.id if isinstance(loader, ast.Name) else None)
        return name in ("SafeLoader", "CSafeLoader")

    def visit_Call(self, node: ast.Call) -> None:
        canonical = self._canonical_call(node.func)
        if canonical in DANGEROUS_DOTTED:
            self._add("dangerous-call", node.lineno,
                      f"{canonical}() {DANGEROUS_DOTTED[canonical]}; "
                      "use a safe alternative (e.g. ast.literal_eval, "
                      "json, or subprocess without a shell) instead")
        elif canonical == "yaml.load" and not self._yaml_uses_safe_loader(node):
            self._add("dangerous-call", node.lineno,
                      "yaml.load() without SafeLoader can construct arbitrary "
                      "Python objects; use yaml.safe_load() instead")
        elif (canonical or "").startswith("subprocess.") \
                and canonical.rsplit(".", 1)[-1] in SUBPROCESS_FUNCS \
                and self._shell_true(node):
            self._add("dangerous-call", node.lineno,
                      f"{canonical}(..., shell=True) runs a shell command; "
                      "pass an argument list with shell=False instead")
        elif isinstance(node.func, ast.Name) and node.func.id == "print":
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
        # Simple aliasing: e = eval / run = os.system /
        # e = getattr(builtins, "eval") -- later e() is still dangerous.
        canonical = self._canonical_call(node.value) or self._getattr_target(node.value)
        if canonical and (canonical in DANGEROUS_DOTTED
                          or canonical == "yaml.load"
                          or (canonical.startswith("subprocess.")
                              and canonical.rsplit(".", 1)[-1] in SUBPROCESS_FUNCS)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.call_aliases[target.id] = canonical
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None and isinstance(node.target, ast.Name):
            canonical = (self._canonical_call(node.value)
                         or self._getattr_target(node.value))
            if canonical in DANGEROUS_DOTTED or canonical == "yaml.load":
                self.call_aliases[node.target.id] = canonical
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
        limit = max(1, self.config.max_source_chars)
        if len(source) > limit:
            return [Finding("input-too-large", "error", 1,
                            f"source is {len(source)} chars (limit {limit}); "
                            "split the file or raise max_source_chars", filename)]
        try:
            tree = ast.parse(source, filename=filename)
            visitor = _Visitor(self.config, filename)
            visitor.visit(tree)
        except SyntaxError as exc:
            return [Finding("syntax-error", "error", exc.lineno or 1,
                            f"cannot parse: {exc.msg}", filename)]
        except RecursionError:
            return [Finding("recursion-error", "error", 1,
                            "source is nested too deeply to analyse safely",
                            filename)]
        return visitor.finish()

    def review_dicts(self, source: str, filename: str = "<snippet>") -> list[dict]:
        return [f.to_dict() for f in self.review(source, filename)]

    @staticmethod
    def summarise(findings: list[Finding]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for f in findings:
            counts[f.severity] = counts.get(f.severity, 0) + 1
        return counts
