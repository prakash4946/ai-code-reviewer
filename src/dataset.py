"""Labelled synthetic snippets for evaluating the reviewer.

Each snippet lists the rule ids a human reviewer would expect. Labels are
written by intent, not by running the tool, so precision/recall below are a
real (if small and synthetic) measurement -- including a couple of tricky
cases where a naive AST rule is expected to struggle.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Snippet:
    name: str
    code: str
    expected: frozenset[str]


def _long_function() -> str:
    lines = ['def compute_total():', '    """Sum a fixed series."""']
    lines += [f"    value_{i} = {i}" for i in range(30)]
    lines.append("    return value_0 + value_29")
    return "\n".join(lines) + "\n"


SNIPPETS: list[Snippet] = [
    Snippet("clean_function",
            'def add(a, b):\n    """Add two numbers."""\n    return a + b\n',
            frozenset()),
    Snippet("unused_import",
            'import os\nimport sys\n\n\ndef main():\n    """Entry."""\n    return sys.argv\n',
            frozenset({"unused-import"})),
    Snippet("used_via_attribute",
            'import json\n\n\ndef dump(obj):\n    """Serialise."""\n    return json.dumps(obj)\n',
            frozenset()),
    Snippet("reexported_in_all",
            'from math import sqrt\n\n__all__ = ["sqrt"]\n',
            frozenset()),
    Snippet("wildcard_import",
            'from os.path import *\n\n\ndef f():\n    """F."""\n    return join("a", "b")\n',
            frozenset({"wildcard-import"})),
    Snippet("bare_except",
            'def load():\n    """Load."""\n    try:\n        return int("x")\n    except:\n        return 0\n',
            frozenset({"bare-except"})),
    Snippet("broad_except",
            'def load():\n    """Load."""\n    try:\n        return int("x")\n    except Exception:\n        return 0\n',
            frozenset({"broad-except"})),
    Snippet("specific_except_clean",
            'def load():\n    """Load."""\n    try:\n        return int("x")\n    except ValueError:\n        return 0\n',
            frozenset()),
    Snippet("mutable_default_list",
            'def add_item(item, bucket=[]):\n    """Add."""\n    bucket.append(item)\n    return bucket\n',
            frozenset({"mutable-default-arg"})),
    Snippet("mutable_default_dict",
            'def configure(opts={}):\n    """Configure."""\n    return opts\n',
            frozenset({"mutable-default-arg"})),
    Snippet("immutable_default_clean",
            'def configure(opts=None):\n    """Configure."""\n    return opts or {}\n',
            frozenset()),
    Snippet("long_function", _long_function(), frozenset({"long-function"})),
    Snippet("too_many_args",
            'def create(a, b, c, d, e, f, g):\n    """Create."""\n    return (a, b, c, d, e, f, g)\n',
            frozenset({"too-many-args"})),
    Snippet("eval_call",
            'def run(expr):\n    """Run."""\n    return eval(expr)\n',
            frozenset({"dangerous-call"})),
    Snippet("exec_call",
            'def run(code):\n    """Run."""\n    exec(code)\n',
            frozenset({"dangerous-call"})),
    Snippet("shadow_builtin_arg",
            'def show(list):\n    """Show."""\n    return list\n',
            frozenset({"shadow-builtin"})),
    Snippet("shadow_builtin_assign",
            'def f():\n    """F."""\n    id = 5\n    return id\n',
            frozenset({"shadow-builtin"})),
    Snippet("missing_docstring",
            'def compute(x):\n    return x * 2\n',
            frozenset({"missing-docstring"})),
    Snippet("private_no_docstring_clean",
            'def _helper(x):\n    return x * 2\n',
            frozenset()),
    Snippet("debug_print",
            'def compute(x):\n    """Compute."""\n    print("debug", x)\n    return x * 2\n',
            frozenset({"debug-print"})),
    Snippet("none_equality",
            'def check(x):\n    """Check."""\n    return x == None\n',
            frozenset({"none-comparison"})),
    Snippet("none_is_clean",
            'def check(x):\n    """Check."""\n    return x is None\n',
            frozenset()),
    Snippet("multiple_issues",
            'import re\n\n\ndef parse(text, cache={}):\n    try:\n        return eval(text)\n    except:\n        print("failed")\n',
            frozenset({"unused-import", "mutable-default-arg", "dangerous-call",
                       "bare-except", "debug-print", "missing-docstring"})),
    Snippet("clean_class_method",
            'class Greeter:\n    """Greets."""\n\n    def greet(self, name):\n        """Greet by name."""\n        return f"hi {name}"\n',
            frozenset()),
    # Tricky: name only referenced inside a string annotation. A human knows
    # it is used; a simple AST name-scan does not. Labelled by intent.
    Snippet("annotation_string_use",
            'from typing import Optional\n\n\ndef find(key) -> "Optional[str]":\n    """Find."""\n    return None\n',
            frozenset()),
    # Tricky: import used only for its side effect, marked with noqa-style
    # comment the tool does not parse. Labelled as intended-clean.
    Snippet("side_effect_import",
            'import plugin_registry  # noqa: F401  (registers plugins)\n\n\ndef main():\n    """Main."""\n    return True\n',
            frozenset()),
]
