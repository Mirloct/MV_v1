from __future__ import annotations

import argparse
import ast
import json
import subprocess
import tokenize
from pathlib import Path

from radon.visitors import ComplexityVisitor


ROOT = Path(__file__).resolve().parents[1]
LIMIT = 10
BASELINE = "scripts/complexity_baseline.json"
# tools/ joined the scope on 2026-11-30: two benchmark entry points written in
# PRs #6/#7 had reached complexity 11-12 unseen because the gate never read them.
SCAN_DIRECTORIES = ("src", "scripts", "tests", "tools")
EXCLUDED_PARTS = frozenset({"build", "__pycache__", ".venv", "venv", "node_modules"})
SCOPE_LABEL = "root/*.py, " + ", ".join(SCAN_DIRECTORIES)


def in_scope(relative: Path) -> bool:
    """A repository-relative .py path the gate scores (root files or the scanned trees)."""
    if relative.suffix != ".py" or EXCLUDED_PARTS & set(relative.parts):
        return False
    return len(relative.parts) == 1 or relative.parts[0] in SCAN_DIRECTORIES


def source_paths(root: Path) -> list[Path]:
    paths = list(root.glob("*.py"))
    for directory in SCAN_DIRECTORIES:
        paths.extend((root / directory).rglob("*.py"))
    return sorted(path for path in paths if in_scope(path.relative_to(root)))


class FunctionScores(ast.NodeVisitor):
    def __init__(self):
        self.scope = []
        self.scores = {}
        self.occurrences = {}

    def visit_ClassDef(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node):
        name = ".".join([*self.scope, node.name])
        self.occurrences[name] = self.occurrences.get(name, 0) + 1
        if self.occurrences[name] > 1:
            name = f"{name}#{self.occurrences[name]}"
        self.scores[name] = ComplexityVisitor.from_ast(node).functions[0].complexity
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef


def complexity_scores(tree: ast.AST, filename: str) -> dict[str, int]:
    visitor = FunctionScores()
    visitor.visit(tree)
    return {f"{filename}::{name}": score for name, score in visitor.scores.items()}


def load_baseline(source: str) -> dict[str, int]:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate baseline key: {key}")
            result[key] = value
        return result

    entries = json.loads(source, object_pairs_hook=unique_pairs)
    if not isinstance(entries, dict):
        raise ValueError("baseline must be a JSON object")
    for name, score in entries.items():
        if "::" not in name or type(score) is not int or score <= LIMIT:
            raise ValueError(f"invalid baseline entry: {name}={score!r}")
    return entries


def complexity_violations(scores: dict[str, int], baseline: dict[str, int]) -> list[str]:
    violations = []
    for name, score in scores.items():
        ceiling = baseline.get(name, LIMIT)
        if score > ceiling:
            violations.append(f"{name}: complexity {score} exceeds {ceiling}")
    for name, ceiling in baseline.items():
        current = scores.get(name)
        if current is None or current < ceiling:
            violations.append(f"{name}: stale debt {ceiling}; ratchet baseline to {current}")
    return violations


def _same_expression(left: ast.AST, right: ast.AST) -> bool:
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def _call_name(node: ast.AST) -> str:
    """Bare name of a call target: `f(...)` -> f, `a.b.f(...)` -> f, anything else -> ''."""
    if not isinstance(node, ast.Call):
        return ""
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return node.func.id if isinstance(node.func, ast.Name) else ""


def _unwrap_approx(node: ast.AST) -> ast.AST:
    """`pytest.approx(x)` compares like `x`, so `x == approx(x)` is still self-equality."""
    if _call_name(node) == "approx" and node.args:
        return node.args[0]
    return node


def _trivially_true_call(node: ast.AST) -> bool:
    name = _call_name(node)
    if name == "isinstance" and len(node.args) == 2:
        return isinstance(node.args[1], ast.Name) and node.args[1].id == "object"
    if name == "equals" and isinstance(node.func, ast.Attribute) and len(node.args) == 1:
        return _same_expression(node.func.value, node.args[0])
    return False


def _non_negative_length(left: ast.AST, op: ast.cmpop, right: ast.AST) -> bool:
    """`len(x) >= 0` / `0 <= len(x)`: true for every sized object."""
    zero = lambda node: isinstance(node, ast.Constant) and node.value == 0  # noqa: E731
    if isinstance(op, ast.GtE):
        return _call_name(left) == "len" and zero(right)
    return isinstance(op, ast.LtE) and zero(left) and _call_name(right) == "len"


def _tautological_pair(left: ast.AST, op: ast.cmpop, right: ast.AST) -> bool:
    if _non_negative_length(left, op, right):
        return True
    same = _same_expression(_unwrap_approx(left), _unwrap_approx(right))
    return same and isinstance(op, (ast.Eq, ast.Is, ast.GtE, ast.LtE))


def _tautological(expression: ast.AST) -> bool:
    if isinstance(expression, ast.Constant):
        return bool(expression.value)
    if isinstance(expression, ast.BoolOp):
        verdicts = [_tautological(value) for value in expression.values]
        return any(verdicts) if isinstance(expression.op, ast.Or) else all(verdicts)
    if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
        return isinstance(expression.operand, ast.Constant) and not expression.operand.value
    if not isinstance(expression, ast.Compare):
        return _trivially_true_call(expression)
    pairs = zip([expression.left, *expression.comparators], expression.comparators, expression.ops)
    return all(_tautological_pair(a, op, b) for a, b, op in pairs)


def _assertion_violation(node: ast.AST) -> str | None:
    if isinstance(node, ast.Assert) and _tautological(node.test):
        return "tautological assert"
    name = _call_name(node)
    if not name.startswith("assert"):
        return None
    arguments = _assertion_arguments(node)
    if name == "assertTrue" and arguments and _tautological(arguments[0]):
        return "tautological assertTrue"
    return _equality_violation(name, arguments)


def _assertion_arguments(node: ast.Call) -> list[ast.AST]:
    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    names = ("expr",) if _call_name(node) == "assertTrue" else ("first", "second")
    arguments = list(node.args)
    for key in names[len(arguments):]:
        if key in keywords:
            arguments.append(keywords[key])
    return arguments


def _equality_method(method: str) -> bool:
    """unittest assert*Equal/assertIs and numpy/pandas assert_*equal / assert_allclose."""
    lowered = method.lower()
    return method == "assertIs" or "equal" in lowered or "allclose" in lowered


def _equality_violation(method: str, arguments: list[ast.AST]) -> str | None:
    if _equality_method(method) and "not" not in method.lower() and len(arguments) >= 2:
        if _same_expression(arguments[0], arguments[1]):
            return "self-equality assertion"
    return None


def _empty_statement(node: ast.AST) -> bool:
    if isinstance(node, ast.Pass):
        return True
    if isinstance(node, ast.Expr):
        return isinstance(node.value, ast.Constant)
    if isinstance(node, ast.Return):
        return node.value is None or isinstance(node.value, ast.Constant)
    return False


_CHECK_PREFIXES = ("assert", "fail")
_CHECK_CONTEXTS = frozenset({"raises", "warns", "deprecated_call"})


def _warnings_as_errors(node: ast.AST) -> bool:
    """`warnings.simplefilter("error", ...)` / `filterwarnings("error::...")`, also as a
    pytest mark: a matching warning raised by the code under test fails the test."""
    if _call_name(node) not in {"simplefilter", "filterwarnings"} or not node.args:
        return False
    first = node.args[0]
    return isinstance(first, ast.Constant) and str(first.value).startswith("error")


def _direct_check(node: ast.AST) -> bool:
    """A statement or call that can make a test fail on wrong behaviour."""
    if isinstance(node, (ast.Assert, ast.Raise)) or _warnings_as_errors(node):
        return True
    name = _call_name(node)
    return name.lstrip("_").startswith(_CHECK_PREFIXES) or name in _CHECK_CONTEXTS


def _functions(tree: ast.AST) -> list[ast.AST]:
    return [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def checking_helpers(tree: ast.AST) -> set[str]:
    """Names of module functions/methods that check, directly or through another checking helper."""
    calls = {fn.name: {_call_name(node) for node in ast.walk(fn)} - {""} for fn in _functions(tree)}
    helpers = {fn.name for fn in _functions(tree) if any(map(_direct_check, ast.walk(fn)))}
    grew = True
    while grew:
        reached = {name for name, called in calls.items() if called & helpers} - helpers
        helpers |= reached
        grew = bool(reached)
    return helpers


def assertion_free_violations(tree: ast.AST) -> list[str]:
    """Tests that contain no check at all: no assert, no raises/warns, no checking helper call.

    Such a test passes whatever the code does, so it is tautological by construction.
    """
    helpers = checking_helpers(tree)
    violations = []
    for fn in _functions(tree):
        if not fn.name.startswith("test") or all(map(_empty_statement, fn.body)):
            continue
        if not any(_direct_check(n) or _call_name(n) in helpers for n in ast.walk(fn)):
            violations.append(f"line {fn.lineno}: assertion-free test {fn.name} cannot fail")
    return violations


def tautology_violations(tree: ast.AST) -> list[str]:
    violations = []
    for node in ast.walk(tree):
        violation = _assertion_violation(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test") and all(map(_empty_statement, node.body)):
                violation = "empty test"
        if violation:
            violations.append(f"line {node.lineno}: {violation}")
    return violations


def scan(root: Path) -> tuple[dict[str, int], list[str]]:
    scores, violations = {}, []
    for path in source_paths(root):
        name = path.relative_to(root).as_posix()
        with tokenize.open(path) as stream:
            tree = ast.parse(stream.read(), filename=name)
        scores.update(complexity_scores(tree, name))
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            findings = tautology_violations(tree) + assertion_free_violations(tree)
            violations.extend(f"{name}: {item}" for item in findings)
    return scores, violations


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, encoding="utf-8").stdout


def reference_baseline(root: Path, ref: str) -> dict[str, int]:
    ref = _git(root, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()
    names = _git(root, "ls-tree", "-r", "--name-only", ref).splitlines()
    if BASELINE in names:
        return load_baseline(_git(root, "show", f"{ref}:{BASELINE}"))
    scores = {}
    for name in names:
        path = Path(name)
        if in_scope(path):
            tree = ast.parse(_git(root, "show", f"{ref}:{name}"), filename=name)
            scores.update(complexity_scores(tree, name))
    return {name: score for name, score in scores.items() if score > LIMIT}


def baseline_violations(baseline: dict[str, int], reference: dict[str, int]) -> list[str]:
    return [f"{name}: baseline debt {score} exceeds reference {reference.get(name, LIMIT)}"
            for name, score in baseline.items() if score > reference.get(name, LIMIT)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--base-ref", help="Git revision protecting the baseline against added debt")
    args = parser.parse_args(argv)
    try:
        baseline = load_baseline((args.root / BASELINE).read_text(encoding="utf-8"))
        scores, violations = scan(args.root)
        violations.extend(complexity_violations(scores, baseline))
        if args.base_ref:
            violations.extend(baseline_violations(baseline, reference_baseline(args.root, args.base_ref)))
    except (OSError, SyntaxError, ValueError, subprocess.CalledProcessError) as error:
        print(f"QUALITY ERROR: {error}")
        return 1
    print(f"Radon ceiling={LIMIT}; scope={SCOPE_LABEL}")
    print(f"Legacy debt: {len(baseline)} functions above {LIMIT}; NOT compliant, ratchet exceptions only.")
    for name, score in sorted(baseline.items()):
        print(f"DEBT {name}={score}")
    for violation in violations:
        print(f"REJECT {violation}")
    print("QUALITY FAILED" if violations else "QUALITY PASSED (legacy debt remains)" if baseline else "QUALITY PASSED")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
