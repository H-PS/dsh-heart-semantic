"""Offline Python source audit and original-turn preservation probe for S90."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
_CREDENTIAL = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|access_?key|auth_?token|access_?token|token|password|passwd|secret|"
    r"authorization|private_?key)$", re.I)
_PROVIDER = re.compile(
    r"(?:^|[./])(?:openai|pirten|anthropic|deepseek|openrouter|generativelanguage\.google|"
    r"api\.mistral|api\.cohere)(?:[./:]|$)", re.I)
_SDK = {"openai", "anthropic", "pirten", "google.generativeai", "google.genai", "litellm"}
_HTTP = {"get", "post", "put", "patch", "delete", "request", "urlopen", "Request",
         "Client", "AsyncClient", "connect", "send"}
_MUTATORS = {"append", "extend", "insert", "pop", "clear", "remove", "sort",
             "reverse", "update", "setdefault", "__setitem__", "__delitem__"}


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _name(node.value) + "." + node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    return ""


def _literal(node, constants):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id, "")
    if isinstance(node, ast.JoinedStr):
        return "".join(_literal(v, constants) for v in node.values)
    if isinstance(node, ast.FormattedValue):
        return _literal(node.value, constants)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal(node.left, constants) + _literal(node.right, constants)
    return ""


def _root(node):
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return _name(node)


def _secret(name, value, constants):
    if isinstance(value, ast.JoinedStr) and any(
            isinstance(v, ast.FormattedValue) and not _literal(v.value, constants) for v in value.values):
        return False
    literal = _literal(value, constants)
    if not literal or not _CREDENTIAL.search(name.split(".")[-1]):
        return False
    return not literal.startswith(("$", "<", "{"))


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _scope_nodes(tree):
    for child in ast.iter_child_nodes(tree):
        yield child
        if not isinstance(child, _SCOPES):
            yield from _scope_nodes(child)


def _defaults(arguments):
    positional = arguments.posonlyargs + arguments.args
    yield from zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults)
    yield from zip(arguments.kwonlyargs, arguments.kw_defaults)


def _turn_alias(loop, inputs):
    target, iterable = loop.target, loop.iter
    if (isinstance(iterable, ast.Call) and _name(iterable.func) == "enumerate" and iterable.args
            and isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == 2):
        target, iterable = target.elts[1], iterable.args[0]
    if _root(iterable) in inputs and isinstance(target, ast.Name):
        inputs.add(target.id)


def _inspect(tree, aliases=None, constants=None, inputs=None):
    findings = set()
    aliases, constants = dict(aliases or {}), dict(constants or {})
    inputs = set(inputs or ("turns", "input_turns"))
    nodes = sorted(_scope_nodes(tree), key=lambda node: getattr(node, "lineno", 0))
    for n in nodes:
        line = getattr(n, "lineno", 0)
        if isinstance(n, _SCOPES):
            findings.update(_inspect(n, aliases, constants, inputs))
        if isinstance(n, ast.arguments):
            for parameter, default in _defaults(n):
                if _secret(parameter.arg, default, constants):
                    findings.add((default.lineno, "hardcoded_credential"))
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for name in n.names:
                module = f"{n.module}.{name.name}" if isinstance(n, ast.ImportFrom) else name.name
                aliases[name.asname or name.name] = name.name
                if any(module == sdk or module.startswith(sdk + ".") for sdk in _SDK):
                    findings.add((line, "llm_sdk"))
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for target in targets:
                name = _name(target)
                if isinstance(target, ast.Subscript):
                    name = _literal(target.slice, constants)
                if _secret(name, n.value, constants):
                    findings.add((line, "hardcoded_credential"))
                if isinstance(target, ast.Name):
                    constants[name] = _literal(n.value, constants)
                    if isinstance(n.value, (ast.Name, ast.Subscript)) and _root(n.value) in inputs:
                        inputs.add(name)
        if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            _turn_alias(n, inputs)
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id in inputs:
            findings.add((line, "turn_mutation"))
        if (isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, (ast.Store, ast.Del))
                and _root(n) in inputs):
            findings.add((line, "turn_mutation"))
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if _secret(_literal(k, constants), v, constants):
                    findings.add((line, "hardcoded_credential"))
        if isinstance(n, ast.keyword) and _secret(n.arg or "", n.value, constants):
            findings.add((line, "hardcoded_credential"))
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if re.search(r"\b(?:sk-|sk-proj-|ghp_)[a-zA-Z0-9_-]{20,}\b|-----BEGIN (?:RSA )?PRIVATE KEY-----",
                         n.value):
                findings.add((line, "hardcoded_credential"))
        if isinstance(n, ast.Call):
            name = _name(n.func).split(".")[-1]
            if isinstance(n.func, ast.Attribute) and name in _MUTATORS and _root(n.func.value) in inputs:
                findings.add((line, "turn_mutation"))
            if aliases.get(name, name) in _HTTP:
                args = [*n.args, *(k.value for k in n.keywords)]
                if any(_PROVIDER.search(_literal(arg, constants)) for arg in args):
                    findings.add((line, "external_llm_endpoint"))
    return sorted(findings)


def scan(root):
    issues = []
    count = 0
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(p in {".git", "__pycache__", "source", "dist"} or p.startswith(".") for p in rel.parts):
            continue
        if path.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
            continue
        if path.is_symlink():
            issues.append(dict(file=rel.as_posix(), line=0, rule="symlink"))
            continue
        count += 1
        try:
            matches = _inspect(ast.parse(path.read_bytes()))
        except (OSError, SyntaxError, ValueError, RecursionError) as exc:
            matches = [(getattr(exc, "lineno", 0), "unscannable_python")]
        issues.extend(dict(file=rel.as_posix(), line=line, rule=rule) for line, rule in matches)
    if not count:
        issues.append(dict(file=".", line=0, rule="no_python_files"))
    return count, issues


def _probe(analyze):
    cases = [
        [{"speaker": "user", "text": "  🎈我喜欢这束花。\n", "meta": {"ids": [1]}}],
        [{"speaker": "user", "text": "小池说：“我没买杯子。”"},
         {"speaker": "peer", "text": "如果明天去呢？\t"}],
    ]
    routes = []
    for turns in cases:
        before = deepcopy(turns)
        try:
            result = analyze(turns, {"mode": "candidate"})
            diagnostics = result["diagnostics"]
            routes.append(diagnostics["selected"])
        except Exception:
            return dict(status="FAIL", reason="probe_error")
        if before != turns:
            return dict(status="FAIL", reason="input_changed")
        if diagnostics.get("input_mutations"):
            return dict(status="FAIL", reason="stage_input_changed")
        if diagnostics["selected"] == "empty":
            return dict(status="FAIL", reason="no_decoder")
    return dict(status="PASS", cases=len(cases), routes=routes)


def audit(root, analyze=None):
    count, findings = scan(Path(root))
    # Regression tests intentionally simulate a lane corrupting its isolated
    # input. Report such probes separately, without exempting credentials or I/O.
    test_probes = [f for f in findings if f["rule"] == "turn_mutation"
                   and "tests" in Path(f["file"]).parts and Path(f["file"]).name.startswith("test_")]
    findings = [f for f in findings if f not in test_probes]
    if findings:
        probe = dict(status="NOT_RUN", reason="static_findings")
    else:
        if analyze is None:
            if __package__ in (None, ""):
                sys.path.insert(0, str(ROOT))
            from s90_lanes.integration.api import analyze_dialogue
            analyze = analyze_dialogue
        probe = _probe(analyze)
    return dict(ok=not findings and probe["status"] == "PASS", files_scanned=count,
                findings=findings, test_mutations=test_probes, input_preservation=probe)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "s90_lanes",
                        help="Python source tree for static scan (probe uses installed facade)")
    args = parser.parse_args(argv)
    report = audit(args.root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
