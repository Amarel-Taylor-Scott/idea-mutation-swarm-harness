"""Mechanical conformance gates: ZeroHardcodedValuesAstGate, DomainAgnosticNamingGate, and typography checks."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "idea_swarm"
CONFIG_DIR = ROOT / "config"

ALLOWED_IDENTITY_NUMBERS = {0, 1, -1, 0.0, 1.0}
BANNED_INDUSTRY_TOKENS = (
    "real_estate",
    "realestate",
    "mortgage",
    "parcel_permit",
    "healthcare",
    "hospitality",
    "fintech",
    "ecommerce",
    "plumbing",
    "hvac",
    "roofing",
    "dental",
    "veterinary",
)


def test_zero_hardcoded_values_ast_gate() -> None:
    """Every numeric literal in operational logic under src/idea_swarm/ must be an algebraic identity (0, 1, -1)."""
    violations = []
    for py_file in sorted(SRC_DIR.glob("*.py")):
        if py_file.name == "cli.py":
            # cli.py only constructs Path(__file__).resolve().parents[2] for default repo root
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if node.value not in ALLOWED_IDENTITY_NUMBERS:
                    violations.append(f"{py_file.name}:{node.lineno} hardcoded numeric literal {node.value!r}")
    assert not violations, "ZeroHardcodedValuesAstGate failed:\n" + "\n".join(violations)


def test_domain_agnostic_naming_gate() -> None:
    """Filenames, JSON schema IDs, and Python class/function definitions must remain strictly domain-agnostic."""
    violations = []
    for path in list(SRC_DIR.rglob("*")) + list(CONFIG_DIR.rglob("*")):
        low_name = path.name.lower()
        for bad in BANNED_INDUSTRY_TOKENS:
            if bad in low_name:
                violations.append(f"Banned industry filename token '{bad}' in {path}")
        if path.suffix == ".py":
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    sym = node.name.lower()
                    for bad in BANNED_INDUSTRY_TOKENS:
                        if bad in sym:
                            violations.append(f"Banned industry symbol '{node.name}' in {path.name}:{node.lineno}")
        elif path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            sid = str(data.get("schema_id") or "").lower()
            for bad in BANNED_INDUSTRY_TOKENS:
                if bad in sid:
                    violations.append(f"Banned industry schema_id '{sid}' in {path.name}")
    assert not violations, "DomainAgnosticNamingGate failed:\n" + "\n".join(violations)


def test_zero_em_dashes_and_local_path_leaks() -> None:
    """Repository files must contain zero em/en dashes and zero workstation home paths or secret tokens."""
    secret_re = re.compile(r"(/home/[a-z0-9_.-]+/|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|127\.0\.0\.1:11434)")
    violations = []
    for path in ROOT.rglob("*"):
        if any(part in (".git", "__pycache__", ".pytest_cache") for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in (".py", ".md", ".json", ".jsonl", ".txt", ".toml", ".yml"):
            txt = path.read_text(encoding="utf-8", errors="ignore")
            if "\u2014" in txt or "\u2013" in txt:
                violations.append(f"Em/en dash found in {path.relative_to(ROOT)}")
            if secret_re.search(txt):
                violations.append(f"Leak pattern found in {path.relative_to(ROOT)}")
    assert not violations, "Hygiene gate failed:\n" + "\n".join(violations)
