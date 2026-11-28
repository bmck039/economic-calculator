"""The naming rules in STYLE.md that a machine can check.

Every name the code defines (variables, parameters, functions, classes, attributes set on
objects, loop and comprehension targets, import aliases) is split at underscores and
digits. Each word of five letters or fewer must be in tests/vocabulary.txt: English
words, plus the abbreviations in STYLE.md's glossary. Abbreviations hide in short
words, so longer words are left to review. Single letters are allowed only where STYLE.md
1.4 allows them, as the `n_` ("number of") prefix and as the `_t` (year index) suffix.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [
    "app.py",
    "run.py",
    "build_econ_dataset.py",
    "econsim",
    "econdata",
    "ui",
    "tools",
    "tests",
]
VOCABULARY = ROOT / "tests" / "vocabulary.txt"
SHORT_NAMES = {"i", "j", "k", "t", "x", "y", "e", "_", "df", "np", "pd", "st", "cst"}
CHECKED_LENGTH = 5  # longer words are left to review
# Names fixed from outside: Plan / Earner fields are encoded in shared links and saved
# settings (STYLE.md 4); pytest fixtures and pandas' DataFrame.attrs are library names.
CONTRACT_NAMES = {"portfolio_wealth_k", "tmp_path", "monkeypatch", "capsys", "attrs"}


def python_files() -> list[Path]:
    files = []
    for source in SOURCES:
        path = ROOT / source
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return files


def defined_names(tree: ast.AST) -> set[str]:
    """Every name the module binds itself (not names it only uses)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            names.add(node.attr)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.alias) and node.asname:
            names.add(node.asname)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def words(name: str) -> list[str]:
    """`rent_index_2015` -> ['rent', 'index']; `iso3` -> ['iso3']."""
    return re.findall("|".join(GLUED) + "|[a-z]+", name.lower())


GLUED = {"iso3", "iso2", "le65"}  # glossary entries that contain a digit


def unknown_words(name: str, vocabulary: set[str]) -> list[str]:
    if name in SHORT_NAMES or name in CONTRACT_NAMES or name.startswith("__"):
        return []
    found = words(name)
    letters = [
        word
        for position, word in enumerate(found)
        if len(word) == 1
        and not (word == "n" and position == 0)
        and not (word == "t" and position > 0)
        and not (word == "a" and len(found) > 1)  # the article, in a phrase
    ]
    return letters + [
        word for word in found if 1 < len(word) <= CHECKED_LENGTH and word not in vocabulary
    ]


def violations() -> dict[str, list[str]]:
    vocabulary = {
        line.strip() for line in VOCABULARY.read_text().splitlines() if line and line[0] != "#"
    }
    found: dict[str, list[str]] = {}
    for path in python_files():
        names = defined_names(ast.parse(path.read_text()))
        bad = sorted(n for n in names if unknown_words(n, vocabulary))
        if bad:
            found[str(path.relative_to(ROOT))] = bad
    return found


def test_names_use_words_or_the_glossary():
    found = violations()
    report = "\n".join(f"{path}: {', '.join(names)}" for path, names in found.items())
    assert not found, (
        "Names with abbreviations or single letters (see STYLE.md 1.3-1.4); spell the word "
        "out, or add a real word to tests/vocabulary.txt:\n" + report
    )
