"""Приводит чужой код CadQuery к формату проекта."""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from pathlib import Path

_NOISE_CALLS = {"print", "show_object", "show", "display", "debug"}


class NormalizeError(ValueError):
    """Код нельзя привести к нужному формату."""


def _is_noise(node: ast.stmt) -> bool:
    """Вывод на экран, экспорт или одинокое имя: на деталь не влияют."""
    if not isinstance(node, ast.Expr):
        return False
    value = node.value
    if isinstance(value, ast.Name | ast.Constant):
        return True
    if not isinstance(value, ast.Call):
        return False
    if isinstance(value.func, ast.Name):
        return value.func.id in _NOISE_CALLS
    return "exporters" in ast.unparse(value.func)


class _Rename(ast.NodeTransformer):
    def __init__(self, names: dict[str, str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self.names.get(node.id, node.id)
        return node


def normalize_code(code: str, result_name: str = "r") -> str:
    """Убирает комментарии и вывод, переименовывает итоговую переменную в result."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        raise NormalizeError("syntax_error") from exc
    tree.body = [node for node in tree.body if not _is_noise(node)]
    assigned = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    if result_name not in assigned:
        raise NormalizeError("no_result")
    names = {result_name: "result"}
    if "result" in assigned:
        names["result"] = "part"
        if "part" in assigned:
            raise NormalizeError("name_conflict")
    return ast.unparse(_Rename(names).visit(tree)) + "\n"


def format_codes(codes: list[str]) -> list[str]:
    """Форматирует код через ruff: длинные цепочки методов разбиваются по строкам."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / f"{i}.py" for i in range(len(codes))]
        for path, code in zip(paths, codes, strict=True):
            path.write_text(code, encoding="utf-8")
        command = [sys.executable, "-m", "ruff", "format", "--isolated", "--quiet"]
        subprocess.run([*command, "--line-length", "88", tmp], check=True)
        return [path.read_text(encoding="utf-8") for path in paths]
