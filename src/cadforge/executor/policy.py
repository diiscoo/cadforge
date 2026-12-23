"""Статическая проверка кода до запуска.

Это первый слой защиты, а не единственный: он быстро отсекает явно запрещённое
и даёт понятную ошибку. Дальше идут урезанные builtins, audit hook и песочница ОС.
"""

from __future__ import annotations

import ast

ALLOWED_MODULES = frozenset({"cadquery", "math"})

# Подмодули cadquery открывают путь к os, sys и файлам.
_BLOCKED_ATTRIBUTES = frozenset(
    {
        *("assembly", "cq", "exporters", "importers", "occ_impl", "plugins"),
        *("sketch", "types", "units", "utils", "hull"),
        *("save", "load", "toSvg", "wrapped"),
    }
)
_BLOCKED_PREFIXES = ("_", "export", "import", "gi_", "cr_", "ag_", "f_", "tb_", "func_")


class PolicyError(Exception):
    """Код нарушает правила песочницы."""


def _attribute_blocked(name: str) -> bool:
    return name in _BLOCKED_ATTRIBUTES or name.startswith(_BLOCKED_PREFIXES)


def _violation(node: ast.AST) -> str | None:
    match node:
        case ast.Import(names=names):
            for alias in names:
                if alias.name not in ALLOWED_MODULES:
                    return f"импорт '{alias.name}' запрещён"
        case ast.ImportFrom(module=module, names=names, level=level):
            if level or module not in ALLOWED_MODULES:
                return f"импорт из '{module or '.'}' запрещён"
            for alias in names:
                if alias.name == "*" or _attribute_blocked(alias.name):
                    return f"импорт '{module}.{alias.name}' запрещён"
        case ast.Attribute(attr=attr, ctx=ctx):
            # Запись в атрибут позволила бы подменить методы CadQuery,
            # например Shape.Volume, и обмануть проверку геометрии.
            if not isinstance(ctx, ast.Load):
                return f"запись в атрибут '{attr}' запрещена"
            if _attribute_blocked(attr):
                return f"атрибут '{attr}' запрещён"
        case ast.Name(id=name) if name.startswith("__"):
            return f"имя '{name}' запрещено"
    return None


def compile_checked(code: str):
    """Разбирает и компилирует код. Бросает SyntaxError или PolicyError."""
    try:
        tree = ast.parse(code, filename="<cad>")
        for node in ast.walk(tree):
            if message := _violation(node):
                raise PolicyError(f"строка {getattr(node, 'lineno', '?')}: {message}")
        return compile(tree, "<cad>", "exec")
    except (ValueError, RecursionError, MemoryError) as exc:
        # Нулевые байты или слишком глубокая вложенность.
        raise SyntaxError(f"код не разобрать: {type(exc).__name__}") from exc
