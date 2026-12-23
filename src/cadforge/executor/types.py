"""Типы исполнителя. Модуль лёгкий: не импортирует CadQuery."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path

import yaml


class Status(StrEnum):
    OK = "ok"
    SYNTAX_ERROR = "syntax_error"
    FORBIDDEN = "forbidden"  # запрещённый импорт, файл, сеть и т. п.
    RUNTIME_ERROR = "runtime_error"  # исключение Python или CAD-ядра
    NO_RESULT = "no_result"  # нет переменной result с CAD-объектом
    EMPTY = "empty"  # код отработал, но твёрдого тела нет
    INVALID = "invalid"  # тело есть, но геометрия невалидна
    TIMEOUT = "timeout"
    MEMORY = "memory"
    CRASH = "crash"  # процесс упал (например, segfault ядра)
    INTERNAL_ERROR = "internal_error"  # сбой исполнителя, а не кода модели


EXECUTED = frozenset({Status.OK, Status.EMPTY, Status.INVALID})


@dataclass(frozen=True)
class Limits:
    timeout_s: float = 10.0
    memory_mb: int = 2048
    max_code_chars: int = 20_000
    max_dimension_mm: float = 10_000.0
    min_volume_mm3: float = 1e-6

    def __post_init__(self) -> None:
        for field in fields(self):
            if getattr(self, field.name) <= 0:
                raise ValueError(f"{field.name} должно быть больше нуля")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Limits:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ExecutionResult:
    status: Status
    error: str | None = None
    seconds: float = 0.0
    volume_mm3: float | None = None
    bbox_mm: tuple[float, float, float] | None = None
    n_solids: int | None = None
    step_path: Path | None = None
    stl_path: Path | None = None

    @property
    def ok(self) -> bool:
        """Код исполнился и дал валидное твёрдое тело."""
        return self.status is Status.OK

    @property
    def executed(self) -> bool:
        """Код отработал без ошибок, даже если геометрия плохая."""
        return self.status in EXECUTED
