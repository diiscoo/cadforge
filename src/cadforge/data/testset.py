"""Тестовый набор из 50 инженерных деталей. Не используется в обучении."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

TESTSET_PATH = Path(__file__).resolve().parents[3] / "data" / "testset" / "parts.yaml"
STATUSES = ("draft", "checked", "approved")


@dataclass(frozen=True)
class TestPart:
    __test__ = False  # чтобы pytest не принял класс за тест

    id: str
    category: str
    status: str
    prompt: str
    prompt_ru: str
    code: str


def load_testset(path: Path = TESTSET_PATH) -> list[TestPart]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    parts = [TestPart(**item) for item in data["parts"]]
    if len({part.id for part in parts}) != len(parts):
        raise ValueError("id деталей повторяются")
    if wrong := [part.id for part in parts if part.status not in STATUSES]:
        raise ValueError(f"неизвестный статус у {wrong}")
    return parts
