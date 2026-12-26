"""Награда для GRPO: формат + исполнимость + геометрия.

Каждая часть лежит в [0, 1], итог это взвешенное среднее включённых частей. Наборы частей для
сравнения описаны в STAGES: каждый следующий добавляет одну.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from cadforge.executor import CadExecutor, Evaluation
from cadforge.metrics.summary import is_exact
from cadforge.metrics.types import Comparison
from cadforge.prompts import extract_code

WEIGHTS = {"format": 0.1, "valid": 0.2, "iou": 0.4, "chamfer": 0.15, "bbox": 0.15}
STAGES = {
    "exec": ("format", "valid"),
    "iou": ("format", "valid", "iou"),
    "chamfer": ("format", "valid", "iou", "chamfer"),
    "bbox": ("format", "valid", "iou", "chamfer", "bbox"),
}
_ONE_BLOCK = re.compile(r"\s*```python\n(?:(?!```).)+\n```\s*", re.DOTALL)


def iou_score(iou: float) -> float:
    """Логарифмическая шкала: 0.9 -> 0.25, 0.99 -> 0.5, 0.9999 -> 1.

    Пластина с забытым отверстием имеет IoU около 0.99. На обычной шкале она почти не
    отличалась бы от верной, и пропускать отверстия было бы выгодно.
    """
    return min(1.0, -math.log10(max(1.0 - iou, 1e-12)) / 4) if iou > 0 else 0.0


def chamfer_score(chamfer: float) -> float:
    """До 1 % диагонали это шум выборки точек, а не ошибка модели."""
    return min(1.0, max(0.0, (0.1 - chamfer) / 0.09))


def bbox_score(error: float) -> float:
    """Ошибка габарита в долях диагонали: 1 % -> 0.61, 5 % -> 0.08."""
    return math.exp(-error / 0.02)


@dataclass(frozen=True)
class Scored:
    reward: float
    parts: dict[str, float]
    status: str
    exact: bool
    error: str | None = None  # ошибка кода или сравнения


def score(answer: str, evaluation: Evaluation, stage: str) -> Scored:
    comparison: Comparison | None = evaluation.comparison
    # Не сравнилось с эталоном: такой геометрии не доверяем, хотя код и отработал.
    valid = evaluation.execution.ok and evaluation.comparison_error is None
    parts = {
        "format": float(_ONE_BLOCK.fullmatch(answer) is not None),
        "valid": float(valid),
        "iou": iou_score(comparison.iou_aligned) if comparison else 0.0,
        "chamfer": chamfer_score(comparison.chamfer) if comparison else 0.0,
        "bbox": bbox_score(comparison.relative_bbox_error) if comparison else 0.0,
    }
    used = STAGES[stage]
    reward = sum(WEIGHTS[k] * parts[k] for k in used) / sum(WEIGHTS[k] for k in used)
    exact = comparison is not None and is_exact(comparison)
    error = evaluation.execution.error or evaluation.comparison_error
    return Scored(reward, parts, str(evaluation.execution.status), exact, error)


class RewardModel:
    """Считает награду за ответы. Эталоны строит один раз и держит на диске."""

    def __init__(self, executor: CadExecutor, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"нет набора наград {stage}, есть {sorted(STAGES)}")
        self.executor, self.stage = executor, stage
        self._references: dict[str, object] = {}

    def __call__(self, answers: list[str], references: list[str]) -> list[Scored]:
        new = [code for code in dict.fromkeys(references) if code not in self._references]
        for code, result in zip(new, self.executor.execute_many(new), strict=True):
            if not result.ok:
                raise RuntimeError(f"эталон не построился: {result.error}")
            self._references[code] = result.step_path
        pairs = [
            (extract_code(a), self._references[r]) for a, r in zip(answers, references, strict=True)
        ]
        # Почти половина ответов на одну задачу совпадает дословно: считаем их один раз.
        unique = list(dict.fromkeys(pairs))
        evaluations = dict(zip(unique, self.executor.evaluate_many(unique), strict=True))
        return [score(a, evaluations[p], self.stage) for a, p in zip(answers, pairs, strict=True)]
