"""Сводка по набору деталей."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from math import sqrt
from statistics import fmean, median

import numpy as np

from cadforge.executor.pool import Evaluation
from cadforge.metrics.types import Comparison

_MIN_IOU = 0.9999
_MAX_VOLUME_ERROR = 5e-4
_MAX_BBOX_ERROR = 1e-3
_BOOTSTRAP = 2000


def is_exact(comparison: Comparison) -> bool:
    """Деталь практически совпала с эталоном.

    Порог IoU измерен на 984 разных ответах: у верных деталей расхождение с эталоном 0, у ошибочных
    от 1.2e-4. Прежний порог 0.99 пропускал отверстия нужного размера не на своём месте: объём у
    такой детали верный, а IoU около 0.993.
    """
    return (
        comparison.iou_aligned >= _MIN_IOU
        and abs(comparison.volume_ratio - 1) <= _MAX_VOLUME_ERROR
        and comparison.relative_bbox_error <= _MAX_BBOX_ERROR
    )


def _proportion_interval(values: list[float]) -> list[float]:
    """95 % интервал Уилсона для доли. В отличие от бутстрепа верен и при нуле успехов."""
    n, p, z = len(values), fmean(values), 1.96
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return [max(0.0, center - half), min(1.0, center + half)]


def _mean_interval(values: list[float]) -> list[float]:
    """95 % доверительный интервал среднего, бутстреп с фиксированным seed."""
    data = np.array(values, dtype=float)
    picks = np.random.default_rng(0).integers(0, len(data), (_BOOTSTRAP, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def exact_metrics(flags: Sequence[bool]) -> tuple[float, list[float]]:
    """Доля точных деталей и её 95 % интервал."""
    values = [float(flag) for flag in flags]
    return fmean(values), _proportion_interval(values)


def summarize(evaluations: Sequence[Evaluation]) -> dict:
    """Метрики по набору.

    IoU усредняется по всем деталям, неудачи считаются нулём: иначе модель, которая решает
    только лёгкие случаи, выглядела бы лучше. Chamfer и габариты для неудачи не определены,
    поэтому это медианы по сравнённым деталям, а n_compared показывает, сколько их.
    """
    if not evaluations:
        raise ValueError("пустой набор")
    n = len(evaluations)
    compared = [e.comparison for e in evaluations if e.comparison is not None]
    per_part = {
        "exact_rate": [
            float(e.comparison is not None and is_exact(e.comparison)) for e in evaluations
        ],
        "valid_rate": [float(e.execution.ok) for e in evaluations],
        "mean_iou_aligned": [
            e.comparison.iou_aligned if e.comparison else 0.0 for e in evaluations
        ],
    }
    return {
        "n": n,
        "execution_rate": sum(e.execution.executed for e in evaluations) / n,
        "valid_rate": fmean(per_part["valid_rate"]),
        "exact_rate": fmean(per_part["exact_rate"]),
        "mean_iou": sum(c.iou for c in compared) / n,
        "mean_iou_aligned": fmean(per_part["mean_iou_aligned"]),
        "ci95": {
            "exact_rate": _proportion_interval(per_part["exact_rate"]),
            "valid_rate": _proportion_interval(per_part["valid_rate"]),
            "mean_iou_aligned": _mean_interval(per_part["mean_iou_aligned"]),
        },
        "n_compared": len(compared),
        "n_comparison_errors": sum(e.comparison_error is not None for e in evaluations),
        "mean_iou_aligned_compared": fmean(c.iou_aligned for c in compared) if compared else None,
        "median_chamfer": median(c.chamfer for c in compared) if compared else None,
        "median_max_bbox_error_mm": (
            median(c.max_bbox_error_mm for c in compared) if compared else None
        ),
        "statuses": dict(Counter(e.execution.status.value for e in evaluations)),
    }
