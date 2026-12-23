"""Сводка по набору деталей."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from statistics import fmean, median

from cadforge.executor.pool import Evaluation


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
    return {
        "n": n,
        "execution_rate": sum(e.execution.executed for e in evaluations) / n,
        "valid_rate": sum(e.execution.ok for e in evaluations) / n,
        "mean_iou": sum(c.iou for c in compared) / n,
        "mean_iou_aligned": sum(c.iou_aligned for c in compared) / n,
        "n_compared": len(compared),
        "n_comparison_errors": sum(e.comparison_error is not None for e in evaluations),
        "mean_iou_aligned_compared": fmean(c.iou_aligned for c in compared) if compared else None,
        "median_chamfer": median(c.chamfer for c in compared) if compared else None,
        "median_max_bbox_error_mm": (
            median(c.max_bbox_error_mm for c in compared) if compared else None
        ),
        "statuses": dict(Counter(e.execution.status.value for e in evaluations)),
    }
