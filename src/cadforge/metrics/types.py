"""Типы метрик. Модуль лёгкий: не импортирует CadQuery."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Comparison:
    """Сравнение детали с эталоном.

    Положение в пространстве не учитывается: центры габаритов совмещаются. Масштаб учитывается
    всегда. Все поля, кроме iou, считаются после лучшего из 24 поворотов на 90°.
    """

    iou: float  # без поворота, только совмещение центров
    iou_aligned: float
    chamfer: float  # доля диагонали эталона, 0 = совпадение
    bbox_error_mm: tuple[float, float, float]  # |ошибка| по осям эталона
    volume_ratio: float  # объём детали / объём эталона
    relative_bbox_error: float  # наибольшая ошибка габарита в долях диагонали эталона

    @property
    def max_bbox_error_mm(self) -> float:
        return max(self.bbox_error_mm)

    @classmethod
    def from_dict(cls, data: dict) -> Comparison:
        return cls(**data | {"bbox_error_mm": tuple(data["bbox_error_mm"])})
