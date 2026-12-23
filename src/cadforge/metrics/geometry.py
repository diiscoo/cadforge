"""Расчёт метрик. Вызывается внутри рабочего процесса исполнителя."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import cadquery as cq
import manifold3d
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ANGULAR_TOL = 0.1
_RELATIVE_TOL = 1e-3
# Поворот принимаем, только если он заметно лучше: иначе симметричные детали
# поворачивались бы из-за шума.
_MIN_GAIN = 1e-4


def mesh_tolerance(bbox: tuple[float, float, float]) -> float:
    """Точность сетки пропорциональна размеру детали."""
    return math.hypot(*bbox) * _RELATIVE_TOL


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Убирает треугольники нулевой площади.

    Ядро создаёт их в полюсах сфер и на скруглённых углах. Без очистки валидная деталь
    выглядит незамкнутой.
    """
    mesh.update_faces(mesh.nondegenerate_faces())
    return mesh


def _axis_rotations() -> list[np.ndarray]:
    """24 поворота, переводящие оси в оси. Первый — тождественный."""
    rotations = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            matrix[range(3), order] = signs
            if np.linalg.det(matrix) > 0:
                rotations.append(matrix)
    return rotations


ROTATIONS = _axis_rotations()


class _Part:
    """Деталь из STEP с центром габаритов в начале координат."""

    def __init__(self, path: Path) -> None:
        solids = cq.importers.importStep(str(path)).solids().vals()
        # Исполнитель уже объединил пересекающиеся тела.
        self.shape = solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)
        box = self.shape.BoundingBox()  # до построения сетки
        self.dims = np.array([box.xlen, box.ylen, box.zlen])
        self.center = np.array([box.center.x, box.center.y, box.center.z])
        self.volume = self.shape.Volume()

    def build_mesh(self, tolerance: float) -> None:
        vertices, faces = self.shape.tessellate(tolerance, ANGULAR_TOL)
        points = np.array([v.toTuple() for v in vertices]) - self.center
        self.mesh = clean_mesh(trimesh.Trimesh(points, faces))
        self.solid = manifold3d.Manifold(
            manifold3d.Mesh(
                np.asarray(self.mesh.vertices, dtype=np.float32),
                np.asarray(self.mesh.faces, dtype=np.uint32),
            )
        )
        if self.solid.status() != manifold3d.Error.NoError or self.solid.volume() <= 0:
            raise ValueError(f"сетка непригодна для IoU: {self.solid.status()}")


def _iou(candidate: _Part, reference: _Part, rotation: np.ndarray) -> float:
    moved = candidate.solid.transform(np.hstack([rotation, np.zeros((3, 1))]))
    common = (moved ^ reference.solid).volume()
    total = candidate.solid.volume() + reference.solid.volume() - common
    return float(np.clip(common / total, 0.0, 1.0))


def _iou_upper_bound(candidate: _Part, reference: _Part, rotation: np.ndarray) -> float:
    """Верхняя оценка IoU по габаритам: позволяет не считать заведомо плохие повороты."""
    a, b = candidate.solid.volume(), reference.solid.volume()
    overlap = np.prod(np.minimum(np.abs(rotation) @ candidate.dims, reference.dims))
    common = min(a, b, overlap * 1.01)
    return common / (a + b - common)


def _best_rotation(candidate: _Part, reference: _Part) -> tuple[np.ndarray, float, float]:
    initial = best = _iou(candidate, reference, ROTATIONS[0])
    best_rotation = ROTATIONS[0]
    for rotation in ROTATIONS[1:]:
        if _iou_upper_bound(candidate, reference, rotation) <= best + _MIN_GAIN:
            continue
        value = _iou(candidate, reference, rotation)
        if value > best + _MIN_GAIN:
            best, best_rotation = value, rotation
    return best_rotation, initial, best


def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Среднее расстояние до ближайшей точки, усреднённое по двум направлениям."""
    to_b, _ = cKDTree(b).query(a)
    to_a, _ = cKDTree(a).query(b)
    return float((to_b.mean() + to_a.mean()) / 2)


def compare_steps(candidate_path: Path, reference_path: Path, *, n_points: int, seed: int) -> dict:
    """Сравнивает две детали из STEP. Поля описаны в metrics.types.Comparison."""
    candidate, reference = _Part(candidate_path), _Part(reference_path)
    candidate.build_mesh(mesh_tolerance(tuple(candidate.dims)))
    reference.build_mesh(mesh_tolerance(tuple(reference.dims)))
    rotation, iou, iou_aligned = _best_rotation(candidate, reference)

    points_a, _ = trimesh.sample.sample_surface(candidate.mesh, n_points, seed=seed)
    points_b, _ = trimesh.sample.sample_surface(reference.mesh, n_points, seed=seed)
    diagonal = float(np.linalg.norm(reference.dims))
    bbox_error = np.abs(np.abs(rotation) @ candidate.dims - reference.dims)
    return {
        "iou": iou,
        "iou_aligned": iou_aligned,
        "chamfer": _chamfer(np.asarray(points_a) @ rotation.T, np.asarray(points_b)) / diagonal,
        "bbox_error_mm": bbox_error.tolist(),
        "volume_ratio": candidate.volume / reference.volume,
        "relative_bbox_error": float(bbox_error.max()) / diagonal,
    }
