"""Дедупликация и разбиение без утечек."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def descriptor(bbox_mm: tuple[float, float, float], volume_mm3: float) -> tuple[float, ...]:
    """Логарифмы габаритов (по возрастанию) и объёма: не зависит от поворота на 90°.

    Разность логарифмов примерно равна относительной разнице, поэтому порог 0.01 это 1 %.
    """
    return (*np.log(sorted(bbox_mm)).tolist(), float(np.log(volume_mm3)))


def near_groups(descriptors: np.ndarray, tolerance: float) -> np.ndarray:
    """Номер группы для каждой детали. Почти одинаковые детали всегда в одной группе."""
    pairs = cKDTree(descriptors).query_pairs(tolerance, p=np.inf, output_type="ndarray")
    n = len(descriptors)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def near_any(descriptors: np.ndarray, others: np.ndarray, tolerance: float) -> np.ndarray:
    """Маска деталей, у которых есть почти одинаковая среди others."""
    distance, _ = cKDTree(others).query(descriptors, p=np.inf)
    return distance <= tolerance


def assign_splits(
    families: list[str],
    groups: np.ndarray,
    *,
    ood_families: set[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> list[str | None]:
    """Сплит для каждой детали.

    Семейства из ood_families целиком уходят в test_ood. Остальные делятся группами, доли
    выдерживаются внутри каждого семейства. None — деталь обычного семейства, похожая на
    деталь из test_ood: её выбрасываем.
    """
    result: list[str | None] = [None] * len(families)
    ood_groups = {g for f, g in zip(families, groups, strict=True) if f in ood_families}
    members: dict[int, list[int]] = {}
    for index, (name, group) in enumerate(zip(families, groups, strict=True)):
        if name in ood_families:
            result[index] = "test_ood"
        elif group not in ood_groups:
            members.setdefault(int(group), []).append(index)

    totals = Counter(families[i] for indices in members.values() for i in indices)
    taken: Counter[tuple[str, str]] = Counter()
    order = sorted(members)
    random.Random(seed).shuffle(order)
    for group in order:
        indices = members[group]
        counts = Counter(families[i] for i in indices)
        split = "train"
        for name, fraction in (("val", val_fraction), ("test", test_fraction)):
            if all(taken[name, f] + n <= fraction * totals[f] for f, n in counts.items()):
                split = name
                break
        for f, n in counts.items():
            taken[split, f] += n
        for index in indices:
            result[index] = split
    return result
