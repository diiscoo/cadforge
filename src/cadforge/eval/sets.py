"""Наборы для оценки."""

from __future__ import annotations

from dataclasses import dataclass

from cadforge.data.generate import load_split
from cadforge.data.testset import load_testset

# Набор -> (версия данных, сплит). В combo сочетания элементов, которых нет в обучении: по
# val_combo выбираем модель, test_combo только для отчёта.
GENERATED = {
    "val": ("v1", "val"),
    "test": ("v1", "test"),
    "test_ood": ("v1", "test_ood"),
    "val_combo": ("mix-v1", "val_combo"),
    "test_combo": ("mix-v1", "test_combo"),
    # Детали с 5–8 элементами: по val_hard настраиваем GRPO, test_hard только для отчёта.
    "val_hard": ("mix-hard-v1", "val_combo"),
    "test_hard": ("mix-hard-v1", "test_combo"),
}
SETS = (*GENERATED, "testset")


@dataclass(frozen=True)
class EvalItem:
    id: str
    category: str
    prompt: str
    code: str  # эталон


def load_set(name: str, allow_draft: bool = False) -> list[EvalItem]:
    """Детали набора. У сгенерированных берётся первое из описаний."""
    if name not in SETS:
        raise ValueError(f"нет набора {name}, есть {SETS}")
    if name == "testset":
        parts = load_testset()
        drafts = sum(p.status == "draft" for p in parts)
        if drafts and not allow_draft:
            raise ValueError(f"в тестовом наборе {drafts} непроверенных деталей (--allow-draft)")
        return [EvalItem(p.id, p.category, p.prompt, p.code) for p in parts]
    version, split = GENERATED[name]
    return [
        EvalItem(r["id"], r["family"], r["prompts"][0]["text"], r["code"])
        for r in load_split(split, version)
    ]


def subsample(items: list[EvalItem], limit: int | None) -> list[EvalItem]:
    """Равномерная выборка: детали отсортированы по семействам, первые N взяли бы одно."""
    if limit is None or limit >= len(items):
        return items
    return [items[i * len(items) // limit] for i in range(limit)]


def load_shots(ids: list[str]) -> list[tuple[str, str]]:
    """Примеры для few-shot, только из train."""
    if not ids:
        return []
    rows = {r["id"]: r for r in load_split("train")}
    if missing := [i for i in ids if i not in rows]:
        raise ValueError(f"нет в train: {missing}")
    return [(rows[i]["prompts"][0]["text"], rows[i]["code"]) for i in ids]
