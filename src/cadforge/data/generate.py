"""Создаёт процедурный датасет: `python -m cadforge.data.generate`.

Каждая деталь исполняется, проверяется и попадает в data/generated/<version>/<split>.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from cadforge.data.draft import Draft
from cadforge.data.families import FAMILIES
from cadforge.data.splits import assign_splits, descriptor, near_any, near_groups
from cadforge.data.testset import load_testset
from cadforge.executor import CadExecutor, ExecutionResult

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ("train", "val", "test", "test_ood")
_BBOX_TOL_MM = 2e-3


@dataclass(frozen=True)
class DataConfig:
    version: str
    seed: int
    parts_per_family: int
    prompts_per_part: int
    val_fraction: float
    test_fraction: float
    ood_families: list[str]
    near_duplicate_tolerance: float

    def __post_init__(self) -> None:
        if unknown := set(self.ood_families) - set(FAMILIES):
            raise ValueError(f"неизвестные семейства: {sorted(unknown)}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> DataConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class _Part:
    id: str
    draft: Draft
    prompts: list[tuple[str, str]]
    code: str
    result: ExecutionResult


def make_drafts(config: DataConfig) -> list[tuple[str, Draft, list[tuple[str, str]]]]:
    """Черновики деталей. Каждая зависит только от seed, семейства и номера."""
    drafts = []
    for name, build in FAMILIES.items():
        for index in range(config.parts_per_family):
            draft = build(random.Random(f"{config.seed}/{name}/{index}"))
            prompts = draft.prompts(config.prompts_per_part)
            drafts.append((f"{name}_{index:04d}", draft, prompts))
    return drafts


def rejection(draft: Draft, result: ExecutionResult) -> str | None:
    """Причина, по которой деталь не годится, или None."""
    if not result.ok:
        return result.status.value
    if result.n_solids != 1:
        return "several_solids"
    if any(abs(a - b) > _BBOX_TOL_MM for a, b in zip(result.bbox_mm, draft.bbox, strict=True)):
        return "unexpected_bbox"
    return None


def _descriptors(results: list[ExecutionResult]) -> np.ndarray:
    return np.array([descriptor(r.bbox_mm, r.volume_mm3) for r in results])


def _row(part: _Part) -> dict:
    return {
        "id": part.id,
        "family": part.draft.family,
        "prompts": [{"style": style, "text": text} for style, text in part.prompts],
        "code": part.code,
        "params": part.draft.params,
        "volume_mm3": round(part.result.volume_mm3, 4),
        "bbox_mm": [round(x, 4) for x in part.result.bbox_mm],
    }


def generate(config: DataConfig, out_dir: Path, workers: int) -> dict:
    """Генерирует датасет и возвращает манифест."""
    rejected: Counter[str] = Counter()
    unique: dict[str, tuple] = {}
    for part_id, draft, prompts in make_drafts(config):
        code = draft.code()
        if code in unique:
            rejected["duplicate_code"] += 1
        else:
            unique[code] = (part_id, draft, prompts)

    with CadExecutor(workers=workers) as executor:
        testset = executor.execute_many([part.code for part in load_testset()])
        if broken := [r.error for r in testset if not r.ok]:
            raise ValueError(f"в тестовом наборе есть нерабочие детали: {broken}")
        parts = []
        results = executor.execute_many(list(unique))
        for (code, (part_id, draft, prompts)), result in zip(unique.items(), results, strict=True):
            if reason := rejection(draft, result):
                rejected[reason] += 1
            else:
                parts.append(_Part(part_id, draft, prompts, code, result))

        tolerance = config.near_duplicate_tolerance
        points = _descriptors([p.result for p in parts])
        leaked = near_any(points, _descriptors(testset), tolerance)
        rejected["similar_to_testset"] += int(leaked.sum())
        parts = [p for p, bad in zip(parts, leaked, strict=True) if not bad]
        points = points[~leaked]

        splits = assign_splits(
            [p.draft.family for p in parts],
            near_groups(points, tolerance),
            ood_families=set(config.ood_families),
            val_fraction=config.val_fraction,
            test_fraction=config.test_fraction,
            seed=config.seed,
        )
        rejected["similar_to_ood"] += splits.count(None)
        manifest = _write(config, parts, splits, out_dir)
    manifest["rejected"] = dict(sorted(rejected.items()))
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def write_rows(path: Path, rows: list[dict]) -> str:
    """Пишет JSONL и возвращает sha256 файла."""
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _write(config: DataConfig, parts: list[_Part], splits: list, out_dir: Path) -> dict:
    # Пишем только свои файлы: чужое в папке не трогаем.
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"config": vars(config), "cadquery": version("cadquery"), "splits": {}}
    for split in SPLITS:
        chosen = [p for p, s in zip(parts, splits, strict=True) if s == split]
        path = out_dir / f"{split}.jsonl"
        manifest["splits"][split] = {
            "parts": len(chosen),
            "prompts": sum(len(p.prompts) for p in chosen),
            "sha256": write_rows(path, [_row(p) for p in chosen]),
            "families": dict(sorted(Counter(p.draft.family for p in chosen).items())),
        }
        if split != "train":  # эталоны для оценки; для train их строит сам код
            steps = out_dir / "step" / split
            steps.mkdir(parents=True, exist_ok=True)
            for part in chosen:
                shutil.copy(part.result.step_path, steps / f"{part.id}.step")
    return manifest


def load_split(name: str, version: str = "v1", root: Path = ROOT / "data" / "generated"):
    """Строки одного сплита."""
    if name not in (*SPLITS, "val_combo", "test_combo"):
        raise ValueError(f"нет сплита {name}")
    with (root / version / f"{name}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs" / "data.yaml", type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    config = DataConfig.from_yaml(args.config)
    out_dir = ROOT / "data" / "generated" / config.version
    manifest = generate(config, out_dir, args.workers)
    summary = {k: (v["parts"], v["prompts"]) for k, v in manifest["splits"].items()}
    print(json.dumps({"splits (parts, prompts)": summary, "rejected": manifest["rejected"]}))


if __name__ == "__main__":
    main()
