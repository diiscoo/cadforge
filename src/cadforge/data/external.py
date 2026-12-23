"""Импорт данных CAD-Coder: `python -m cadforge.data.external`.

Скачивает зафиксированную версию файла, приводит код к нашему формату, исполняет его
и оставляет только проверенные примеры в data/generated/<version>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from cadforge.data.generate import ROOT, SPLITS, load_split, write_rows
from cadforge.data.normalize import NormalizeError, format_codes, normalize_code
from cadforge.data.splits import descriptor, near_any, near_groups
from cadforge.data.testset import load_testset
from cadforge.executor import CadExecutor

SOURCE = ROOT / "data" / "external" / "cad-coder" / "cad_data_train_high.json"
_PREFIX = "Please based on the following description"
_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e-?\d+)?")


@dataclass(frozen=True)
class ExternalConfig:
    version: str
    url: str
    revision: str
    sha256: str
    seed: int
    val_fraction: float
    max_chars: int
    near_duplicate_tolerance: float
    max_per_group: int

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExternalConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def fetch(config: ExternalConfig, path: Path = SOURCE) -> list[dict]:
    """Скачивает файл, если его нет, и сверяет контрольную сумму."""
    if path.exists():
        content = path.read_bytes()
    else:
        with urllib.request.urlopen(config.url.format(revision=config.revision)) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != config.sha256:
        raise ValueError(f"контрольная сумма {path.name} не совпала")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return json.loads(content)


def clean_prompt(text: str) -> str:
    """Убирает служебную первую строку."""
    first, _, rest = text.strip().partition("\n")
    return rest.strip() if first.startswith(_PREFIX) else text.strip()


def size_matches_text(prompt: str, bbox: tuple[float, float, float]) -> bool:
    """Есть ли в тексте число, равное каждому габариту (допуск 1 %).

    Код написан другой LLM и бывает неверным. В описаниях названы итоговые размеры, поэтому
    деталь, габаритов которой нет в тексте, скорее всего построена неправильно.
    """
    numbers = np.array([float(x) for x in _NUMBER.findall(prompt)])
    return len(numbers) > 0 and all(
        np.min(np.abs(numbers - side)) <= max(0.01 * side, 1e-4) for side in bbox
    )


def candidates(rows: list[dict], config: ExternalConfig, rejected: Counter) -> list[dict]:
    """Приведённые к формату примеры без повторов, ещё не исполненные."""
    found: list[dict] = []
    for index, row in enumerate(rows):
        user, assistant = row["messages"]
        try:
            code = normalize_code(assistant["content"])
        except NormalizeError as exc:
            rejected[str(exc)] += 1
            continue
        item = {"id": f"cadcoder_{index:05d}", "source_id": row["model_path"]}
        found.append(item | {"prompt": clean_prompt(user["content"]), "code": code})
    formatted = format_codes([item["code"] for item in found])
    unique: dict[str, dict] = {}
    for item, code in zip(found, formatted, strict=True):
        item["code"] = code
        if "zero point" in item["prompt"].lower():
            rejected["numbers_in_words"] += 1
        elif len(item["prompt"]) + len(code) > config.max_chars:
            rejected["too_long"] += 1
        elif code in unique:
            rejected["duplicate_code"] += 1
        else:
            unique[code] = item
    return list(unique.values())


def _held_out_points(executor: CadExecutor) -> np.ndarray:
    """Детали, на которых мы оцениваем модель: похожих в обучении быть не должно."""
    points = [
        descriptor(r.bbox_mm, r.volume_mm3)
        for r in executor.execute_many([p.code for p in load_testset()])
    ]
    for split in SPLITS[1:]:
        points += [descriptor(r["bbox_mm"], r["volume_mm3"]) for r in load_split(split)]
    return np.array(points)


def select(items: list[dict], config: ExternalConfig, rejected: Counter) -> dict[str, list[dict]]:
    """Прореживает почти одинаковые детали и делит группы на train и val."""
    points = np.array([descriptor(i["bbox_mm"], i["volume_mm3"]) for i in items])
    groups: dict[int, list[dict]] = defaultdict(list)
    for item, group in zip(
        items, near_groups(points, config.near_duplicate_tolerance), strict=True
    ):
        if len(groups[group]) < config.max_per_group:
            groups[group].append(item)
        else:
            rejected["near_duplicate"] += 1
    order = sorted(groups)
    random.Random(config.seed).shuffle(order)
    kept = sum(len(g) for g in groups.values())
    splits: dict[str, list[dict]] = {"train": [], "val": []}
    for group in order:
        fits = len(splits["val"]) + len(groups[group]) <= config.val_fraction * kept
        splits["val" if fits else "train"] += groups[group]
    return {name: sorted(rows, key=lambda r: r["id"]) for name, rows in splits.items()}


def build(config: ExternalConfig, out_dir: Path, workers: int) -> dict:
    rejected: Counter[str] = Counter()
    source = fetch(config)
    items = candidates(source, config, rejected)
    good = []
    with CadExecutor(workers=workers) as executor:
        for item, result in zip(
            items, executor.execute_many([i["code"] for i in items]), strict=True
        ):
            if not result.ok:
                rejected[result.status.value] += 1
            elif not size_matches_text(item["prompt"], result.bbox_mm):
                rejected["size_not_in_text"] += 1
            else:
                good.append(
                    {
                        "id": item["id"],
                        "family": "cad_coder",
                        "source_id": item["source_id"],
                        "prompts": [{"style": "cad_coder", "text": item["prompt"]}],
                        "code": item["code"],
                        "volume_mm3": result.volume_mm3,
                        "bbox_mm": list(result.bbox_mm),
                    }
                )
        held_out = _held_out_points(executor)
    points = np.array([descriptor(g["bbox_mm"], g["volume_mm3"]) for g in good])
    leaked = near_any(points, held_out, config.near_duplicate_tolerance)
    rejected["similar_to_held_out"] += int(leaked.sum())
    good = [g for g, bad in zip(good, leaked, strict=True) if not bad]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"config": vars(config), "source_rows": len(source), "splits": {}}
    for name, rows in select(good, config, rejected).items():
        digest = write_rows(out_dir / f"{name}.jsonl", rows)
        manifest["splits"][name] = {"parts": len(rows), "sha256": digest}
    manifest["rejected"] = dict(sorted(rejected.items()))
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs" / "external.yaml", type=Path)
    parser.add_argument("--workers", default=10, type=int)
    args = parser.parse_args()
    config = ExternalConfig.from_yaml(args.config)
    manifest = build(config, ROOT / "data" / "generated" / config.version, args.workers)
    print(json.dumps({k: manifest[k] for k in ("source_rows", "splits", "rejected")}, indent=2))


if __name__ == "__main__":
    main()
