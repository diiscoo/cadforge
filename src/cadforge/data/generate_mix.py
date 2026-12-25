"""Датасет случайных сочетаний: `python -m cadforge.data.generate_mix`.

Сплит определяет сочетание «основание + набор элементов»: в val_combo и test_combo попадают только
сочетания, которых нет в train. Детали, похожие на любой проверочный набор, из train выброшены.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from cadforge.data.compose import BASES, Composed, compose
from cadforge.data.generate import ROOT, load_split, rejection, write_rows
from cadforge.data.splits import descriptor, near_any
from cadforge.data.testset import load_testset
from cadforge.executor import CadExecutor

_VOLUME_TOL = 1e-5


@dataclass(frozen=True)
class MixConfig:
    version: str
    seed: int
    prompts_per_part: int
    parts: dict[str, int]
    val_combo_parts: int
    test_combo_parts: int
    rare_signature_share: float
    near_duplicate_tolerance: float
    features: tuple[int, int] | None = None  # сколько элементов на детали, None: обычные 1–4
    protect_mix: str | None = None  # чьи val_combo и test_combo тоже беречь от похожих деталей

    def __post_init__(self) -> None:
        if unknown := set(self.parts) - set(BASES):
            raise ValueError(f"неизвестные основания: {sorted(unknown)}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> MixConfig:
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if "features" in values:
            values["features"] = tuple(values["features"])
        return cls(**values)


def hold_out(drafts: list[Composed], config: MixConfig) -> dict[str, str]:
    """Сочетание -> сплит. Берём редкие сочетания, пока не наберётся нужное число деталей."""
    per_base = Counter(d.family for d in drafts)
    counts = Counter(d.signature for d in drafts)
    rare = sorted(
        s
        for s, n in counts.items()
        if s.count("+") >= 2 and n <= config.rare_signature_share * per_base[s.split("+")[0]]
    )
    random.Random(config.seed).shuffle(rare)
    chosen, queue = {}, iter(rare)
    for split, target in (
        ("val_combo", config.val_combo_parts),
        ("test_combo", config.test_combo_parts),
    ):
        total = 0
        while total < target:
            signature = next(queue)
            chosen[signature] = split
            total += counts[signature]
    return chosen


def _descriptors(items) -> np.ndarray:
    return np.array([descriptor(tuple(bbox), volume) for bbox, volume in items])


def generate_mix(config: MixConfig, out_dir: Path, workers: int) -> dict:
    rejected: Counter[str] = Counter()
    unique: dict[str, tuple] = {}
    for name, count in config.parts.items():
        for index in range(count):
            draft = compose(name, f"{config.seed}/{name}/{index}", config.features)
            prompts = draft.prompts(config.prompts_per_part)
            if draft.code() in unique:
                rejected["duplicate_code"] += 1
            else:
                unique[draft.code()] = (f"{name}_{index:05d}", draft, prompts)

    rows, drafts = [], []
    with CadExecutor(workers=workers) as executor:
        testset = executor.execute_many([p.code for p in load_testset()])
        results = executor.execute_many(list(unique))
        for (code, (part_id, draft, prompts)), result in zip(unique.items(), results, strict=True):
            reason = rejection(draft, result)
            if not reason and abs(result.volume_mm3 / draft.volume - 1) > _VOLUME_TOL:
                reason = "unexpected_volume"
            if reason:
                rejected[reason] += 1
                continue
            drafts.append(draft)
            rows.append(
                {
                    "id": part_id,
                    "family": draft.family,
                    "signature": draft.signature,
                    "prompts": [{"style": s, "text": t} for s, t in prompts],
                    "code": code,
                    "params": draft.params,
                    "volume_mm3": round(result.volume_mm3, 4),
                    "bbox_mm": [round(x, 4) for x in result.bbox_mm],
                }
            )

    chosen = hold_out(drafts, config)
    splits = [chosen.get(r["signature"], "train") for r in rows]
    points = _descriptors((r["bbox_mm"], r["volume_mm3"]) for r in rows)
    in_train = np.array([s == "train" for s in splits])
    old = [r for s in ("val", "test", "test_ood") for r in load_split(s, "v1")]
    if config.protect_mix:
        old += [r for s in ("val_combo", "test_combo") for r in load_split(s, config.protect_mix)]
    test_points = _descriptors((r.bbox_mm, r.volume_mm3) for r in testset)
    protected = np.concatenate(
        [_descriptors((r["bbox_mm"], r["volume_mm3"]) for r in old), points[~in_train]]
    )
    tolerance = config.near_duplicate_tolerance
    near_test = near_any(points, test_points, tolerance)
    near_eval = near_any(points, protected, tolerance) & in_train & ~near_test
    rejected["similar_to_testset"] = int(near_test.sum())
    rejected["similar_to_eval"] = int(near_eval.sum())

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"config": asdict(config), "cadquery": version("cadquery"), "splits": {}}
    keep = ~(near_test | near_eval)
    for split in ("train", "val_combo", "test_combo"):
        part = [r for r, s, ok in zip(rows, splits, keep, strict=True) if s == split and ok]
        manifest["splits"][split] = {
            "parts": len(part),
            "signatures": len({r["signature"] for r in part}),
            "sha256": write_rows(out_dir / f"{split}.jsonl", part),
            "families": dict(sorted(Counter(r["family"] for r in part).items())),
        }
    manifest["rejected"] = dict(sorted(rejected.items()))
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "manifest.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs" / "data_mix.yaml", type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    config = MixConfig.from_yaml(args.config)
    out_dir = ROOT / "data" / "generated" / config.version
    manifest = generate_mix(config, out_dir, args.workers)
    print(json.dumps({"splits": manifest["splits"], "rejected": manifest["rejected"]}, indent=1))


if __name__ == "__main__":
    main()
