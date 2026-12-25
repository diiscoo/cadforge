"""Настройки SFT из configs/sft/*.yaml."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class SFTRunConfig:
    name: str
    model: str
    revision: str
    datasets: list[str]
    max_length: int
    lora_rank: int
    lora_alpha: int
    epochs: float
    batch_size: int
    gradient_accumulation: int
    learning_rate: float
    warmup_steps: int
    weight_decay: float
    eval_steps: int
    save_steps: int
    seed: int
    max_steps: int = -1  # > 0 только для пробного запуска
    prompts_per_part: int | None = None  # сколько описаний детали брать, None — все
    eval_set: tuple[str, str] = ("v1", "val")  # (версия данных, сплит) для ошибки на проверке

    @classmethod
    def from_yaml(cls, path: str | Path) -> SFTRunConfig:
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if "eval_set" in values:
            values["eval_set"] = tuple(values["eval_set"])
        return cls(**values)

    def fingerprint(self) -> dict:
        """Настройки для сверки чекпоинта. Новые поля со старым поведением не упоминаются, чтобы
        чекпоинты прежних запусков оставались годными."""
        values = asdict(self) | {"eval_set": list(self.eval_set)}
        for name, default in (("prompts_per_part", None), ("eval_set", ["v1", "val"])):
            if values[name] == default:
                del values[name]
        return values
