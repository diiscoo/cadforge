"""Настройки SFT из configs/sft/*.yaml."""

from __future__ import annotations

from dataclasses import dataclass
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

    @classmethod
    def from_yaml(cls, path: str | Path) -> SFTRunConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
