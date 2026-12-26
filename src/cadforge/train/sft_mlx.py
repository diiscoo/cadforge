"""Контроль для GRPO: дообучение на готовых ответах тех же сложных деталей.

`python -m cadforge.train.sft_mlx --config configs/sft_mlx/hard.yaml`

Без него нельзя сказать, помогло ли подкрепление или просто новые, более сложные детали.
Начинает с того же адаптера и учит те же веса тем же оптимизатором, что cadforge.train.grpo_mlx.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import yaml
from mlx.utils import tree_flatten

from cadforge.eval.backends import MLXBackend
from cadforge.eval.run import EvalConfig
from cadforge.prompts import build_messages, format_answer
from cadforge.train.config import ROOT
from cadforge.train.dataset import load_pairs, pairs_hash
from cadforge.train.grpo_mlx import Sample, gradients, only_lora_trainable


@dataclass(frozen=True)
class HardSFTConfig:
    name: str
    start_run: str
    dataset: str
    examples: int | None  # сколько первых деталей брать, null = все
    epochs: int
    batch: int
    learning_rate: float
    warmup_steps: int
    max_grad_norm: float
    seed: int


def batches(n_pairs: int, config: HardSFTConfig) -> list[list[int]]:
    """Номера деталей по шагам. Первые детали те же, что GRPO с этим seed видит первыми."""
    order = random.Random(config.seed).sample(range(n_pairs), n_pairs)[: config.examples]
    steps = []
    for epoch in range(config.epochs):
        shuffled = random.Random(f"{config.seed}-{epoch}").sample(order, len(order))
        steps += [shuffled[i : i + config.batch] for i in range(0, len(order), config.batch)]
    return steps


def train(config: HardSFTConfig, micro_batch: int = 4) -> Path:
    pairs = load_pairs([config.dataset], "train", prompts_per_part=1)
    start = EvalConfig.from_yaml(ROOT / "configs" / "eval" / f"{config.start_run}.yaml")
    backend = MLXBackend(
        start.model, start.revision, str(ROOT / start.adapter), 800, 1, nf4_base=start.nf4_base
    )
    model, tokenizer = backend.model, backend.tokenizer
    model.eval()
    only_lora_trainable(model)
    optimizer = optim.Adam(learning_rate=config.learning_rate, bias_correction=True)
    steps = batches(len(pairs), config)
    for step, picked in enumerate(steps):
        samples = []
        for i in picked:
            prompt, code = pairs[i]
            ids = tokenizer.apply_chat_template(build_messages(prompt), add_generation_prompt=True)
            answer = tokenizer.encode(format_answer(code), add_special_tokens=False)
            samples.append(Sample(ids, [*answer, tokenizer.eos_token_id], 1.0))
        n_tokens = sum(len(s.answer) for s in samples)
        grads, loss = gradients(model, samples, n_tokens, micro_batch)
        grads, norm = optim.clip_grad_norm(grads, config.max_grad_norm)
        warm = min(1.0, (step + 1) / max(config.warmup_steps, 1))
        optimizer.learning_rate = config.learning_rate * warm
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        print(json.dumps({"step": step, "loss": loss, "grad_norm": norm.item()}), flush=True)

    out = ROOT / "outputs" / "adapters" / f"{config.name}_mlx"
    out.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(out / "adapters.safetensors"), weights)
    shutil.copy(ROOT / start.adapter / "adapter_config.json", out)
    state = {"config": asdict(config), "train_sha256": pairs_hash(pairs), "steps": len(steps)}
    (out / "train_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"ИТОГ: адаптер в {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    path = parser.parse_args().config
    train(HardSFTConfig(**yaml.safe_load(path.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
