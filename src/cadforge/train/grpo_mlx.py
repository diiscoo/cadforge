"""GRPO на Mac: `python -m cadforge.train.grpo_mlx --config configs/grpo/v1.yaml`.

Тот же алгоритм, конфиг и награда, что в cadforge.train.grpo, но на MLX и без лимитов Colab.
Прерванный запуск продолжается той же командой: случайность каждого шага зависит только от seed и
номера шага, поэтому продолжение не отличается от непрерывного обучения.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import fmean, pstdev

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from cadforge.eval.backends import MLXBackend
from cadforge.eval.run import EvalConfig
from cadforge.executor import CadExecutor
from cadforge.prompts import build_messages
from cadforge.train.config import ROOT
from cadforge.train.dataset import load_pairs, pairs_hash
from cadforge.train.grpo import CODE_LIMITS, COMPARE_LIMITS, ROLLOUTS, GRPORunConfig
from cadforge.train.reward import RewardModel, Scored

_LORA = ("lora_a", "lora_b")
_PAD_TO = 64


@dataclass(frozen=True)
class Sample:
    """Ответ с преимуществом. Дословные повторы объединены, их число в weight."""

    prompt: list[int]
    answer: list[int]
    advantage: float
    weight: int = 1


def advantages(rewards: list[float]) -> list[float]:
    """Насколько ответ лучше среднего по своей группе, в единицах разброса."""
    mean, spread = fmean(rewards), pstdev(rewards) * (len(rewards) / (len(rewards) - 1)) ** 0.5
    return [(r - mean) / (spread + 1e-4) if spread > 1e-6 else 0.0 for r in rewards]


def merge(samples: list[Sample]) -> list[Sample]:
    """Одинаковые ответы дают одинаковый градиент: считаем его один раз с весом."""
    groups: dict[tuple, Sample] = {}
    for s in samples:
        key = (tuple(s.prompt), tuple(s.answer))
        seen = groups.get(key)
        groups[key] = replace(seen, weight=seen.weight + 1) if seen else s
    return [s for s in groups.values() if s.advantage != 0]


def policy_loss(model, batch: list[Sample], n_tokens: int):
    """Сумма -A·log p по токенам ответов, делённая на число токенов во всём шаге.

    На каждую партию ответов делается один шаг, поэтому отношение новой и старой вероятностей
    равно 1, и обрезание из PPO не нужно: градиент тот же.
    """
    longest = max(len(s.prompt) + len(s.answer) for s in batch)
    longest += -longest % _PAD_TO
    tokens = mx.array(
        [s.prompt + s.answer + [0] * (longest - len(s.prompt + s.answer)) for s in batch]
    )
    first = min(len(s.prompt) for s in batch) - 1
    hidden = model.model(tokens[:, :-1])[:, first:]
    logits = model.model.embed_tokens.as_linear(hidden).astype(mx.float32)
    nll = nn.losses.cross_entropy(logits, tokens[:, first + 1 :])
    position = mx.arange(first + 1, longest)[None]
    start = mx.array([[len(s.prompt)] for s in batch])
    end = mx.array([[len(s.prompt) + len(s.answer)] for s in batch])
    mask = (position >= start) & (position < end)
    scale = mx.array([[s.advantage * s.weight] for s in batch])
    return (nll * mask * scale).sum() / n_tokens


@contextmanager
def checkpointed(model):
    """Экономия памяти при обучении. Вне блока слои обычные: генерации нужен изменяемый кэш."""
    cls = type(model.model.layers[0])
    original = cls.__call__

    def call(layer, *args, **kwargs):
        def inner(params, *args, **kwargs):
            layer.update(params)
            return original(layer, *args, **kwargs)

        return mx.checkpoint(inner)(layer.trainable_parameters(), *args, **kwargs)

    cls.__call__ = call
    try:
        yield
    finally:
        cls.__call__ = original


def gradients(model, samples: list[Sample], n_tokens: int, micro_batch: int):
    """Градиент по всем ответам шага, частями, чтобы хватило памяти, и сумма потерь."""
    # Похожие длины рядом: меньше пустых токенов.
    ordered = sorted(samples, key=lambda s: len(s.prompt) + len(s.answer))
    total, loss, loss_and_grad = None, 0.0, nn.value_and_grad(model, policy_loss)
    with checkpointed(model):
        for start in range(0, len(ordered), micro_batch):
            part, grads = loss_and_grad(model, ordered[start : start + micro_batch], n_tokens)
            total = grads if total is None else tree_map(mx.add, total, grads)
            mx.eval(total, part)
            loss += part.item()
    return total, loss


def only_lora_trainable(model) -> int:
    model.freeze()
    for _, module in model.named_modules():
        if hasattr(module, "lora_a"):
            module.unfreeze(keys=list(_LORA), recurse=False)
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def _save(folder: Path, model, optimizer, state: dict) -> None:
    """Сначала целиком пишет рядом, потом подменяет: обрыв не испортит чекпоинт."""
    fresh, old = folder.with_name("checkpoint_new"), folder.with_name("checkpoint_old")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    mx.save_safetensors(
        str(fresh / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters()))
    )
    mx.save_safetensors(str(fresh / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
    (fresh / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    shutil.rmtree(old, ignore_errors=True)
    if folder.exists():
        folder.rename(old)
    fresh.rename(folder)
    shutil.rmtree(old, ignore_errors=True)


def _load(folder: Path, model, optimizer, run_info: dict) -> int:
    """Возвращает номер следующего шага."""
    if not folder.exists() and folder.with_name("checkpoint_old").exists():
        folder.with_name("checkpoint_old").rename(folder)
    if not folder.exists():
        return 0
    state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    if state["run"] != run_info:
        raise ValueError(f"чекпоинт в {folder} от другого запуска")
    model.load_weights(str(folder / "adapters.safetensors"), strict=False)
    saved = mx.load(str(folder / "optimizer.safetensors"))
    optimizer.state = tree_unflatten(list(saved.items()))
    return state["step"]


def _keep_steps(path: Path, before: int) -> None:
    """Убирает из журнала шаги, которые после обрыва будут пройдены заново."""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = [line for line in lines if json.loads(line)["step"] < before]
        path.write_text("".join(kept), encoding="utf-8")


def _append(path: Path, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def _generate(backend: MLXBackend, prompts: list[list[int]], config: GRPORunConfig):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    response = batch_generate(
        backend.model,
        backend.tokenizer,
        prompts,
        max_tokens=config.max_completion,
        sampler=make_sampler(temp=config.temperature),
        completion_batch_size=32,
        return_token_ids=True,
    )
    return response.texts, response.token_ids


def train(config: GRPORunConfig, out_root: Path, workers: int, micro_batch: int, stop: int) -> Path:
    pairs = load_pairs([config.dataset], "train", prompts_per_part=1)
    run_info = {"config": asdict(config), "train_sha256": pairs_hash(pairs), "backend": "mlx"}
    start = EvalConfig.from_yaml(ROOT / "configs" / "eval" / f"{config.start_run}.yaml")
    backend = MLXBackend(
        start.model,
        start.revision,
        str(ROOT / start.adapter),
        config.max_completion,
        batch=32,
        nf4_base=start.nf4_base,
    )
    model, tokenizer = backend.model, backend.tokenizer
    model.eval()  # dropout в LoRA нет, режим ни на что другое не влияет
    print(f"учится параметров: {only_lora_trainable(model)}", flush=True)
    optimizer = optim.Adam(learning_rate=config.learning_rate, bias_correction=True)
    optimizer.init(model.trainable_parameters())

    out_dir = out_root / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    folder, rollouts, log = out_dir / "checkpoint", out_dir / ROLLOUTS, out_dir / "log.jsonl"
    first = _load(folder, model, optimizer, run_info)
    _keep_steps(rollouts, first)
    _keep_steps(log, first)
    print(f"начинаю с шага {first}", flush=True)

    order = random.Random(config.seed).sample(range(len(pairs)), len(pairs))
    size = config.prompts_per_step
    eos = set(tokenizer.eos_token_ids)
    end = min(config.max_steps, stop)
    with CadExecutor(workers, CODE_LIMITS, compare_limits=COMPARE_LIMITS) as executor:
        reward_model = RewardModel(executor, config.stage)
        for step in range(first, end):
            began = time.monotonic()
            mx.random.seed(config.seed * 1_000_003 + step)
            tasks = [pairs[order[(step * size + i) % len(order)]] for i in range(size)]
            tasks = [task for task in tasks for _ in range(config.generations)]
            prompts = [
                tokenizer.apply_chat_template(build_messages(p), add_generation_prompt=True)
                for p, _ in tasks
            ]
            texts, ids = _generate(backend, prompts, config)
            generated = time.monotonic()
            scored: list[Scored] = reward_model(texts, [code for _, code in tasks])
            rewarded = time.monotonic()

            samples = []
            for at in range(0, len(tasks), config.generations):
                group = range(at, at + config.generations)
                for i, value in zip(
                    group, advantages([scored[i].reward for i in group]), strict=True
                ):
                    # Конец ответа тоже выбор модели, генератор его из списка токенов убирает.
                    full = len(ids[i]) >= config.max_completion
                    tail = (
                        [] if full or (ids[i] and ids[i][-1] in eos) else [tokenizer.eos_token_id]
                    )
                    samples.append(Sample(prompts[i], list(ids[i]) + tail, value))
            n_tokens = sum(len(s.answer) for s in samples)
            unique = merge(samples)
            norm = 0.0
            if unique:
                grads, _ = gradients(model, unique, n_tokens, micro_batch)
                grads, norm = optim.clip_grad_norm(grads, config.max_grad_norm)
                warm = min(1.0, (step + 1) / max(config.warmup_steps, 1))
                optimizer.learning_rate = config.learning_rate * warm
                optimizer.update(model, grads)
                mx.eval(model.trainable_parameters(), optimizer.state, norm)
                norm = norm.item()
            mx.clear_cache()
            done = time.monotonic()

            record = {
                "step": step,
                "reward": fmean(s.reward for s in scored),
                "exact": fmean(s.exact for s in scored),
                **{f"part/{k}": fmean(s.parts[k] for s in scored) for k in scored[0].parts},
                "comparison_failed": fmean(
                    s.status == "ok" and s.error is not None for s in scored
                ),
                "tokens": n_tokens / len(samples),
                "learned_from": len(unique),
                "grad_norm": norm,
                "seconds": [
                    round(x, 1) for x in (generated - began, rewarded - generated, done - rewarded)
                ],
                "peak_gb": round(mx.get_peak_memory() / 2**30, 1),
            }
            _append(log, [record])
            _append(
                rollouts,
                [
                    {"step": step, "prompt": task[0], "answer": text, **asdict(s)}
                    for task, text, s in zip(tasks, texts, scored, strict=True)
                ],
            )
            print(json.dumps(record), flush=True)
            if (step + 1) % config.save_steps == 0 or step + 1 == end:
                _save(folder, model, optimizer, {"step": step + 1, "run": run_info})

    adapter = ROOT / "outputs" / "adapters" / f"{config.name}_mlx"
    if end == config.max_steps:
        adapter.mkdir(parents=True, exist_ok=True)
        shutil.copy(folder / "adapters.safetensors", adapter)
        shutil.copy(ROOT / start.adapter / "adapter_config.json", adapter)
        shutil.copy(folder / "state.json", adapter / "train_state.json")
        print(f"ИТОГ: обучение завершено, адаптер в {adapter}")
    return adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "grpo")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--stop", type=int, default=10**9, help="остановиться на этом шаге")
    args = parser.parse_args()
    config = GRPORunConfig.from_yaml(args.config)
    train(config, args.out, args.workers, args.micro_batch, args.stop)


if __name__ == "__main__":
    main()
