"""GRPO: `python -m cadforge.train.grpo --config configs/grpo/v1.yaml --repo user/name`.

Модель пишет несколько ответов на задачу, исполнитель строит детали, награда сравнивает их с
эталоном. Ответы, которые лучше среднего по группе, становятся вероятнее. Запускается на GPU в
Colab, продолжается с чекпоинта. CadQuery стоит в отдельном окружении: CADFORGE_WORKER_PYTHON.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import yaml

from cadforge.executor import CadExecutor, Limits
from cadforge.prompts import build_messages
from cadforge.train.config import ROOT
from cadforge.train.dataset import load_pairs, pairs_hash
from cadforge.train.hub import pull_checkpoint, push_checkpoint
from cadforge.train.reward import STAGES, RewardModel

PACKAGES = ("unsloth", "trl", "transformers", "peft", "bitsandbytes", "torch", "datasets")
ROLLOUTS = "rollouts.jsonl"
# В Colab всего два ядра, и их занимает само обучение: сравнение, которое на Mac идёт 2 с, там не
# укладывалось в 10 с. Награда не должна зависеть от загрузки машины.
COMPARE_LIMITS = Limits(timeout_s=60)
CODE_LIMITS = Limits(timeout_s=20)


@dataclass(frozen=True)
class GRPORunConfig:
    name: str
    start_run: str
    dataset: str
    stage: str
    max_prompt: int
    max_completion: int
    prompts_per_step: int
    generations: int
    gradient_accumulation: int
    max_steps: int
    learning_rate: float
    temperature: float
    warmup_steps: int
    max_grad_norm: float
    save_steps: int
    seed: int

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"нет набора наград {self.stage}, есть {sorted(STAGES)}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> GRPORunConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def prompt_length(tokenizer, messages: list[dict[str, str]]) -> int:
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_reward(model: RewardModel, log_path: Path) -> Callable[..., list[float]]:
    """Функция награды для TRL. Все ответы пишет в журнал: по нему ищем обман награды."""

    def cad_reward(prompts, completions, reference, **kwargs) -> list[float]:
        answers = [c[0]["content"] for c in completions]
        start = time.monotonic()
        scored = model(answers, reference)
        if log_metric := kwargs.get("log_metric"):
            log_metric("reward_seconds", time.monotonic() - start)
            failed = [s.status == "ok" and s.error is not None for s in scored]
            log_metric("comparison_failed", fmean(failed))
            for part in scored[0].parts:
                log_metric(f"part/{part}", fmean(s.parts[part] for s in scored))
            log_metric("exact", fmean(s.exact for s in scored))
        state = kwargs.get("trainer_state")
        with log_path.open("a", encoding="utf-8") as file:
            for prompt, answer, s in zip(prompts, answers, scored, strict=True):
                record = {
                    "step": state.global_step if state else None,
                    "prompt": prompt[-1]["content"],
                    "answer": answer,
                    **asdict(s),
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return [s.reward for s in scored]

    return cad_reward


def train(config: GRPORunConfig, repo: str, out_root: Path, workers: int) -> dict:
    # Unsloth должен импортироваться раньше trl и transformers: он их подменяет.
    from unsloth import FastLanguageModel  # isort: skip
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    api = HfApi(token=os.environ["HF_TOKEN"])
    if not api.model_info(repo).private:
        raise SystemExit(f"репозиторий {repo} открытый, чекпоинты туда не отправляю")

    pairs = load_pairs([config.dataset], "train", prompts_per_part=1)
    run_info = {"config": asdict(config), "train_sha256": pairs_hash(pairs)}
    start_prefix = f"runs/{config.start_run}/adapter"
    api.snapshot_download(repo, allow_patterns=[f"{start_prefix}/*"], local_dir=out_root / "start")
    model, tokenizer = FastLanguageModel.from_pretrained(
        str(out_root / "start" / start_prefix),
        max_seq_length=config.max_prompt + config.max_completion,
        load_in_4bit=True,
        use_exact_model_name=True,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not trainable:
        raise RuntimeError("адаптер загрузился замороженным, учить нечего")

    rows = [{"prompt": build_messages(prompt), "reference": code} for prompt, code in pairs]
    rows = [r for r in rows if prompt_length(tokenizer, r["prompt"]) <= config.max_prompt]
    print(f"задач: {len(rows)} из {len(pairs)}, учится параметров: {trainable}")

    out_dir = out_root / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / ROLLOUTS
    checkpoint = pull_checkpoint(api, repo, config.name, out_root / "hub", run_info)
    if checkpoint and (checkpoint / ROLLOUTS).exists():
        log_path.write_bytes((checkpoint / ROLLOUTS).read_bytes())
    print(f"продолжаю с {checkpoint}" if checkpoint else "начинаю с нуля")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)

    class PushCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            (folder / ROLLOUTS).write_bytes(log_path.read_bytes())
            push_checkpoint(api, repo, config.name, folder, run_info)

    with CadExecutor(workers, CODE_LIMITS, compare_limits=COMPARE_LIMITS) as executor:
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[make_reward(RewardModel(executor, config.stage), log_path)],
            train_dataset=Dataset.from_list(rows),
            callbacks=[PushCheckpoint()],
            args=GRPOConfig(
                output_dir=str(out_dir),
                per_device_train_batch_size=config.prompts_per_step * config.generations,
                num_generations=config.generations,
                gradient_accumulation_steps=config.gradient_accumulation,
                max_completion_length=config.max_completion,
                temperature=config.temperature,
                max_steps=config.max_steps,
                learning_rate=config.learning_rate,
                lr_scheduler_type="constant_with_warmup",
                warmup_steps=config.warmup_steps,
                max_grad_norm=config.max_grad_norm,
                optim="adamw_8bit",
                fp16=not bf16,
                bf16=bf16,
                logging_steps=1,
                save_strategy="steps",
                save_steps=config.save_steps,
                save_total_limit=1,
                seed=config.seed,
                report_to="none",
            ),
        )
        start = time.monotonic()
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        seconds = time.monotonic() - start

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    report = run_info | {
        "steps": trainer.state.global_step,
        "seconds_this_session": round(seconds, 1),
        "resumed": checkpoint is not None,
        "gpu": torch.cuda.get_device_name(),
        "peak_memory_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "versions": {name: version(name) for name in PACKAGES},
        "log_history": trainer.state.log_history,
    }
    (adapter_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (adapter_dir / ROLLOUTS).write_bytes(log_path.read_bytes())
    api.upload_folder(
        repo_id=repo,
        folder_path=adapter_dir,
        path_in_repo=f"runs/{config.name}/adapter",
        delete_patterns="*",
        commit_message=f"{config.name}: готовый адаптер",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repo", required=True, help="приватный репозиторий для чекпоинтов")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "grpo")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="6 шагов под отдельным именем")
    args = parser.parse_args()
    config = GRPORunConfig.from_yaml(args.config)
    if args.smoke:
        config = replace(config, name=f"{config.name}_smoke", max_steps=6, save_steps=3)
    report = train(config, args.repo, args.out, args.workers)
    print(json.dumps({k: v for k, v in report.items() if k != "log_history"}, indent=2))
    print("ИТОГ: обучение завершено, адаптер сохранён")


if __name__ == "__main__":
    main()
