"""SFT с QLoRA: `python -m cadforge.train.sft --config configs/sft/v1.yaml --repo user/name`.

Запускается на GPU в Colab. Чекпоинты уходят в приватный репозиторий, повторный запуск той же
команды продолжает с последнего.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from cadforge.train.config import LORA_TARGETS, ROOT, SFTRunConfig
from cadforge.train.dataset import encode_all, load_pairs, pairs_hash
from cadforge.train.hub import pull_checkpoint, push_checkpoint

PACKAGES = ("unsloth", "trl", "transformers", "peft", "bitsandbytes", "torch", "datasets")


def train(config: SFTRunConfig, repo: str, out_root: Path) -> dict:
    # Unsloth должен импортироваться раньше trl и transformers: он их подменяет.
    from unsloth import FastLanguageModel  # isort: skip
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import DataCollatorForSeq2Seq, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    api = HfApi(token=os.environ["HF_TOKEN"])
    if not api.model_info(repo).private:
        raise SystemExit(f"репозиторий {repo} открытый, чекпоинты туда не отправляю")

    train_pairs = load_pairs(config.datasets, "train", prompts_per_part=config.prompts_per_part)
    version_, split = config.eval_set
    val_pairs = load_pairs([version_], split, prompts_per_part=config.prompts_per_part)
    run_info = {"config": config.fingerprint(), "train_sha256": pairs_hash(train_pairs)}

    model, tokenizer = FastLanguageModel.from_pretrained(
        config.model,
        revision=config.revision,
        max_seq_length=config.max_length,
        load_in_4bit=True,
        use_exact_model_name=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=0,
        target_modules=list(LORA_TARGETS),
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )
    train_rows, skipped = encode_all(tokenizer, train_pairs, config.max_length)
    val_rows, _ = encode_all(tokenizer, val_pairs, config.max_length)
    print(f"train: {len(train_rows)} примеров, пропущено длинных: {skipped}; val: {len(val_rows)}")

    out_dir = out_root / config.name
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)

    class PushCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            push_checkpoint(api, repo, config.name, folder, run_info)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(val_rows),
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        callbacks=[PushCheckpoint()],
        args=SFTConfig(
            output_dir=str(out_dir),
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=config.max_length,
            num_train_epochs=config.epochs,
            max_steps=config.max_steps,
            per_device_train_batch_size=config.batch_size,
            per_device_eval_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation,
            train_sampling_strategy="group_by_length",
            learning_rate=config.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=config.warmup_steps,
            weight_decay=config.weight_decay,
            optim="adamw_8bit",
            fp16=not bf16,
            bf16=bf16,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=config.eval_steps,
            save_strategy="steps",
            save_steps=config.save_steps,
            save_total_limit=1,
            seed=config.seed,
            report_to="none",
        ),
    )
    checkpoint = pull_checkpoint(api, repo, config.name, out_root / "hub", run_info)
    print(f"продолжаю с {checkpoint}" if checkpoint else "начинаю с нуля")
    start = time.monotonic()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    seconds = time.monotonic() - start

    adapter_dir = out_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    report = run_info | {
        "steps": trainer.state.global_step,
        "seconds_this_session": round(seconds, 1),
        "resumed": checkpoint is not None,
        "train_examples": len(train_rows),
        "skipped_long": skipped,
        "gpu": torch.cuda.get_device_name(),
        "peak_memory_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "versions": {name: version(name) for name in PACKAGES},
        "log_history": trainer.state.log_history,
    }
    (adapter_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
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
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sft")
    parser.add_argument("--smoke", action="store_true", help="20 шагов под отдельным именем")
    args = parser.parse_args()
    config = SFTRunConfig.from_yaml(args.config)
    if args.smoke:
        config = replace(
            config, name=f"{config.name}_smoke", max_steps=20, eval_steps=10, save_steps=10
        )
    report = train(config, args.repo, args.out)
    print(json.dumps({k: v for k, v in report.items() if k != "log_history"}, indent=2))
    print("ИТОГ: обучение завершено, адаптер сохранён")


if __name__ == "__main__":
    main()
