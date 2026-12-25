"""Примеры для SFT. Ошибка считается только по ответу модели, описание не учится."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from cadforge.prompts import build_messages, format_answer
from cadforge.train.config import ROOT

IGNORE = -100  # метка токенов, по которым ошибка не считается


def load_pairs(
    versions: list[str],
    split: str,
    root: Path = ROOT / "data" / "generated",
    prompts_per_part: int | None = None,
) -> list[tuple[str, str]]:
    """Пары (описание, код). У одной детали несколько описаний, каждое — отдельный пример."""
    if split not in ("train", "val", "val_combo"):
        raise ValueError(f"для обучения доступны только train, val и val_combo, не {split}")
    pairs = []
    for version in versions:
        with (root / version / f"{split}.jsonl").open(encoding="utf-8") as file:
            for row in map(json.loads, file):
                pairs += [(p["text"], row["code"]) for p in row["prompts"][:prompts_per_part]]
    return pairs


def encode(tokenizer, prompt: str, code: str) -> dict[str, list[int]]:
    """Токены примера. Начало совпадает с тем, что модель увидит при оценке."""
    start = tokenizer.apply_chat_template(
        build_messages(prompt), add_generation_prompt=True, tokenize=False
    )
    prompt_ids = tokenizer(start, add_special_tokens=False)["input_ids"]
    # <|im_end|> входит в ответ: модель должна научиться вовремя останавливаться.
    answer = format_answer(code) + "<|im_end|>"
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt_ids + answer_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(answer_ids)),
        "labels": [IGNORE] * len(prompt_ids) + answer_ids,
    }


def encode_all(tokenizer, pairs: list[tuple[str, str]], max_length: int) -> tuple[list[dict], int]:
    """Примеры и число пропущенных из-за длины: обрезанный код учил бы писать с ошибками."""
    rows = [encode(tokenizer, prompt, code) for prompt, code in pairs]
    kept = [row for row in rows if len(row["input_ids"]) <= max_length]
    return kept, len(rows) - len(kept)


def pairs_hash(pairs: list[tuple[str, str]]) -> str:
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode()).hexdigest()
