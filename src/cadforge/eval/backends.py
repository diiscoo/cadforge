"""Модели для оценки. Каждая получает диалоги и возвращает ответы в том же порядке."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from cadforge.eval.nf4 import compress_base
from cadforge.eval.sets import EvalItem

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Answer:
    text: str
    truncated: bool  # ответ упёрся в лимит токенов


class Backend(Protocol):
    def generate(self, items: list[EvalItem], chats: list[Messages]) -> Iterator[Answer]: ...


class OracleBackend:
    """Отвечает эталонным кодом: проверяет саму оценку."""

    def generate(self, items: list[EvalItem], chats: list[Messages]) -> Iterator[Answer]:
        for item in items:
            yield Answer(f"```python\n{item.code}```", truncated=False)


class MLXBackend:
    """Модель Hugging Face на Mac через MLX, жадная генерация."""

    def __init__(
        self,
        model: str,
        revision: str | None,
        adapter: str | None,
        max_tokens: int,
        batch: int,
        nf4_base: bool = False,
    ) -> None:
        from mlx_lm import load

        self.model, self.tokenizer = load(model, revision=revision, adapter_path=adapter)
        if nf4_base:
            compress_base(self.model)
        self.max_tokens, self.batch = max_tokens, batch

    def generate(self, items: list[EvalItem], chats: list[Messages]) -> Iterator[Answer]:
        from mlx_lm import batch_generate

        for start in range(0, len(chats), self.batch):
            tokens = [
                self.tokenizer.apply_chat_template(chat, add_generation_prompt=True)
                for chat in chats[start : start + self.batch]
            ]
            response = batch_generate(
                self.model, self.tokenizer, tokens, max_tokens=self.max_tokens
            )
            for text in response.texts:
                length = len(self.tokenizer.encode(text, add_special_tokens=False))
                yield Answer(text, truncated=length >= self.max_tokens - 1)


class OllamaBackend:
    """Модель из локальной Ollama. Наружу ничего не отправляется."""

    URL = "http://localhost:11434/api/chat"

    def __init__(self, model: str, max_tokens: int, seed: int) -> None:
        self.model = model
        self.options = {"temperature": 0, "seed": seed, "num_predict": max_tokens, "num_ctx": 4096}

    def generate(self, items: list[EvalItem], chats: list[Messages]) -> Iterator[Answer]:
        for chat in chats:
            body = {
                "model": self.model,
                "messages": chat,
                "stream": False,
                "think": False,
                "options": self.options,
            }
            request = urllib.request.Request(
                self.URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                data = json.load(response)
            yield Answer(data["message"]["content"], data.get("done_reason") == "length")
