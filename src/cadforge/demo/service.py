"""Текст -> код -> деталь. Без веба, чтобы проверять отдельно."""

from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from cadforge.executor import CadExecutor
from cadforge.executor.types import ExecutionResult
from cadforge.prompts import extract_code


class Writer(Protocol):
    """Пишет ответы модели. temperature=0: один самый вероятный ответ."""

    def write(self, prompt: str, n: int, temperature: float) -> list[str]: ...


class MLXWriter:
    def __init__(self, model_config: Path) -> None:
        from cadforge.eval.backends import MLXBackend
        from cadforge.eval.run import ROOT, EvalConfig

        config = EvalConfig.from_yaml(model_config)
        adapter = str(ROOT / config.adapter) if config.adapter else None
        self.name = config.name
        self._backend = MLXBackend(
            config.model, config.revision, adapter, config.max_tokens, 8, nf4_base=config.nf4_base
        )

    def write(self, prompt: str, n: int, temperature: float) -> list[str]:
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler

        from cadforge.prompts import build_messages

        backend = self._backend
        tokens = backend.tokenizer.apply_chat_template(
            build_messages(prompt), add_generation_prompt=True
        )
        response = batch_generate(
            backend.model,
            backend.tokenizer,
            [tokens] * n,
            max_tokens=backend.max_tokens,
            sampler=make_sampler(temp=temperature),
        )
        return response.texts


@dataclass(frozen=True)
class Part:
    code: str
    attempt: int  # 1 = первый ответ модели, 0 = код изменил человек
    result: ExecutionResult

    def to_json(self) -> dict:
        r = self.result
        return {
            "id": r.stl_path.stem if r.ok else None,
            "code": self.code,
            "attempt": self.attempt,
            "status": r.status.value,
            "error": r.error,
            "bbox_mm": r.bbox_mm,
            "volume_mm3": r.volume_mm3,
        }


class DemoService:
    def __init__(
        self,
        make_writer,
        executor: CadExecutor,
        *,
        retries: int = 6,
        retry_temperature: float = 0.7,
        keep_parts: int = 200,
    ) -> None:
        self._executor = executor
        self._retries, self._temperature, self._keep = retries, retry_temperature, keep_parts
        self._files: OrderedDict[str, ExecutionResult] = OrderedDict()
        self._lock = threading.Lock()
        # Модель живёт в одном потоке: MLX не рассчитан на вызовы из разных.
        self._model_thread = ThreadPoolExecutor(1, thread_name_prefix="model")
        self._writer = self._model_thread.submit(make_writer)

    @property
    def state(self) -> str:
        if not self._writer.done():
            return "loading"
        return "error" if self._writer.exception() else "ready"

    @property
    def model_name(self) -> str | None:
        return self._writer.result().name if self.state == "ready" else None

    def generate(self, prompt: str) -> Part:
        """Первый ответ, а если деталь не строится, первый удачный из запасных."""
        first = self.build(self._write(prompt, 1, 0.0)[0], attempt=1)
        if first.result.ok or not self._retries:
            return first
        for number, text in enumerate(self._write(prompt, self._retries, self._temperature), 2):
            part = self.build(text, attempt=number)
            if part.result.ok:
                return part
        return first

    def build(self, text: str, attempt: int = 0) -> Part:
        code = extract_code(text)
        result = self._executor.execute(code)
        if result.ok:
            self._remember(result)
        return Part(code, attempt, result)

    def file(self, part_id: str, kind: str) -> Path | None:
        """Только файлы, которые создало само демо: путь из запроса не используется."""
        with self._lock:
            result = self._files.get(part_id)
        if result is None or kind not in ("stl", "step"):
            return None
        return result.stl_path if kind == "stl" else result.step_path

    def close(self) -> None:
        self._model_thread.shutdown(wait=False, cancel_futures=True)

    def _write(self, prompt: str, n: int, temperature: float) -> list[str]:
        def call() -> list[str]:
            return self._writer.result().write(prompt, n, temperature)

        return self._model_thread.submit(call).result()

    def _remember(self, result: ExecutionResult) -> None:
        with self._lock:
            self._files[result.stl_path.stem] = result
            while len(self._files) > self._keep:
                _, old = self._files.popitem(last=False)
                old.stl_path.unlink(missing_ok=True)
                old.step_path.unlink(missing_ok=True)
