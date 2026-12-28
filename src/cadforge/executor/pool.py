"""Пул рабочих процессов: основной интерфейс исполнителя."""

from __future__ import annotations

import json
import os
import queue
import selectors
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path

from cadforge.executor.sandbox import source_root, wrap_command
from cadforge.executor.types import ExecutionResult, Limits, Status
from cadforge.metrics.types import Comparison

# Первый в жизни импорт CadQuery на macOS может идти минуты: система проверяет подписи.
_STARTUP_TIMEOUT_S = 900.0
_GRACE_S = 10.0


def _worker_python() -> str:
    """В Colab обучение и CadQuery живут в разных окружениях, поэтому Python можно указать."""
    return os.environ.get("CADFORGE_WORKER_PYTHON") or sys.executable


class _WorkerDied(Exception):
    pass


class _Worker:
    """Один процесс cadforge.executor.worker. Одновременно ведёт одно задание."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self._start()

    def _start(self) -> None:
        # Окружение собираем с нуля, чтобы ключи из .env не попали в песочницу.
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.work_dir),
            "TMPDIR": str(self.work_dir),
            "PYTHONPATH": str(source_root()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "LANG": "en_US.UTF-8",
            "PYTHONUTF8": "1",
            # Потоки BLAS плохо сочетаются с fork.
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        command = wrap_command(
            [_worker_python(), "-m", "cadforge.executor.worker"], work_dir=self.work_dir
        )
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            cwd=self.work_dir,
            env=env,
            start_new_session=True,
        )
        self._buffer = b""
        self._ready = False

    def _read_line(self, timeout: float) -> dict:
        with selectors.DefaultSelector() as selector:
            selector.register(self._process.stdout, selectors.EVENT_READ)
            while b"\n" not in self._buffer:
                if not selector.select(timeout):
                    raise _WorkerDied("рабочий процесс не отвечает")
                chunk = os.read(self._process.stdout.fileno(), 65536)
                if not chunk:
                    self._stderr.seek(0)
                    tail = self._stderr.read().decode(errors="replace")[-1000:]
                    raise _WorkerDied(f"рабочий процесс завершился: {tail}")
                self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return json.loads(line)

    def wait_ready(self) -> None:
        if not self._ready:
            self._read_line(_STARTUP_TIMEOUT_S)
            self._ready = True

    def request(self, job: dict, limits: Limits) -> dict:
        try:
            self.wait_ready()
            message = json.dumps(job | {"limits": asdict(limits)}) + "\n"
            self._process.stdin.write(message.encode())
            self._process.stdin.flush()
            return self._read_line(limits.timeout_s + _GRACE_S)
        except (_WorkerDied, BrokenPipeError) as exc:
            self.close()
            self._start()
            return {"status": Status.INTERNAL_ERROR, "error": str(exc), "seconds": 0.0}

    def close(self) -> None:
        # Группа процессов: вместе с рабочим завершится и его незаконченное задание.
        # Процесс мог умереть сразу после poll(): Linux ответит «нет такого», macOS «нет прав».
        if self._process.poll() is None:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(self._process.pid, 9)
        self._process.wait()
        self._process.stdin.close()
        self._process.stdout.close()
        self._stderr.close()


@dataclass(frozen=True)
class Evaluation:
    """Результат запуска кода и его сравнения с эталоном."""

    execution: ExecutionResult
    comparison: Comparison | None = None
    comparison_error: str | None = None


class CadExecutor:
    """Исполняет код и сравнивает детали. Методы можно вызывать из разных потоков.

    with CadExecutor(workers=4) as executor:
        result = executor.execute(code)
    """

    def __init__(
        self,
        workers: int = 1,
        limits: Limits | None = None,
        artifacts_dir: str | Path | None = None,
        compare_limits: Limits | None = None,
    ) -> None:
        if workers < 1:
            raise ValueError("нужен хотя бы один рабочий процесс")
        self.limits = limits or Limits()
        self.compare_limits = compare_limits or self.limits
        self._root = Path(tempfile.mkdtemp(prefix="cadforge-")).resolve()
        self._artifacts = Path(artifacts_dir) if artifacts_dir else self._root / "artifacts"
        self._artifacts.mkdir(parents=True, exist_ok=True)
        self._workers: list[_Worker] = []
        self._idle: queue.Queue[_Worker] = queue.Queue()
        for index in range(workers):
            work_dir = self._root / f"worker-{index}"
            work_dir.mkdir()
            worker = _Worker(work_dir)
            self._workers.append(worker)
            self._idle.put(worker)
        try:
            for worker in self._workers:
                worker.wait_ready()
        except _WorkerDied:
            self.close()
            raise

    def __enter__(self) -> CadExecutor:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Останавливает процессы и удаляет временные файлы (artifacts_dir остаётся)."""
        for worker in self._workers:
            worker.close()
        self._workers.clear()
        shutil.rmtree(self._root, ignore_errors=True)

    def execute(self, code: str) -> ExecutionResult:
        """Запускает код. Ошибки кода возвращаются в статусе, а не исключением."""
        if len(code) > self.limits.max_code_chars:
            return ExecutionResult(Status.FORBIDDEN, f"код длиннее {self.limits.max_code_chars}")
        name = uuid.uuid4().hex
        worker = self._idle.get()
        job_dir = worker.work_dir / name
        try:
            job_dir.mkdir()
            job = {"kind": "execute", "code": code, "dir": str(job_dir)}
            response = worker.request(job, self.limits)
            status = Status(response["status"])
            paths = {}
            if status is Status.OK:
                for kind in ("step", "stl"):
                    target = self._artifacts / f"{name}.{kind}"
                    shutil.move(job_dir / f"part.{kind}", target)
                    paths[f"{kind}_path"] = target
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)
            self._idle.put(worker)
        bbox = response.get("bbox_mm")
        return ExecutionResult(
            status=status,
            error=response.get("error"),
            seconds=response["seconds"],
            volume_mm3=response.get("volume_mm3"),
            bbox_mm=tuple(bbox) if bbox else None,
            n_solids=response.get("n_solids"),
            **paths,
        )

    def compare(
        self,
        candidate_step: str | Path,
        reference_step: str | Path,
        *,
        n_points: int = 4096,
        seed: int = 0,
    ) -> tuple[Comparison | None, str | None]:
        """Сравнивает две детали. Возвращает (метрики, None) или (None, ошибка).

        Идёт под теми же лимитами: булевы операции на странной геометрии могут зависнуть.
        """
        worker = self._idle.get()
        job_dir = worker.work_dir / uuid.uuid4().hex
        try:
            job_dir.mkdir()
            shutil.copy(candidate_step, job_dir / "candidate.step")
            shutil.copy(reference_step, job_dir / "reference.step")
            job = {
                "kind": "compare",
                "dir": str(job_dir),
                "options": {"n_points": n_points, "seed": seed},
            }
            response = worker.request(job, self.compare_limits)
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)
            self._idle.put(worker)
        if response["status"] != Status.OK:
            return None, f"{response['status']}: {response['error']}"
        return Comparison.from_dict(response["comparison"]), None

    def evaluate(self, code: str, reference_step: str | Path) -> Evaluation:
        """Запускает код и, если деталь валидна, сравнивает её с эталоном."""
        execution = self.execute(code)
        if not execution.ok:
            return Evaluation(execution)
        comparison, error = self.compare(execution.step_path, reference_step)
        return Evaluation(execution, comparison, error)

    def execute_many(self, codes: Iterable[str]) -> list[ExecutionResult]:
        """Запускает коды параллельно, порядок сохраняется."""
        with ThreadPoolExecutor(len(self._workers)) as threads:
            return list(threads.map(self.execute, codes))

    def evaluate_many(self, pairs: Iterable[tuple[str, str | Path]]) -> list[Evaluation]:
        """evaluate для пар (код, эталон) параллельно, порядок сохраняется."""
        with ThreadPoolExecutor(len(self._workers)) as threads:
            return list(threads.map(lambda pair: self.evaluate(*pair), pairs))
