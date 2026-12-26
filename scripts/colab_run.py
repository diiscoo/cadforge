"""Запуск в Colab: `python scripts/colab_run.py <конфиг> <режим> <репозиторий>`.

Конфиг: sft/v2, grpo/v1 и т. п. Режим: tests (проверка в Linux), smoke (несколько шагов), full.
Логика живёт здесь, а не в ноутбуке: его тогда не нужно менять при каждой правке.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAD_VENV = Path("/content/cad-venv")
CAD_PYTHON = CAD_VENV / "bin" / "python"
# Версии закреплены: обновление библиотек не должно менять результат обучения.
PACKAGES = ["unsloth==2026.12.15", "trl==1.20.0"]
TESTS = ["executor", "sandbox", "metrics", "families", "testset", "reward"]


def sh(*args, **env: str) -> None:
    subprocess.run([str(a) for a in args], cwd=ROOT, env=os.environ | env, check=True)


def install_cad(*extra: str) -> None:
    """CadQuery в отдельном окружении: его версии конфликтуют с библиотеками обучения."""
    if not CAD_PYTHON.exists():
        sh("uv", "venv", "--python", "3.11", CAD_VENV)
    sh("uv", "pip", "install", "-q", "--python", CAD_PYTHON, "-e", ".", *extra)


def commands(config: str, mode: str, repo: str) -> tuple[list[str], bool]:
    """Команда обучения и нужен ли ей CadQuery."""
    kind = config.split("/")[0]
    if kind not in ("sft", "grpo") or mode not in ("smoke", "full"):
        raise SystemExit(f"не понимаю конфиг {config} и режим {mode}")
    path = f"configs/{config}.yaml"
    command = ["-m", f"cadforge.train.{kind}", "--config", path, "--repo", repo]
    return command + (["--smoke"] if mode == "smoke" else []), kind == "grpo"


def main(config: str, mode: str, repo: str) -> None:
    if mode == "tests":
        install_cad("pytest", "pytest-xdist")
        sh(CAD_PYTHON, "-m", "pytest", "-q", "-n", "2", *[f"tests/test_{t}.py" for t in TESTS])
        return
    command, needs_cad = commands(config, mode, repo)
    # После остановки ячейки обучение может жить в фоне и писать чекпоинты поверх новых.
    subprocess.run(["pkill", "-9", "-f", "cadforge.train"], check=False)
    sh("uv", "pip", "install", "-q", "--system", *PACKAGES)
    if needs_cad:
        install_cad()
    sh(sys.executable, *command, CADFORGE_WORKER_PYTHON=str(CAD_PYTHON) if needs_cad else "")


if __name__ == "__main__":
    main(*sys.argv[1:])
