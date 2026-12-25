"""Собирает ноутбуки из исходников репозитория: `uv run python scripts/build_notebooks.py`.

Ноутбуки не правим руками. Тест проверяет, что файл в git совпадает со сборкой.
"""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB_CHECK = ROOT / "notebooks" / "00_colab_check.ipynb"
SFT = ROOT / "notebooks" / "01_sft.ipynb"

INTRO = """\
# CADForge: проверка Colab

Проверяет, что CadQuery ставится и работает в этой среде и что виден GPU.
Ключи и аккаунты, кроме входа в Google, не нужны.

1. **Среда выполнения → Сменить среду выполнения → T4 GPU**.
2. **Среда выполнения → Выполнить все**.
3. Внизу должно появиться `ИТОГ: CadQuery OK, GPU OK`.

CadQuery ставится в отдельное окружение `cad-venv`, чтобы его зависимости
не конфликтовали с PyTorch и Unsloth."""

INSTALL = """\
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/content") if Path("/content").is_dir() else Path.cwd()
CAD_PYTHON = WORK / "cad-venv" / "bin" / "python"


def sh(*args):
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    print(result.stdout + result.stderr)
    result.check_returncode()


if shutil.which("uv") is None:
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")
if not CAD_PYTHON.exists():
    sh("uv", "venv", "--python", "3.11", WORK / "cad-venv")
sh("uv", "pip", "install", "--python", CAD_PYTHON, *{requirements!r})"""

SMOKE = """\
SMOKE = {source!r}

smoke_path = WORK / "smoke.py"
smoke_path.write_text(SMOKE, encoding="utf-8")
smoke = subprocess.run([str(CAD_PYTHON), str(smoke_path)], capture_output=True, text=True)
print(smoke.stdout + smoke.stderr)
cad_ok = smoke.returncode == 0"""

GPU = """\
gpu_ok = False
if shutil.which("nvidia-smi"):
    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True)
    gpu_ok = gpu.returncode == 0
    print(gpu.stdout + gpu.stderr)

print(f"ИТОГ: CadQuery {'OK' if cad_ok else 'ОШИБКА'}, GPU {'OK' if gpu_ok else 'НЕ НАЙДЕН'}")"""


SFT_INTRO = """\
# CADForge: обучение SFT (QLoRA)

Перед запуском: секрет `HF_TOKEN` в Colab (значок ключа слева) и среда **T4 GPU**.

Чекпоинты уходят в приватный репозиторий. Если Colab отключился, просто запусти всё снова:
обучение продолжится с последнего чекпоинта."""

SFT_PARAMS = """\
CONFIG = "v2"  # имя файла из configs/sft: v2, v1, v1_cadcoder
MODE = "smoke"  # tests: проверка исполнителя в Linux, smoke: 20 шагов, full: всё обучение
REPO = "discomake/cadforge"
"""

SFT_SETUP = """\
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from google.colab import userdata
from huggingface_hub import hf_hub_download

ENV = os.environ | {"HF_TOKEN": userdata.get("HF_TOKEN"), "PYTHONPATH": "/content/cadforge/src"}
PROJECT = Path("/content/cadforge")


def sh(*args):
    # Вывод построчно: иначе ход обучения не виден до самого конца.
    process = subprocess.Popen(
        [str(a) for a in args],
        cwd=PROJECT,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"команда завершилась с кодом {process.returncode}")


bundle = hf_hub_download(REPO, "bundle.tar.gz", token=ENV["HF_TOKEN"], force_download=True)
shutil.rmtree(PROJECT, ignore_errors=True)
PROJECT.mkdir()
with tarfile.open(bundle) as archive:
    archive.extractall(PROJECT, filter="data")
if shutil.which("uv") is None:
    sh(sys.executable, "-m", "pip", "install", "-q", "uv")"""

SFT_RUN = """\
if MODE == "tests":
    python = "/content/cad-venv/bin/python"
    sh("uv", "venv", "--clear", "--python", "3.11", "/content/cad-venv")
    sh("uv", "pip", "install", "-q", "--python", python, "-e", ".", "pytest", "pytest-xdist")
    files = ["executor", "sandbox", "metrics", "families", "testset"]
    sh(python, "-m", "pytest", "-q", "-n", "2", *[f"tests/test_{name}.py" for name in files])
else:
    sh("uv", "pip", "install", "-q", "--system", *{packages!r})
    extra = ["--smoke"] if MODE == "smoke" else []
    config = f"configs/sft/{CONFIG}.yaml"
    sh(sys.executable, "-m", "cadforge.train.sft", "--config", config, "--repo", REPO, *extra)"""

# Версии закреплены: обновление библиотек не должно менять результат обучения.
SFT_PACKAGES = ["unsloth==2026.12.15", "trl==1.20.0"]


def _cell(kind: str, index: int, source: str) -> dict:
    cell = {
        "cell_type": kind,
        "id": f"cell-{index}",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def render_colab_check() -> str:
    """Возвращает JSON ноутбука проверки среды."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    smoke_source = (ROOT / "src" / "cadforge" / "smoke.py").read_text(encoding="utf-8")
    sources = [
        ("markdown", INTRO),
        ("code", INSTALL.replace("{requirements!r}", repr(project["dependencies"]))),
        ("code", SMOKE.replace("{source!r}", repr(smoke_source))),
        ("code", GPU),
    ]
    return _notebook(sources)


def render_sft() -> str:
    """Возвращает JSON ноутбука обучения."""
    return _notebook(
        [
            ("markdown", SFT_INTRO),
            ("code", SFT_PARAMS),
            ("code", SFT_SETUP),
            ("code", SFT_RUN.replace("{packages!r}", repr(SFT_PACKAGES))),
        ]
    )


def _notebook(sources: list[tuple[str, str]]) -> str:
    notebook = {
        "cells": [_cell(kind, i, source) for i, (kind, source) in enumerate(sources)],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    for path, render in ((COLAB_CHECK, render_colab_check), (SFT, render_sft)):
        path.write_text(render(), encoding="utf-8")
        print(f"Записан {path.relative_to(ROOT)}")
