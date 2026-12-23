"""Собирает ноутбуки из исходников репозитория: `uv run python scripts/build_notebooks.py`.

Ноутбуки не правим руками. Тест проверяет, что файл в git совпадает со сборкой.
"""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB_CHECK = ROOT / "notebooks" / "00_colab_check.ipynb"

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
    COLAB_CHECK.write_text(render_colab_check(), encoding="utf-8")
    print(f"Записан {COLAB_CHECK.relative_to(ROOT)}")
