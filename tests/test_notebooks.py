import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_notebooks", ROOT / "scripts" / "build_notebooks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_colab_check_is_up_to_date():
    """Если упало: `uv run python scripts/build_notebooks.py`."""
    builder = _builder()
    assert builder.COLAB_CHECK.read_text(encoding="utf-8") == builder.render_colab_check()


def test_sft_is_up_to_date():
    builder = _builder()
    assert builder.SFT.read_text(encoding="utf-8") == builder.render_sft()


@pytest.mark.parametrize("name", ["render_colab_check", "render_sft"])
def test_code_cells_compile(name):
    notebook = json.loads(getattr(_builder(), name)())
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(code) == 3
    for cell in code:
        compile("".join(cell["source"]), cell["id"], "exec")
