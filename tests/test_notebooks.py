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


def test_colab_run_builds_commands_for_every_config():
    spec = importlib.util.spec_from_file_location("colab_run", ROOT / "scripts" / "colab_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path in [*(ROOT / "configs" / "sft").glob("*"), *(ROOT / "configs" / "grpo").glob("*")]:
        name = f"{path.parent.name}/{path.stem}"
        command, needs_cad = module.commands(name, "smoke", "user/repo")
        assert (ROOT / command[3]).exists() and command[-1] == "--smoke"
        assert needs_cad == name.startswith("grpo")
    with pytest.raises(SystemExit):
        module.commands("v2", "full", "user/repo")
