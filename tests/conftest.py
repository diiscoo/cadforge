from pathlib import Path

import pytest

from cadforge.executor import CadExecutor


@pytest.fixture(scope="session")
def executor():
    with CadExecutor(workers=4) as instance:
        yield instance


@pytest.fixture(scope="session")
def make_step(executor):
    """Строит деталь из выражения CadQuery и возвращает путь к STEP."""

    def build(expression: str):
        result = executor.execute(f"import cadquery as cq\nresult = {expression}")
        assert result.ok, result.error
        return result.step_path

    return build


@pytest.fixture
def generated():
    """Папка сгенерированных данных. В git их нет, поэтому без них тест пропускается."""
    root = Path(__file__).resolve().parents[1] / "data" / "generated"
    if not all((root / name / "manifest.json").exists() for name in ("v1", "mix-v1")):
        pytest.skip("данные не сгенерированы: cadforge.data.generate и generate_mix")
    return root
