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
