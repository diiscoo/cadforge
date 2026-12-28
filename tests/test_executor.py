import math
from pathlib import Path

import pytest

from cadforge.executor import CadExecutor, Limits, Status

ROOT = Path(__file__).resolve().parents[1]
W = "cq.Workplane('XY')"

# (название, выражение, объём по формуле, габариты)
PARTS = [
    ("box", f"{W}.box(40, 20, 3)", 2400, (40, 20, 3)),
    ("cylinder", f"{W}.circle(5).extrude(12)", math.pi * 25 * 12, (10, 10, 12)),
    ("sphere", f"{W}.sphere(5)", 4 / 3 * math.pi * 125, (10, 10, 10)),
    (
        "plate_two_holes",
        f"{W}.box(40,20,3).faces('>Z').workplane().pushPoints([(-15,0),(15,0)]).hole(4.5)",
        2400 - 2 * math.pi * 2.25**2 * 3,
        (40, 20, 3),
    ),
    (
        "tube",
        f"{W}.circle(10).circle(6).extrude(20)",
        math.pi * (100 - 36) * 20,
        (20, 20, 20),
    ),
    ("hexagon", f"{W}.polygon(6, 10).extrude(4)", 3 * math.sqrt(3) / 2 * 25 * 4, None),
    ("l_bracket", f"{W}.box(30,20,3).union({W}.box(3,20,30))", 1800 * 2 - 180, (30, 20, 30)),
    ("cut", f"{W}.box(10,10,10).cut({W}.box(5,5,10))", 750, (10, 10, 10)),
    ("intersect", f"{W}.box(10,10,10).intersect({W}.box(4,20,20))", 400, (4, 10, 10)),
    (
        "chamfer",
        f"{W}.box(10,10,10).edges('|Z').chamfer(1)",
        1000 - 4 * 0.5 * 10,
        (10, 10, 10),
    ),
    (
        "fillet",
        f"{W}.box(10,10,10).edges('|Z').fillet(2)",
        1000 - (4 - math.pi) * 4 * 10,
        (10, 10, 10),
    ),
    ("fillet_all", f"{W}.box(10,10,10).edges().fillet(2)", None, (10, 10, 10)),
    ("cone", "cq.Solid.makeCone(5, 0, 8)", math.pi * 25 * 8 / 3, (10, 10, 8)),
    ("slot", f"{W}.slot2D(20, 6).extrude(5)", (14 * 6 + math.pi * 9) * 5, (20, 6, 5)),
    ("shell", f"{W}.box(20,20,20).faces('>Z').shell(-2)", 8000 - 16 * 16 * 18, (20, 20, 20)),
    (
        "revolve",
        f"{W}.moveTo(10,0).rect(4,6).revolve(360,(0,0,0),(0,1,0))",
        2 * math.pi * 10 * 24,
        (24, 6, 24),
    ),
    ("loft", f"{W}.rect(10,10).workplane(offset=9).rect(4,4).loft()", 3 * (100 + 16 + 40), None),
    ("tiny", f"{W}.box(0.1, 0.1, 0.1)", 0.001, (0.1, 0.1, 0.1)),
    ("large", f"{W}.box(5000, 10, 10)", 500_000, (5000, 10, 10)),
    ("two_solids", f"{W}.pushPoints([(0,0),(20,0)]).box(5,5,5)", 250, (25, 5, 5)),
    ("shape_not_workplane", f"{W}.box(2,3,4).val()", 24, (2, 3, 4)),
    ("assembly", f"cq.Assembly().add({W}.box(2,3,4))", 24, (2, 3, 4)),
    (
        # Пересечение считается один раз: 1000 + 1000 - 500.
        "overlapping_solids",
        "cq.Workplane(obj=cq.Compound.makeCompound([cq.Solid.makeBox(10,10,10), "
        "cq.Solid.makeBox(10,10,10,cq.Vector(5,0,0))]))",
        1500,
        (15, 10, 10),
    ),
]


@pytest.mark.parametrize(
    ("expression", "volume", "bbox"), [p[1:] for p in PARTS], ids=[p[0] for p in PARTS]
)
def test_valid_parts(executor, expression, volume, bbox):
    result = executor.execute(f"import cadquery as cq\nresult = {expression}")
    assert result.ok, result.error
    if volume:
        assert result.volume_mm3 == pytest.approx(volume, rel=1e-5)
    if bbox:
        assert result.bbox_mm == pytest.approx(bbox, abs=1e-3)
    assert result.step_path.stat().st_size > 0
    assert result.stl_path.stat().st_size > 0


FAILURES = [
    ("syntax", "result = (", Status.SYNTAX_ERROR),
    ("null_byte", "x = 1\0", Status.SYNTAX_ERROR),
    ("deep_nesting", "x = " + "(" * 5000 + ")" * 5000, Status.SYNTAX_ERROR),
    ("not_code", "Вот код детали:", Status.SYNTAX_ERROR),
    ("name_error", "result = foo", Status.RUNTIME_ERROR),
    ("wrong_method", f"result = {W}.boxx(1,1,1)", Status.RUNTIME_ERROR),
    ("kernel_error", f"result = {W}.box(5,5,5).edges().fillet(50)", Status.RUNTIME_ERROR),
    ("recursion", "def f(): return f()\nf()", Status.RUNTIME_ERROR),
    ("no_result", f"part = {W}.box(1,1,1)", Status.NO_RESULT),
    ("result_is_number", "result = 42", Status.NO_RESULT),
    ("result_is_none", "result = None", Status.NO_RESULT),
    ("empty_workplane", f"result = {W}", Status.EMPTY),
    ("only_face", f"result = {W}.box(5,5,5).faces('>Z')", Status.EMPTY),
    ("only_sketch", f"result = {W}.rect(5,5)", Status.EMPTY),
    ("everything_cut", f"result = {W}.box(5,5,5).cut({W}.box(9,9,9))", Status.EMPTY),
    ("huge_part", f"result = {W}.box(1e6,1,1)", Status.INVALID),
]


@pytest.mark.parametrize(
    ("code", "status"), [f[1:] for f in FAILURES], ids=[f[0] for f in FAILURES]
)
def test_failures_have_clear_status(executor, code, status):
    result = executor.execute(f"import cadquery as cq\n{code}")
    assert result.status is status, result.error
    assert result.error
    assert result.step_path is None


def test_error_points_to_line(executor):
    result = executor.execute("import cadquery as cq\n\nresult = missing")
    assert "строка 3" in result.error
    assert "NameError" in result.error


def test_execution_rate_counts_bad_geometry_as_executed(executor):
    result = executor.execute("import cadquery as cq\nresult = cq.Workplane()")
    assert result.executed
    assert not result.ok


def test_too_long_code_is_rejected(executor):
    assert executor.execute("#" * 20_001).status is Status.FORBIDDEN


def test_imports_and_show_object(executor):
    code = (
        "from cadquery import Workplane\nfrom math import pi\nimport math\n"
        "result = Workplane().box(1, 1, math.sqrt(4))\nshow_object(result)\nprint(pi)"
    )
    assert executor.execute(code).ok


def test_jobs_do_not_share_state(executor):
    code = "import cadquery as cq\nleak = 1\nresult = cq.Workplane().box(1,1,1)"
    probe = "import cadquery as cq\nresult = cq.Workplane().box(leak,1,1)"
    executor.execute_many([code] * 8)
    assert {r.status for r in executor.execute_many([probe] * 8)} == {Status.RUNTIME_ERROR}


def test_execute_many_keeps_order(executor):
    codes = [f"import cadquery as cq\nresult = cq.Workplane().box({n},1,1)" for n in range(1, 21)]
    results = executor.execute_many(codes)
    assert [r.volume_mm3 for r in results] == pytest.approx(list(range(1, 21)))


def test_worker_recovers_after_death(tmp_path):
    code = "import cadquery as cq\nresult = cq.Workplane().box(1,1,1)"
    with CadExecutor(artifacts_dir=tmp_path / "out") as executor:
        executor._workers[0]._process.kill()
        assert executor.execute(code).status is Status.INTERNAL_ERROR
        result = executor.execute(code)
        assert result.ok
        root = executor._root
    assert not root.exists()
    assert result.step_path.exists()  # artifacts_dir не удаляется


@pytest.mark.parametrize("error", [PermissionError, ProcessLookupError])
def test_close_survives_worker_dying_at_the_same_moment(monkeypatch, error):
    """Процесс умер между poll() и killpg(): закрытие не должно падать."""
    executor = CadExecutor()
    worker = executor._workers[0]

    def already_dead(pid, signal):
        worker._process.kill()
        raise error

    monkeypatch.setattr("cadforge.executor.pool.os.killpg", already_dead)
    executor.close()
    assert worker._process.returncode is not None


def test_shipped_config_is_valid():
    assert Limits.from_yaml(ROOT / "configs" / "executor.yaml") == Limits()


def test_limits_reject_nonsense():
    with pytest.raises(ValueError, match="timeout_s"):
        Limits(timeout_s=0)
