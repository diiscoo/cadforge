import math

import pytest

from cadforge.executor import Evaluation, ExecutionResult, Status
from cadforge.metrics import Comparison
from cadforge.metrics.summary import is_exact, summarize

BOX = "cq.Workplane().box(40, 20, 3)"
PLATE = f"{BOX}.faces('>Z').workplane().pushPoints([(-15,0),(15,0)]).hole(4.5)"
# Несимметричная деталь: правильный поворот у неё один.
BRACKET = (
    "cq.Workplane().box(40,20,3,centered=False)"
    ".union(cq.Workplane().box(3,20,30,centered=False))"
    ".union(cq.Workplane().box(10,4,12,centered=False))"
)


@pytest.fixture(scope="module")
def compare(executor, make_step):
    def run(candidate, reference):
        result, error = executor.compare(make_step(candidate), make_step(reference))
        assert error is None
        return result

    return run


@pytest.mark.parametrize("part", [BOX, PLATE, BRACKET, "cq.Workplane().sphere(5)"])
def test_identical_parts(compare, part):
    result = compare(part, part)
    assert result.iou == pytest.approx(1, abs=1e-4)
    assert result.iou_aligned == pytest.approx(1, abs=1e-4)
    assert result.chamfer == pytest.approx(0, abs=1e-6)
    assert result.max_bbox_error_mm < 1e-4
    assert result.volume_ratio == pytest.approx(1, abs=1e-6)


def test_position_does_not_matter(compare):
    result = compare(f"{PLATE}.translate((100, -50, 7))", PLATE)
    assert result.iou == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize(
    ("axis", "angle"),
    [((1, 0, 0), 90), ((0, 1, 0), 90), ((0, 0, 1), 90), ((0, 0, 1), 180), ((1, 0, 0), 270)],
)
def test_axis_rotation_is_found(compare, axis, angle):
    result = compare(f"{BRACKET}.rotate((0,0,0), {axis}, {angle})", BRACKET)
    assert result.iou < 0.9
    assert result.iou_aligned == pytest.approx(1, abs=1e-3)
    assert result.max_bbox_error_mm < 1e-3
    assert result.chamfer < 0.02


def test_mirrored_part_is_not_equal(compare):
    """Зеркальная деталь — другая деталь, поворотом её не получить."""
    assert compare(f"{BRACKET}.mirror('XY')", BRACKET).iou_aligned < 0.95


@pytest.mark.parametrize(
    ("candidate", "reference", "iou"),
    [
        ("cq.Workplane().box(10,10,10)", "cq.Workplane().box(20,10,10)", 0.5),
        ("cq.Workplane().box(20,20,20)", "cq.Workplane().box(10,10,10)", 0.125),
        (BOX, PLATE, 1 - 2 * math.pi * 2.25**2 / 800),
        ("cq.Workplane().circle(5).extrude(4)", "cq.Workplane().rect(10,10).extrude(4)",
         math.pi / 4),
    ],
)  # fmt: skip
def test_iou_matches_formula(compare, candidate, reference, iou):
    assert compare(candidate, reference).iou == pytest.approx(iou, abs=3e-3)


def test_iou_is_symmetric(compare):
    assert compare(PLATE, BRACKET).iou_aligned == pytest.approx(
        compare(BRACKET, PLATE).iou_aligned, abs=1e-3
    )


def test_iou_matches_kernel_boolean(compare):
    """Независимая сверка: IoU по сеткам против точной булевой операции CAD-ядра."""
    import cadquery as cq

    a = cq.Workplane().box(20, 14, 10).edges("|Z").fillet(3)
    b = cq.Workplane().circle(8).extrude(10)
    centered_b = b.translate((0, 0, -5))
    common = a.intersect(centered_b).val().Volume()
    exact = common / (a.val().Volume() + b.val().Volume() - common)
    got = compare(
        "cq.Workplane().box(20,14,10).edges('|Z').fillet(3)", "cq.Workplane().circle(8).extrude(10)"
    )
    assert got.iou == pytest.approx(exact, abs=3e-3)


def test_wrong_scale_is_visible(compare):
    """Дюймы вместо миллиметров не должны прятаться за нормализацией."""
    result = compare("cq.Workplane().box(4,2,0.3)", BOX)
    assert result.iou_aligned == pytest.approx(0.001, abs=1e-4)
    assert result.bbox_error_mm == pytest.approx((36, 18, 2.7), abs=1e-3)
    assert result.volume_ratio == pytest.approx(0.001, rel=1e-3)
    assert result.chamfer > 0.1


def test_chamfer_grows_with_error(compare):
    values = [compare(f"cq.Workplane().box({n},20,3)", BOX).chamfer for n in (40, 44, 60)]
    assert values == sorted(values)
    assert values[0] < values[1] < values[2]


def test_two_separate_solids(compare):
    part = "cq.Workplane().pushPoints([(0,0),(20,0)]).box(5,5,5)"
    assert compare(part, part).iou == pytest.approx(1, abs=1e-4)


def test_comparison_is_deterministic(compare):
    assert compare(PLATE, BRACKET) == compare(PLATE, BRACKET)


def test_broken_reference_is_reported(executor, make_step, tmp_path):
    broken = tmp_path / "broken.step"
    broken.write_text("not a step file")
    result, error = executor.compare(make_step(BOX), broken)
    assert result is None
    assert error


def test_evaluate_many(executor, make_step):
    reference = make_step(BOX)
    good = f"import cadquery as cq\nresult = {BOX}"
    first, second = executor.evaluate_many([(good, reference), ("import os", reference)])
    assert first.comparison.iou == pytest.approx(1, abs=1e-4)
    assert second.comparison is None
    assert second.execution.status is Status.FORBIDDEN


@pytest.mark.parametrize(
    ("candidate", "exact"),
    [
        (PLATE, True),
        (f"{PLATE}.rotate((0,0,0),(1,0,0),90)", True),
        (BOX, False),
        (PLATE.replace("4.5", "4"), False),
        (PLATE.replace("20, 3", "20, 3.1"), False),
        (f"{BOX}.faces('>Z').workplane().center(9, 4).hole(4.5)", False),
    ],
    ids=["same", "rotated", "no_holes", "wrong_hole", "wrong_thickness", "one_hole"],
)
def test_exact_match(compare, candidate, exact):
    assert is_exact(compare(candidate, PLATE)) is exact


def test_misplaced_hole_is_not_exact(compare):
    """Объём и габариты верные, IoU выше 0.99, но отверстие не там. Прежний порог это пропускал."""
    part = "cq.Workplane('XY').box(100, 60, 10).faces('>Z').workplane().center({}, 0).hole(5)"
    got = compare(part.format(20), part.format(24))
    assert got.iou_aligned > 0.99 and got.volume_ratio == pytest.approx(1, abs=1e-6)
    assert not is_exact(got)


def test_same_part_built_differently_is_exact(compare):
    """Другой порядок построения даёт другую сетку, но деталь та же."""
    ring = "cq.Workplane('XY').circle(30).extrude(8).faces('>Z').workplane()"
    first = f"{ring}.polarArray(20, 0, 360, 6).hole(5)"
    second = f"{ring}.polarArray(20, 180, -360, 6).hole(5)"
    assert is_exact(compare(first, second))


def test_summary_counts_failures_as_zero():
    perfect = Comparison(1.0, 1.0, 0.0, (0.0, 0.0, 0.0), 1.0, 0.0)
    summary = summarize(
        [
            Evaluation(ExecutionResult(Status.OK), perfect),
            Evaluation(ExecutionResult(Status.EMPTY)),
            Evaluation(ExecutionResult(Status.TIMEOUT)),
            Evaluation(ExecutionResult(Status.OK), None, "timeout"),
        ]
    )
    assert summary["execution_rate"] == 0.75
    assert summary["valid_rate"] == 0.5
    assert summary["mean_iou"] == 0.25
    assert summary["mean_iou_aligned_compared"] == 1.0
    assert summary["exact_rate"] == 0.25
    low, high = summary["ci95"]["exact_rate"]
    assert 0 <= low < 0.25 < high <= 1
    assert summary["n_compared"] == 1
    assert summary["n_comparison_errors"] == 1
    assert summary["statuses"] == {"ok": 2, "empty": 1, "timeout": 1}


def test_interval_is_honest_when_nothing_succeeds():
    summary = summarize([Evaluation(ExecutionResult(Status.TIMEOUT))] * 306)
    low, high = summary["ci95"]["exact_rate"]
    assert low == 0
    assert high == pytest.approx(0.0124, abs=1e-3)


def test_summary_of_nothing():
    with pytest.raises(ValueError):
        summarize([])
