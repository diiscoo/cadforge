"""Случайные сочетания: учебный код сверяется с независимым эталоном из простых тел."""

import re

import pytest

from cadforge.data.compose import BASES, Area, compose
from cadforge.data.generate import rejection

PER_BASE = 30
# Число ступеней, отверстий и т. п. в тексте записано словами.
WORDED = re.compile(r"^(bolt_count|hole_count)")


def batch(name):
    return [compose(name, f"test/{name}/{i}") for i in range(PER_BASE)]


@pytest.mark.parametrize("name", BASES)
def test_volume_and_size_match_description(executor, name):
    drafts = batch(name)
    for draft, result in zip(
        drafts, executor.execute_many([d.code() for d in drafts]), strict=True
    ):
        assert rejection(draft, result) is None, (result, draft.bbox, draft.code())
        assert result.volume_mm3 == pytest.approx(draft.volume, rel=1e-5), draft.code()


@pytest.mark.parametrize("name", BASES)
def test_shape_matches_independent_reference(executor, name):
    """Объём не заметит отверстие не на том месте, а пересечение тел заметит."""
    drafts = batch(name)[:12]
    references = executor.execute_many([d.reference_code() for d in drafts])
    assert all(r.ok for r in references), [r.error for r in references]
    pairs = [(d.code(), r.step_path) for d, r in zip(drafts, references, strict=True)]
    for draft, result in zip(drafts, executor.evaluate_many(pairs), strict=True):
        assert result.comparison is not None, (result, draft.code())
        assert result.comparison.iou > 0.9995, (result.comparison, draft.code())


@pytest.mark.parametrize("name", BASES)
def test_prompt_contains_every_dimension(name):
    for draft in batch(name):
        for _, text in draft.prompts(3):
            numbers = {float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)}
            for param, value in draft.params.items():
                named = param in draft.screws and draft.screws[param] in text
                assert WORDED.match(param) or value in numbers or named, (param, value, text)
            assert ",," not in text and "  " not in text and " ," not in text, text


def test_held_out_combination_never_appears():
    """bearing_block: блок с поперечным отверстием и парой отверстий сверху."""
    for i in range(400):
        kinds = compose("mix_plate", f"held/{i}").kinds
        assert not ("side_hole" in kinds and any(k.startswith("pair") for k in kinds)), kinds


def test_area_distance():
    assert Area(0, 0, 10).distance(Area(20, 0, 10)) == pytest.approx(10)
    assert Area(0, 0, 10, 4).distance(Area(0, 10, 6)) == pytest.approx(5)
    assert Area(0, 0, 10, 10).distance(Area(0, 0, 2)) < 0
    assert Area(0, 0, 10, 10).distance(Area(8, 9, 4, 4)) == pytest.approx((1 + 4) ** 0.5)


def test_same_seed_same_part():
    assert compose("mix_disc", "a").code() == compose("mix_disc", "a").code()


def test_combo_splits_share_nothing_with_train(generated):
    from cadforge.data.generate import load_split

    rows = {s: load_split(s, "mix-v1") for s in ("train", "val_combo", "test_combo")}
    signatures = {s: {r["signature"] for r in part} for s, part in rows.items()}
    assert not signatures["train"] & (signatures["val_combo"] | signatures["test_combo"])
    assert not signatures["val_combo"] & signatures["test_combo"]


def test_hard_parts_match_independent_reference(executor):
    drafts = [
        compose(name, f"hard/{i}", (5, 8)) for name in ("mix_plate", "mix_disc") for i in range(8)
    ]
    assert all(5 <= len(d.kinds) <= 8 for d in drafts)
    references = executor.execute_many([d.reference_code() for d in drafts])
    pairs = [(d.code(), r.step_path) for d, r in zip(drafts, references, strict=True)]
    for draft, result in zip(drafts, executor.evaluate_many(pairs), strict=True):
        assert result.comparison and result.comparison.iou > 0.9995, draft.code()
