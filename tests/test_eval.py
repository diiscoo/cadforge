import json

import pytest
import yaml

from cadforge.eval.backends import Answer
from cadforge.eval.rescore import rescore
from cadforge.eval.run import ROOT, EvalConfig, run
from cadforge.eval.table import (
    render_overview,
    render_repeats,
    render_table,
    update_readme,
)
from cadforge.prompts import build_messages, extract_code, format_answer

CODE = "import cadquery as cq\nresult = cq.Workplane().box(1, 1, 1)\n"


@pytest.mark.parametrize(
    "answer",
    [
        format_answer(CODE),
        f"Here is the code:\n```python\n{CODE}```\nHope it helps!",
        f"```\n{CODE}```",
        f"```py\n{CODE}",  # ответ обрезан
        CODE,
        f"<think>```python\nwrong\n```</think>\n```python\n{CODE}```",
        f"```python\n{CODE}```\n```python\nsecond = 1\n```",
    ],
)
def test_extract_code(answer):
    assert extract_code(answer) == CODE


def test_messages():
    messages = build_messages("A box.", [("A cube.", CODE)])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert extract_code(messages[2]["content"]) == CODE
    assert messages[-1]["content"] == "A box."


class Scripted:
    """Отвечает заготовленными текстами и считает обращения."""

    def __init__(self, answers, fail_after=None):
        self.answers, self.fail_after, self.asked = answers, fail_after, []

    def generate(self, items, chats):
        for n, item in enumerate(items):
            if n == self.fail_after:
                raise KeyboardInterrupt
            self.asked.append(item.id)
            yield Answer(self.answers(item), truncated=False)


@pytest.fixture
def testset(monkeypatch):
    """Маленький набор, не зависящий от сгенерированных данных."""
    from cadforge.eval import run as module
    from cadforge.eval.sets import load_set

    items = load_set("testset", allow_draft=True)[:6]
    monkeypatch.setattr(module, "load_set", lambda name, allow_draft=False: items)
    return items


CONFIG = EvalConfig(name="scripted", backend="scripted", model="none", gallery_size=3)


def test_perfect_model_gets_perfect_score(testset, tmp_path):
    config = EvalConfig(name="oracle", backend="oracle", model="oracle", gallery_size=3)
    metrics = run(config, "testset", out_root=tmp_path, workers=3)["metrics"]
    assert metrics["exact_rate"] == metrics["valid_rate"] == 1
    assert metrics["mean_iou"] == pytest.approx(1, abs=1e-4)
    out = tmp_path / "testset" / "oracle"
    assert (out / "gallery.html").read_text().count("<article>") == 3
    assert len(list((out / "images").glob("*.png"))) == 6


def test_useless_model_gets_zero(testset, tmp_path):
    summary = run(CONFIG, "testset", out_root=tmp_path, workers=3, backend=Scripted(lambda i: "?"))
    assert summary["metrics"]["exact_rate"] == summary["metrics"]["mean_iou"] == 0
    assert summary["metrics"]["statuses"] == {"syntax_error": 6}


def test_interrupted_run_continues(testset, tmp_path):
    def answer(item):
        return format_answer(item.code)

    with pytest.raises(KeyboardInterrupt):
        run(CONFIG, "testset", out_root=tmp_path, workers=3, backend=Scripted(answer, 4))
    second = Scripted(answer)
    summary = run(CONFIG, "testset", out_root=tmp_path, workers=3, backend=second)
    assert second.asked == [i.id for i in testset[4:]]
    assert summary["metrics"]["exact_rate"] == 1


def test_changed_config_discards_old_answers(testset, tmp_path):
    run(CONFIG, "testset", out_root=tmp_path, workers=3, backend=Scripted(lambda i: "?"))
    changed = EvalConfig(**vars(CONFIG) | {"max_tokens": 10})
    backend = Scripted(lambda i: "?")
    run(changed, "testset", out_root=tmp_path, workers=3, backend=backend)
    assert len(backend.asked) == 6


def test_draft_testset_needs_explicit_flag(monkeypatch):
    from cadforge.eval import sets

    parts = sets.load_testset()
    draft = type(parts[0])(**vars(parts[0]) | {"status": "draft"})
    monkeypatch.setattr(sets, "load_testset", lambda: [draft])
    with pytest.raises(ValueError, match="непроверенных"):
        sets.load_set("testset")


def test_readme_table_is_replaced_in_place():
    text = "a\n<!-- results:val -->\nold\n<!-- /results:val -->\nb\n"
    once = update_readme(text, "val", "new")
    assert once == "a\n<!-- results:val -->\nnew\n<!-- /results:val -->\nb\n"
    assert update_readme(once, "val", "new") == once
    with pytest.raises(ValueError):
        update_readme("no markers", "val", "new")


def test_overview_marks_missing_runs(testset, tmp_path):
    run(CONFIG, "testset", out_root=tmp_path, workers=3, backend=Scripted(lambda i: "?"))
    spec = {"sets": {"testset": "Мой набор"}, "models": {"scripted": "Проба", "absent": "Нет"}}
    table = render_overview(tmp_path, spec)
    assert "| Проба (`scripted`) | 0.0" in table and "absent" not in table
    spec = {"sets": {"testset": "Мой набор"}, "runs": {"Награда": ["scripted", "scripted"]}}
    assert "| Награда | 0.0 и 0.0, среднее 0.0 |" in render_repeats(tmp_path, spec)


def test_table_refuses_different_data(testset, tmp_path):
    summary = run(CONFIG, "testset", out_root=tmp_path, workers=3, backend=Scripted(lambda i: "?"))
    assert "| scripted | 0.0" in render_table([summary])
    other = json.loads(json.dumps(summary)) | {"data_sha256": "other"}
    with pytest.raises(ValueError, match="разных данных"):
        render_table([summary, other])


def test_subsample_covers_all_unseen_families(generated):
    from cadforge.eval.sets import load_set, subsample

    items = load_set("test_ood")
    sample = subsample(items, 150)
    assert len({i.id for i in sample}) == 150
    assert {i.category for i in sample} == {i.category for i in items}
    assert subsample(items, None) == items


def test_nf4_rounding():
    import numpy as np

    from cadforge.eval.nf4 import LEVELS, round_nf4

    weight = np.random.default_rng(0).normal(size=(8, 128)).astype(np.float32)
    rounded = round_nf4(weight)
    blocks, original = rounded.reshape(-1, 64), weight.reshape(-1, 64)
    assert max(len(np.unique(b)) for b in blocks) <= 16
    # Крайнее число блока сохраняется, погрешность не больше половины шага между уровнями.
    scale = np.abs(original).max(axis=1)
    assert np.allclose(np.abs(blocks).max(axis=1), scale)
    step = np.diff(LEVELS).max() / 2
    assert (np.abs(blocks - original).max(axis=1) <= scale * step + 1e-6).all()
    assert np.allclose(round_nf4(rounded), rounded)
    assert not round_nf4(np.zeros((1, 64))).any()


def test_nf4_base_keeps_old_answers_valid():
    from dataclasses import replace

    from cadforge.eval.run import _fingerprint

    config = EvalConfig(name="a", backend="mlx", model="m")
    assert _fingerprint(config, []) != _fingerprint(replace(config, nf4_base=True), [])


def test_rescore_is_repeatable(tmp_path):
    good = {
        "iou": 1.0,
        "iou_aligned": 1.0,
        "chamfer": 0.0,
        "bbox_error_mm": [0, 0, 0],
        "volume_ratio": 1.0,
        "relative_bbox_error": 0.0,
    }
    comparisons = [good, good | {"iou_aligned": 0.993}, None]
    rows = [
        json.dumps({"id": str(i), "exact": True, "comparison": c})
        for i, c in enumerate(comparisons)
    ]
    (tmp_path / "results.jsonl").write_text("\n".join(rows) + "\n")
    metrics = {"n": 3, "exact_rate": 2 / 3, "ci95": {"exact_rate": [0, 1]}}
    (tmp_path / "summary.json").write_text(json.dumps({"metrics": metrics}))
    assert rescore(tmp_path) == pytest.approx((2 / 3, 1 / 3))
    assert rescore(tmp_path) == pytest.approx((1 / 3, 1 / 3))


def test_both_readmes_show_the_same_runs():
    ru, en = (
        yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        for name in ("results.yaml", "results_en.yaml")
    )
    assert list(ru["sets"]) == list(en["sets"])
    assert list(ru["models"]) == list(en["models"])
    assert list(ru["rewards"]["sets"]) == list(en["rewards"]["sets"])
    assert list(ru["rewards"]["runs"].values()) == list(en["rewards"]["runs"].values())
