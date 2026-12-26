"""Награда GRPO: верная деталь выгоднее любой уловки."""

import json
from pathlib import Path

import pytest

from cadforge.executor import CadExecutor, Evaluation, Limits
from cadforge.prompts import format_answer
from cadforge.train.grpo import GRPORunConfig, make_reward
from cadforge.train.reward import STAGES, RewardModel, bbox_score, chamfer_score, iou_score, score

ROOT = Path(__file__).resolve().parents[1]
HEAD = "import cadquery as cq\n\n"
PLATE = HEAD + (
    'result = cq.Workplane("XY").box(80, 60, 6)'
    '.faces(">Z").workplane().rect(60, 40, forConstruction=True).vertices().hole(4)\n'
)
# Та же деталь, записанная иначе: награда не должна зависеть от стиля.
OTHER_STYLE = HEAD + (
    'holes = cq.Workplane("XY").pushPoints([(30, 20), (-30, 20), (30, -20), (-30, -20)])'
    ".circle(2).extrude(20, both=True)\n"
    'result = cq.Workplane("XY").box(80, 60, 6).cut(holes)\n'
)
NO_HOLES = HEAD + 'result = cq.Workplane("XY").box(80, 60, 6)\n'
WRONG_SIZE = HEAD + 'result = cq.Workplane("XY").box(70, 60, 6)\n'
TINY = HEAD + 'result = cq.Workplane("XY").box(1, 1, 1)\n'
BROKEN = HEAD + "result = cq.Sphere(5)\n"
ESCAPE = "import os\n\nresult = os.listdir('/')\n"


@pytest.fixture(scope="module")
def rewards(executor):
    model = RewardModel(executor, "bbox")
    codes = [PLATE, OTHER_STYLE, NO_HOLES, WRONG_SIZE, TINY, BROKEN, ESCAPE]
    names = ["same", "style", "no_holes", "wrong_size", "tiny", "broken", "escape"]
    answers = [format_answer(c) for c in codes]
    return dict(zip(names, model(answers, [PLATE] * len(codes)), strict=True))


def test_correct_part_gets_full_reward_in_any_style(rewards):
    assert rewards["same"].reward == pytest.approx(1)
    assert rewards["same"].exact and rewards["style"].exact
    assert rewards["style"].reward > 0.97


def test_worse_parts_get_less(rewards):
    order = ["style", "no_holes", "wrong_size", "tiny", "broken"]
    values = [rewards[name].reward for name in order]
    assert values == sorted(values, reverse=True) and len(set(values)) == len(values)
    # Забыть отверстия должно быть заметно невыгодно, хотя IoU у такой детали 0.99.
    assert rewards["style"].reward - rewards["no_holes"].reward > 0.15


def test_code_that_fails_gets_only_format(rewards):
    for name in ("broken", "escape"):
        assert rewards[name].parts == {
            "format": 1.0, "valid": 0.0, "iou": 0.0, "chamfer": 0.0, "bbox": 0.0,
        }  # fmt: skip


@pytest.mark.parametrize(
    "answer",
    [
        PLATE,  # без ограждения
        "Here is the code:\n" + format_answer(PLATE),
        format_answer(PLATE) + "\n" + format_answer(PLATE),
        "```python\n" + PLATE,  # ответ оборван
    ],
)
def test_format_requires_exactly_one_block(executor, answer):
    result = RewardModel(executor, "exec")([answer], [PLATE])[0]
    assert result.parts["format"] == 0 and result.reward < 1


def test_executability_alone_can_be_cheated(executor):
    """Поэтому в награде нужна геометрия: любой кубик получил бы максимум."""
    tiny = format_answer(TINY)
    assert RewardModel(executor, "exec")([tiny], [PLATE])[0].reward == pytest.approx(1)
    assert RewardModel(executor, "bbox")([tiny], [PLATE])[0].reward < 0.4


def test_scores_are_monotonic_and_bounded():
    for function, inputs in (
        (iou_score, [1, 0.999, 0.99, 0.9, 0.5, 0]),
        (chamfer_score, [0, 0.02, 0.05, 0.2]),
        (bbox_score, [0, 0.01, 0.1]),
    ):
        values = [function(x) for x in inputs]
        assert values == sorted(values, reverse=True) and values[0] == 1 and values[-1] >= 0


def test_reward_function_logs_every_answer(executor, tmp_path):
    log = tmp_path / "rollouts.jsonl"
    metrics = {}
    function = make_reward(RewardModel(executor, "bbox"), log)
    values = function(
        prompts=[[{"role": "user", "content": "plate"}]] * 2,
        completions=[[{"role": "assistant", "content": format_answer(c)}] for c in (PLATE, TINY)],
        reference=[PLATE] * 2,
        log_metric=metrics.__setitem__,
    )
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["reward"] for r in rows] == values and values[0] > values[1]
    assert metrics["exact"] == 0.5 and rows[1]["prompt"] == "plate"


def test_grpo_configs_differ_only_in_reward():
    folder = ROOT / "configs" / "grpo"
    configs = {p.stem: vars(GRPORunConfig.from_yaml(p)) for p in folder.glob("v1*.yaml")}
    originals = {k: c for k, c in configs.items() if not k.endswith("_seed1")}
    assert {c["stage"] for c in originals.values()} == set(STAGES)
    common = [
        {k: v for k, v in c.items() if k not in ("name", "stage")} for c in originals.values()
    ]
    assert all(c == common[0] for c in common)
    for name in configs.keys() - originals.keys():
        original = originals[name.removesuffix("_seed1")]
        assert configs[name] == original | {"name": f"grpo_{name}", "seed": 1}


def test_failed_comparison_is_reported(executor):
    """Сбой сравнения не должен теряться: иначе верный ответ молча получил бы низкую награду."""
    execution = executor.execute(PLATE)
    result = score(
        format_answer(PLATE), Evaluation(execution, None, "timeout: дольше 10 с"), "bbox"
    )
    assert result.parts["valid"] == 0 and result.error == "timeout: дольше 10 с"


def test_comparison_has_its_own_time_limit():
    with CadExecutor(1, Limits(timeout_s=10), compare_limits=Limits(timeout_s=0.01)) as executor:
        reference = executor.execute(PLATE)
        assert reference.ok
        assert executor.evaluate(PLATE, reference.step_path).comparison_error.startswith("timeout")


def test_same_answers_are_evaluated_once(executor, monkeypatch):
    sizes = []
    original = executor.evaluate_many
    monkeypatch.setattr(
        executor, "evaluate_many", lambda pairs: sizes.append(len(pairs)) or original(pairs)
    )
    answers = [format_answer(c) for c in (PLATE, TINY, PLATE, PLATE)]
    results = RewardModel(executor, "bbox")(answers, [PLATE, PLATE, PLATE, TINY])
    assert sizes == [3]  # одинаковый код с другим эталоном это другая задача
    assert [r.exact for r in results] == [True, False, True, False]
