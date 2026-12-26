"""GRPO на MLX: градиент проверяется на крошечной модели, без скачивания весов."""

import json
import random

import pytest

mx = pytest.importorskip("mlx.core")

import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
import numpy as np  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import qwen2  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from cadforge.train import grpo_mlx as g  # noqa: E402
from cadforge.train.sft_mlx import HardSFTConfig, batches  # noqa: E402

GOOD = g.Sample([1, 2, 3], [4, 5, 6, 7], 1.0)
BAD = g.Sample([1, 2, 3], [8, 9], -1.0)
OTHER = g.Sample([1, 2, 3, 4, 5], [7, 7, 7], 0.5)


@pytest.fixture(autouse=True)
def exact_device():
    """GPU M5 умножает длинные матрицы с погрешностью около 0.1 %, для сверки нужен CPU."""
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


@pytest.fixture
def model(exact_device):
    mx.random.seed(0)
    args = qwen2.ModelArgs(
        model_type="qwen2", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=50,
        tie_word_embeddings=True,
    )  # fmt: skip
    model = qwen2.Model(args)
    keys = ["self_attn.q_proj", "mlp.up_proj"]
    linear_to_lora_layers(model, 2, {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": keys})
    g.only_lora_trainable(model)
    return model


def log_prob(model, sample):
    """Независимый расчёт: полный проход без заполнителей и сокращений."""
    tokens = sample.prompt + sample.answer
    logits = model(mx.array([tokens[:-1]])).astype(mx.float32)
    logs = nn.log_softmax(logits[0], axis=-1)
    at = range(len(sample.prompt) - 1, len(tokens) - 1)
    return sum(logs[i, tokens[i + 1]].item() for i in at)


def flat(tree):
    return np.concatenate([np.array(v).ravel() for _, v in sorted(tree_flatten(tree))])


def test_loss_matches_independent_calculation(model):
    batch = [GOOD, BAD, OTHER]
    expected = -sum(s.advantage * log_prob(model, s) for s in batch) / 9
    assert g.policy_loss(model, batch, 9).item() == pytest.approx(expected, rel=1e-4)


def test_only_lora_is_trained(model):
    names = [name for name, _ in tree_flatten(model.trainable_parameters())]
    assert names and all(name.endswith(("lora_a", "lora_b")) for name in names)


def test_step_makes_good_answers_likelier(model):
    before = log_prob(model, GOOD), log_prob(model, BAD)
    optimizer = optim.Adam(learning_rate=1e-2, bias_correction=True)
    for _ in range(3):
        optimizer.update(model, g.gradients(model, [GOOD, BAD], 6, 2)[0])
    assert log_prob(model, GOOD) > before[0] and log_prob(model, BAD) < before[1]


def test_repeats_and_micro_batches_do_not_change_gradient(model):
    samples = [GOOD, BAD, GOOD, OTHER, GOOD]
    merged = g.merge(samples)
    assert [s.weight for s in merged] == [3, 1, 1]
    whole = flat(g.gradients(model, samples, 17, 5)[0])
    parts = flat(g.gradients(model, merged, 17, 1)[0])
    assert np.abs(whole).max() > 1e-4
    np.testing.assert_allclose(parts, whole, atol=1e-6)


def test_advantages():
    assert g.advantages([0.5] * 4) == [0] * 4
    values = g.advantages([1.0, 0.0, 0.0, 0.0])
    assert sum(values) == pytest.approx(0) and values[0] > 0 > values[1]


def test_checkpoint_restores_everything(model, tmp_path):
    optimizer = optim.Adam(learning_rate=1e-2, bias_correction=True)
    optimizer.init(model.trainable_parameters())
    optimizer.update(model, g.gradients(model, [GOOD, BAD], 6, 2)[0])
    folder, info = tmp_path / "checkpoint", {"config": "a"}
    g._save(folder, model, optimizer, {"step": 1, "run": info})
    optimizer.update(model, g.gradients(model, [GOOD, BAD], 6, 2)[0])
    expected = flat(model.trainable_parameters())

    fresh = optim.Adam(learning_rate=1e-2, bias_correction=True)
    assert g._load(folder, model, fresh, info) == 1
    fresh.update(model, g.gradients(model, [GOOD, BAD], 6, 2)[0])
    np.testing.assert_allclose(flat(model.trainable_parameters()), expected, atol=1e-6)
    with pytest.raises(ValueError):
        g._load(folder, model, fresh, {"config": "b"})


def test_log_drops_steps_after_checkpoint(tmp_path):
    path = tmp_path / "log.jsonl"
    g._append(path, [{"step": i} for i in range(5)])
    g._keep_steps(path, 3)
    assert [json.loads(x)["step"] for x in path.read_text().splitlines()] == [0, 1, 2]


def test_sft_control_takes_the_same_first_parts_as_grpo():
    config = HardSFTConfig("x", "y", "z", 8, 2, 3, 1e-5, 1, 1.0, seed=0)
    steps = batches(100, config)
    assert [len(s) for s in steps] == [3, 3, 2, 3, 3, 2]
    seen_by_grpo = random.Random(0).sample(range(100), 100)[:8]
    for epoch in (steps[:3], steps[3:]):
        assert sorted(i for step in epoch for i in step) == sorted(seen_by_grpo)
