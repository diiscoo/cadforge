import importlib.util
import json
import tarfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from cadforge.prompts import build_messages, format_answer
from cadforge.train.config import SFTRunConfig
from cadforge.train.dataset import IGNORE, encode, encode_all, load_pairs
from cadforge.train.hub import pull_checkpoint, push_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CODE = "import cadquery as cq\nresult = cq.Workplane().box(1, 1, 1)\n"
CONFIGS = [ROOT / "configs" / "sft" / f"{n}.yaml" for n in ("v1", "v1_cadcoder")]


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    config = SFTRunConfig.from_yaml(CONFIGS[0])
    try:
        return transformers.AutoTokenizer.from_pretrained(
            config.model, revision=config.revision, local_files_only=True
        )
    except OSError:
        pytest.skip("токенизатор не скачан")


def test_only_answer_is_learned(tokenizer):
    row = encode(tokenizer, "A cube.", CODE)
    assert len(row["input_ids"]) == len(row["labels"]) == len(row["attention_mask"])
    learned = [t for t in row["labels"] if t != IGNORE]
    assert tokenizer.decode(learned) == format_answer(CODE) + "<|im_end|>"


def test_training_text_equals_chat_template(tokenizer):
    """Обучающий пример токен в токен совпадает с диалогом, который модель видит при оценке."""
    row = encode(tokenizer, "A cube.", CODE)
    messages = build_messages("A cube.")
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
    assert row["input_ids"][: len(prompt)] == prompt
    assert row["labels"][: len(prompt)] == [IGNORE] * len(prompt)
    messages.append({"role": "assistant", "content": format_answer(CODE)})
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    whole = tokenizer(full.removesuffix("\n"), add_special_tokens=False)["input_ids"]
    assert row["input_ids"] == whole


def test_long_examples_are_skipped_not_cut(tokenizer):
    rows, skipped = encode_all(tokenizer, [("A.", CODE), ("B.", CODE * 50)], 300)
    assert (len(rows), skipped) == (1, 1)


def test_training_cannot_read_test_data():
    with pytest.raises(ValueError):
        load_pairs(["v1"], "test")


def test_configs_differ_only_in_data():
    """Иначе сравнение «с CAD-Coder и без» показало бы не вклад данных."""
    loaded = [asdict(SFTRunConfig.from_yaml(p)) for p in CONFIGS]
    assert len(loaded) == 2
    for key in loaded[0].keys() - {"name", "datasets"}:
        assert loaded[0][key] == loaded[1][key]


class FakeHub:
    """Хранит файлы в папке, как репозиторий."""

    def __init__(self, root):
        self.root = root

    def upload_folder(self, repo_id, folder_path, path_in_repo, delete_patterns, commit_message):
        assert delete_patterns == "*"
        target = self.root / path_in_repo
        target.mkdir(parents=True, exist_ok=True)
        for old in target.iterdir():
            old.unlink()
        for file in folder_path.iterdir():
            (target / file.name).write_bytes(file.read_bytes())

    def list_repo_files(self, repo):
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()]

    def snapshot_download(self, repo_id, allow_patterns, local_dir):
        for name in self.list_repo_files(repo_id):
            if name.startswith(allow_patterns[0].removesuffix("*")):
                (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
                (local_dir / name).write_bytes((self.root / name).read_bytes())


def test_checkpoint_round_trip(tmp_path):
    hub, info = FakeHub(tmp_path / "hub"), {"config": {"lr": 1}, "train_sha256": "a"}
    (tmp_path / "hub").mkdir()
    assert pull_checkpoint(hub, "r", "run", tmp_path / "x", info) is None
    for step in ("one", "two"):
        folder = tmp_path / step
        folder.mkdir()
        (folder / f"{step}.bin").write_text(step)
        push_checkpoint(hub, "r", "run", folder, info)
    pulled = pull_checkpoint(hub, "r", "run", tmp_path / "x", info)
    assert sorted(p.name for p in pulled.iterdir()) == ["run.json", "two.bin"]
    assert pull_checkpoint(hub, "r", "ru", tmp_path / "x", info) is None
    with pytest.raises(ValueError, match="train_sha256"):
        pull_checkpoint(hub, "r", "run", tmp_path / "y", info | {"train_sha256": "b"})


def test_mlx_adapter_gives_same_result_as_peft(tmp_path):
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.tuner.utils import load_adapters
    from safetensors.numpy import save_file

    from cadforge.train.to_mlx import convert

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(6, 4, bias=False)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = [Block(), Block()]

        @property
        def layers(self):
            return self.model.layers

    rng, tensors = np.random.default_rng(0), {}
    for layer in range(2):
        prefix = f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_"
        tensors[f"{prefix}A.weight"] = rng.normal(size=(2, 6)).astype(np.float32)
        tensors[f"{prefix}B.weight"] = rng.normal(size=(4, 2)).astype(np.float32)
    save_file(tensors, tmp_path / "adapter_model.safetensors")
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 6, "bias": "none"})
    )
    model = Model()
    x = rng.normal(size=(1, 6)).astype(np.float32)
    bases = [np.array(b.self_attn.q_proj(mx.array(x))) for b in model.layers]
    convert(tmp_path, tmp_path / "mlx")
    load_adapters(model, str(tmp_path / "mlx"))
    for layer, base in enumerate(bases):
        a, b = (
            tensors[f"base_model.model.model.layers.{layer}.self_attn.q_proj.lora_{s}.weight"]
            for s in "AB"
        )
        expected = base + 3 * x @ a.T @ b.T
        got = np.array(model.layers[layer].self_attn.q_proj(mx.array(x)))
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_bundle_has_no_secrets_or_test_answers(tmp_path):
    pytest.importorskip("huggingface_hub")
    spec = importlib.util.spec_from_file_location("hub_sync", ROOT / "scripts" / "hub_sync.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not all((ROOT / item).exists() for item in module.CONTENT):
        pytest.skip("данные не сгенерированы")
    with tarfile.open(module.build_bundle(tmp_path / "b.tar.gz")) as archive:
        members = archive.getmembers()
    names = [m.name for m in members]
    assert "src/cadforge/train/sft.py" in names
    assert not [n for n in names if ".env" in n or "__pycache__" in n]
    assert not [n for n in names if n.startswith("data/generated") and "/test" in n]
    assert {m.uname for m in members} == {""}


def test_v2_config_and_old_checkpoints():
    from dataclasses import asdict

    from cadforge.train.config import ROOT, SFTRunConfig

    old = SFTRunConfig.from_yaml(ROOT / "configs" / "sft" / "v1_cadcoder.yaml")
    assert set(asdict(old)) - set(old.fingerprint()) == {"prompts_per_part", "eval_set"}
    new = SFTRunConfig.from_yaml(ROOT / "configs" / "sft" / "v2.yaml")
    assert new.fingerprint()["eval_set"] == ["mix-v1", "val_combo"]


def test_prompts_per_part_limits_pairs(generated):
    one = load_pairs(["v1"], "val", prompts_per_part=1)
    assert len(one) * 3 == len(load_pairs(["v1"], "val"))
