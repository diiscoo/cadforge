import json
from collections import Counter

import numpy as np
import pytest

from cadforge.data.generate import DataConfig, generate, load_split
from cadforge.data.splits import assign_splits, descriptor, near_any, near_groups
from cadforge.data.testset import load_testset

CONFIG = DataConfig(
    version="tiny",
    seed=1,
    parts_per_family=20,
    prompts_per_part=2,
    val_fraction=0.1,
    test_fraction=0.1,
    ood_families=["bearing_block"],
    near_duplicate_tolerance=0.01,
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    return root, generate(CONFIG, root / "tiny", workers=4)


def rows(root, split):
    return load_split(split, "tiny", root)


def points(items):
    return np.array([descriptor(r["bbox_mm"], r["volume_mm3"]) for r in items])


def test_nothing_is_broken(dataset):
    _, manifest = dataset
    assert set(manifest["rejected"]) <= {"duplicate_code", "similar_to_testset", "similar_to_ood"}
    total = sum(s["parts"] for s in manifest["splits"].values())
    assert total + sum(manifest["rejected"].values()) == 24 * CONFIG.parts_per_family


def test_splits_do_not_overlap(dataset):
    root, _ = dataset
    splits = {name: rows(root, name) for name in ("train", "val", "test", "test_ood")}
    codes = Counter(r["code"] for items in splits.values() for r in items)
    assert max(codes.values()) == 1
    for name in ("val", "test", "test_ood"):
        assert splits[name]
        assert not near_any(points(splits[name]), points(splits["train"]), 0.0099).any(), name


def test_ood_families_only_in_ood(dataset):
    root, _ = dataset
    assert {r["family"] for r in rows(root, "test_ood")} == {"bearing_block"}
    for name in ("train", "val", "test"):
        assert "bearing_block" not in {r["family"] for r in rows(root, name)}


def test_references_exist_for_evaluation(dataset):
    root, _ = dataset
    for row in rows(root, "val"):
        assert (root / "tiny" / "step" / "val" / f"{row['id']}.step").exists()


def test_generation_is_reproducible(dataset, tmp_path):
    _, manifest = dataset
    again = generate(CONFIG, tmp_path / "tiny", workers=2)
    assert again == manifest
    assert json.loads((tmp_path / "tiny" / "manifest.json").read_text()) == manifest


def test_testset_builds(executor):
    parts = load_testset()
    assert len(parts) == 50
    results = executor.execute_many([p.code for p in parts])
    assert [p.id for p, r in zip(parts, results, strict=True) if not r.ok] == []


def test_testset_is_not_in_training_data(dataset, executor):
    root, _ = dataset
    results = executor.execute_many([p.code for p in load_testset()])
    test = np.array([descriptor(r.bbox_mm, r.volume_mm3) for r in results])
    assert not near_any(points(rows(root, "train")), test, 0.0099).any()


def test_near_duplicates_share_a_group():
    data = np.array([descriptor((10, 20, 30), 6000), descriptor((30, 10.05, 20), 6010),
                     descriptor((10, 20, 40), 8000)])  # fmt: skip
    groups = near_groups(data, 0.01)
    assert groups[0] == groups[1] != groups[2]


def test_group_is_never_split():
    groups = np.repeat(np.arange(100), 2)
    splits = assign_splits(["a"] * 200, groups, ood_families=set(), val_fraction=0.1,
                           test_fraction=0.1, seed=0)  # fmt: skip
    assert splits[::2] == splits[1::2]
    assert Counter(splits) == {"train": 160, "val": 20, "test": 20}


def test_unknown_split_and_family():
    with pytest.raises(ValueError):
        load_split("trian")
    with pytest.raises(ValueError):
        DataConfig(**vars(CONFIG) | {"ood_families": ["nope"]})
