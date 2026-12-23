from collections import Counter

import pytest

from cadforge.data.external import ExternalConfig, clean_prompt, fetch, select, size_matches_text
from cadforge.data.generate import ROOT
from cadforge.data.normalize import NormalizeError, format_codes, normalize_code

RAW = """import cadquery as cq

# Comment
w = cq.Workplane("XY")
r = w.box(1, 2, 3)  # the box
r = r.translate((r.val().BoundingBox().xlen, 0, 0))
print(r)
#show_object(r)
r
"""


def config(**changes):
    base = ExternalConfig.from_yaml(ROOT / "configs" / "external.yaml")
    return ExternalConfig(**vars(base) | changes)


def test_normalized_code_keeps_geometry(executor):
    code = normalize_code(RAW)
    assert "#" not in code
    assert "print" not in code
    result = executor.execute(code)
    assert result.ok, result.error
    assert result.volume_mm3 == pytest.approx(6)


def test_export_and_show_are_removed():
    code = normalize_code("r = 1\ncq.exporters.export(r, 'a.stl')\nshow_object(r)")
    assert code == "result = 1\n"


def test_existing_result_variable_is_not_overwritten():
    assert normalize_code("result = 1\nr = result + 1") == "part = 1\nresult = part + 1\n"


@pytest.mark.parametrize(
    ("code", "reason"),
    [("r = (", "syntax_error"), ("x = 1", "no_result"), ("result = part = r = 1", "name_conflict")],
)
def test_unusable_code(code, reason):
    with pytest.raises(NormalizeError, match=reason):
        normalize_code(code)


def test_format_keeps_order():
    assert format_codes([f"x={i}" for i in range(12)]) == [f"x = {i}\n" for i in range(12)]


def test_clean_prompt():
    head = "Please based on the following description, create a CAD-Query Code to generate a model:"
    assert clean_prompt(f"{head}\nA box.") == "A box."
    assert clean_prompt("A box.\nBig.") == "A box.\nBig."


def test_size_check():
    text = "The part is 0.75 units long, 0.1237 units wide and 1.02e-2 units high."
    assert size_matches_text(text, (0.0102, 0.75, 0.1237))
    assert not size_matches_text(text, (0.0102, 0.75, 0.5))
    assert not size_matches_text("no numbers", (1, 1, 1))


def test_select_limits_groups_and_keeps_them_together():
    items = [
        {"id": f"{size}-{copy}", "bbox_mm": (1, 1, size), "volume_mm3": size}
        for size in range(1, 101)
        for copy in range(5)
    ]
    rejected = Counter()
    splits = select(items, config(val_fraction=0.1), rejected)
    assert rejected["near_duplicate"] == 200
    assert (len(splits["train"]), len(splits["val"])) == (270, 30)
    sizes = {name: {r["bbox_mm"][2] for r in rows} for name, rows in splits.items()}
    assert not sizes["train"] & sizes["val"]


def test_wrong_checksum_is_rejected(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="контрольная сумма"):
        fetch(config(), path)
