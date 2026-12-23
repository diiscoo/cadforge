import pytest

from cadforge import smoke


def test_cadquery_builds_and_exports(tmp_path):
    report = smoke.run(tmp_path)
    assert report["ok"], report["checks"]
    assert (tmp_path / "plate.step").stat().st_size > 0
    assert (tmp_path / "plate.stl").stat().st_size > 0


def test_smoke_detects_wrong_geometry(tmp_path, monkeypatch):
    """Проверка должна падать, если отверстия другого размера."""
    expected = smoke.expected_volume()
    monkeypatch.setattr(smoke, "HOLE_DIAMETER", 6.0)
    monkeypatch.setattr(smoke, "expected_volume", lambda: expected)
    report = smoke.run(tmp_path)
    assert not report["ok"]
    assert not report["checks"]["volume"]


def test_expected_volume():
    assert smoke.expected_volume() == pytest.approx(2304.574, abs=1e-3)
