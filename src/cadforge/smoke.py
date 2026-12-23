"""Проверка, что CadQuery работает на этой машине: `python -m cadforge.smoke`.

Файл намеренно самодостаточен (без импортов из cadforge): его же целиком
встраивает ноутбук notebooks/00_colab_check.ipynb.
"""

import json
import math
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import cadquery as cq
import trimesh

LENGTH, WIDTH, THICKNESS = 40.0, 20.0, 3.0
HOLE_DIAMETER = 4.5  # проходное отверстие под M4, средний ряд ISO 273
HOLE_SPACING = 30.0


def build_plate() -> cq.Workplane:
    """Пластина 40x20x3 мм с двумя отверстиями под M4 на расстоянии 30 мм."""
    return (
        cq.Workplane("XY")
        .box(LENGTH, WIDTH, THICKNESS)
        .faces(">Z")
        .workplane()
        .pushPoints([(-HOLE_SPACING / 2, 0), (HOLE_SPACING / 2, 0)])
        .hole(HOLE_DIAMETER)
    )


def expected_volume() -> float:
    """Объём пластины по формуле: параллелепипед минус два цилиндра."""
    return LENGTH * WIDTH * THICKNESS - 2 * math.pi * (HOLE_DIAMETER / 2) ** 2 * THICKNESS


def run(out_dir: Path) -> dict:
    """Строит деталь, экспортирует STEP и STL, читает их обратно и всё сверяет."""
    start = time.perf_counter()
    solid = build_plate().val()
    build_seconds = time.perf_counter() - start

    # Габариты снимаем до экспорта: STL-экспорт прикрепляет к детали сетку,
    # и ядро начинает учитывать её погрешность (3.0014 мм вместо 3.0).
    box = solid.BoundingBox()

    step_path, stl_path = out_dir / "plate.step", out_dir / "plate.stl"
    cq.exporters.export(cq.Workplane(solid), str(step_path))
    cq.exporters.export(cq.Workplane(solid), str(stl_path), tolerance=0.01, angularTolerance=0.1)

    step_volume = cq.importers.importStep(str(step_path)).val().Volume()
    mesh = trimesh.load_mesh(stl_path)
    volume = expected_volume()

    checks = {
        "solid_valid": solid.isValid(),
        "volume": math.isclose(solid.Volume(), volume, rel_tol=1e-6),
        "bounding_box": all(
            math.isclose(got, want, abs_tol=1e-3)
            for got, want in zip(
                (box.xlen, box.ylen, box.zlen), (LENGTH, WIDTH, THICKNESS), strict=True
            )
        ),
        "step_round_trip": math.isclose(step_volume, volume, rel_tol=1e-6),
        "stl_watertight": bool(mesh.is_watertight),
        # STL заменяет дуги отрезками, поэтому допуск здесь мягче.
        "stl_volume": math.isclose(mesh.volume, volume, rel_tol=1e-3),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "volume_mm3": round(solid.Volume(), 3),
        "build_seconds": round(build_seconds, 4),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cadquery": version("cadquery"),
        "ocp": version("cadquery-ocp"),
    }


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        report = run(Path(tmp))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
