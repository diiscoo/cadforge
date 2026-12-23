"""Проверка генератора: объём каждой детали сверяется с формулой, выведенной из описания."""

import math
import random
import re

import numpy as np
import pytest

from cadforge.data.draft import CLEARANCE
from cadforge.data.families import FAMILIES
from cadforge.data.generate import rejection

PER_FAMILY = 25


def disc(d):
    return math.pi / 4 * d**2


def slot(length, width):
    return (length - width) * width + disc(width)


def corners(p):
    """Сколько площади снимают скругления или фаски четырёх углов."""
    return (4 - math.pi) * p.get("corner_radius", 0) ** 2 + 2 * p.get("corner_chamfer", 0) ** 2


def countersunk(p):
    d, top, t = p["hole_diameter"], p["csk_diameter"], p["thickness"]
    k = (top - d) / 2
    return math.pi * k / 12 * (top**2 + top * d + d**2) + disc(d) * (t - k)


def radial_hole(outer, bore, d):
    """Объём радиального отверстия между двумя цилиндрами, численно."""
    s = d / 2
    x = s * np.sin(np.linspace(-math.pi / 2, math.pi / 2, 4001))
    height = np.sqrt((outer / 2) ** 2 - x**2) - np.sqrt((bore / 2) ** 2 - x**2)
    return float(np.trapezoid(2 * np.sqrt(np.maximum(s**2 - x**2, 0)) * height, x))


def enclosure(p):
    r, w = p.get("corner_radius", 0), p["wall"]
    outer = p["length"] * p["width"] - (4 - math.pi) * r**2
    inner = (p["length"] - 2 * w) * (p["width"] - 2 * w)
    inner -= (4 - math.pi) * (r - w) ** 2 if r else 0
    return outer * p["height"] - inner * (p["height"] - w)


def legs(p):
    base = p["base_length"] + p["height"] - p["thickness"]
    return base * p["width"] * p["thickness"]


def stepped(p):
    n = 3 if "diameter_3" in p else 2
    total = sum(p[f"length_{i}"] for i in range(1, n + 1))
    solid = sum(disc(p[f"diameter_{i}"]) * p[f"length_{i}"] for i in range(1, n + 1))
    return solid - disc(p.get("bore", 0)) * total


def area(p):
    return p["length"] * p["width"]


def hole(p):
    return disc(p.get("hole_diameter", 0))


def chamfer_ring(p):
    c = p.get("chamfer", 0)
    return 2 * math.pi * c**2 * (p["outer_diameter"] / 2 - c / 3)


VOLUMES = {
    "plate_corner_holes": lambda p: (
        (area(p) - corners(p) - 4 * hole(p) - disc(p.get("bore", 0))) * p["thickness"]
    ),
    "plate_two_holes": lambda p: (area(p) - corners(p) - 2 * hole(p)) * p["thickness"],
    "plate_slots": lambda p: (
        (area(p) - (2 if "slot_spacing" in p else 1) * slot(p["slot_length"], p["slot_width"]))
        * p["thickness"]
    ),
    "plate_hole_grid": lambda p: (area(p) - p["columns"] * p["rows"] * hole(p)) * p["thickness"],
    "plate_pocket": lambda p: (
        area(p) * p["thickness"]
        - p["pocket_length"] * p["pocket_width"] * p["pocket_depth"]
        - hole(p) * (p["thickness"] - p["pocket_depth"])
    ),
    "plate_boss": lambda p: (
        (area(p) - 4 * hole(p)) * p["thickness"]
        + disc(p["boss_diameter"]) * p["boss_height"]
        - disc(p["bore"]) * (p["thickness"] + p["boss_height"])
    ),
    "block_counterbore": lambda p: (
        area(p) * p["thickness"]
        - 2 * hole(p) * (p["thickness"] - p["cbore_depth"])
        - 2 * disc(p["cbore_diameter"]) * p["cbore_depth"]
    ),
    "plate_countersink": lambda p: area(p) * p["thickness"] - 2 * countersunk(p),
    "flange": lambda p: (
        (disc(p["outer_diameter"]) - disc(p["bore"]) - p["bolt_count"] * hole(p)) * p["thickness"]
    ),
    "hub_flange": lambda p: (
        (disc(p["outer_diameter"]) - p["bolt_count"] * hole(p)) * p["thickness"]
        + disc(p["hub_diameter"]) * p["hub_height"]
        - disc(p["bore"]) * (p["thickness"] + p["hub_height"])
    ),
    "spacer": lambda p: (
        (disc(p["outer_diameter"]) - disc(p["bore"])) * p["length"] - chamfer_ring(p)
    ),
    "hex_standoff": lambda p: (
        (math.sqrt(3) / 2 * p["across_flats"] ** 2 - disc(p["bore"])) * p["length"]
    ),
    "stepped_shaft": stepped,
    "grooved_shaft": lambda p: (
        disc(p["diameter"]) * p["length"]
        - (disc(p["diameter"]) - disc(p["groove_diameter"])) * p["groove_width"]
    ),
    "l_bracket": lambda p: legs(p) - 2 * hole(p) * p["thickness"],
    "gusset_bracket": lambda p: legs(p) + p["gusset_leg"] ** 2 / 2 * p["gusset_thickness"],
    "u_channel": lambda p: (
        p["length"]
        * (
            p["width"] * p["height"]
            - (p["width"] - 2 * p["thickness"]) * (p["height"] - p["thickness"])
        )
        - 2 * hole(p) * p["thickness"]
    ),
    "t_bracket": lambda p: legs(p) - 2 * hole(p) * p["thickness"],
    "enclosure": enclosure,
    "box_lid": lambda p: (
        area(p) * p["thickness"]
        + (p["length"] - 2 * p["lip_inset"]) * (p["width"] - 2 * p["lip_inset"]) * p["lip_height"]
    ),
    "link_arm": lambda p: (
        (slot(p["hole_spacing"] + p["width"], p["width"]) - 2 * hole(p)) * p["thickness"]
    ),
    "gusset_plate": lambda p: (p["leg_x"] * p["leg_y"] / 2 - hole(p)) * p["thickness"],
    "shaft_collar": lambda p: (
        (disc(p["outer_diameter"]) - disc(p["bore"])) * p["width"]
        - radial_hole(p["outer_diameter"], p["bore"], p["screw_hole"])
    ),
    "bearing_block": lambda p: (
        area(p) * p["height"] - disc(p["bore"]) * p["width"] - 2 * hole(p) * p["height"]
    ),
}


def drafts(name):
    return [FAMILIES[name](random.Random(f"test/{name}/{i}")) for i in range(PER_FAMILY)]


def test_every_family_has_a_formula():
    assert set(VOLUMES) == set(FAMILIES)


@pytest.mark.parametrize("name", FAMILIES)
def test_geometry_matches_description(executor, name):
    batch = drafts(name)
    results = executor.execute_many([d.code() for d in batch])
    # На пересечении двух цилиндров ядро считает объём с погрешностью около 0.005 %.
    tolerance = 1e-4 if name == "shaft_collar" else 1e-5
    for draft, result in zip(batch, results, strict=True):
        assert rejection(draft, result) is None, (result, draft.params)
        assert result.volume_mm3 == pytest.approx(VOLUMES[name](draft.params), rel=tolerance), (
            draft.params
        )


# Эти параметры в тексте звучат иначе: словами, через другой размер или стандартом.
IMPLICIT = {"bolt_count", "gusset_thickness"}


@pytest.mark.parametrize("name", FAMILIES)
def test_prompt_contains_every_dimension(name):
    for draft in drafts(name):
        prompts = draft.prompts(4)
        assert len({text for _, text in prompts}) == 4
        for _, text in prompts:
            numbers = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)}
            for param, value in draft.params.items():
                if param in IMPLICIT:
                    continue
                by_screw = param in draft.screws and draft.screws[param] in text
                assert value in numbers or by_screw, (param, value, text)


@pytest.mark.parametrize("name", FAMILIES)
def test_length_is_the_long_side(name):
    """Иначе фраза «вдоль длины» двусмысленна."""
    for draft in drafts(name):
        if any("length" in phrase for options in draft.features for phrase in options) and {
            "length",
            "width",
        } <= set(draft.params):
            assert draft.params["length"] >= draft.params["width"], draft.params


def test_clearance_holes_are_larger_than_screws():
    for screw, diameter in CLEARANCE.items():
        assert float(screw[1:]) < diameter < float(screw[1:]) * 1.2
