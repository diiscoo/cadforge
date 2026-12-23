"""Семейства параметрических деталей для процедурного генератора.

Каждая функция получает генератор случайных чисел и возвращает Draft. Размеры подобраны так,
чтобы элементы не пересекались и стенки не были слишком тонкими.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from cadforge.data.draft import Draft, dims, fmt, holes

FAMILIES: dict[str, Callable[[random.Random], Draft]] = {}
SMALL = ("M2.5", "M3", "M4")
MEDIUM = ("M3", "M4", "M5", "M6")


def family(function: Callable[[random.Random], Draft]) -> Callable[[random.Random], Draft]:
    FAMILIES[function.__name__] = function
    return function


def _step(rng: random.Random, low: float, high: float, step: float) -> float:
    """Случайное число из ряда low, low + step, ... не больше high."""
    return round(low + step * rng.randint(0, int((high - low) / step + 1e-9)), 3)


def _plate(d: Draft, length: float, width: float, thickness: float) -> None:
    d.param(length=length, width=width, thickness=thickness)
    d.chain.append(".box(length, width, thickness)")
    d.sizes = dims(d.rng, length, width, thickness, "thick")
    d.bbox = (length, width, thickness)


def _round_corners(d: Draft, limit: float) -> None:
    """Скругление или фаска вертикальных рёбер. Делается до отверстий."""
    size = _step(d.rng, 1, max(1, limit), 1)
    if d.rng.random() < 0.7:
        d.param(corner_radius=size)
        d.chain.append('.edges("|Z").fillet(corner_radius)')
        r = fmt(size)
        d.feature(f"{r} mm corner radii", f"corners rounded to R{r}", f"{r} mm vertical fillets")
    else:
        d.param(corner_chamfer=size)
        d.chain.append('.edges("|Z").chamfer(corner_chamfer)')
        c = fmt(size)
        d.feature(f"{c} mm chamfers on the four vertical edges", f"corners chamfered by {c} mm")


def _corner_holes(d: Draft, length: float, width: float, screws=MEDIUM) -> None:
    name, diameter = d.screw("hole_diameter", screws)
    offset = _step(d.rng, round(diameter + 1), max(round(diameter + 1), min(length, width) // 5), 1)
    d.param(edge_offset=offset)
    d.chain += [
        '.faces(">Z").workplane()',
        ".rect(length - 2 * edge_offset, width - 2 * edge_offset, forConstruction=True)",
        ".vertices().hole(hole_diameter)",
    ]
    o = fmt(offset)
    where = d.rng.choice(
        [
            f"at the corners, {o} mm from each edge",
            f"in the corners with centers {o} mm from the edges",
            f"near the corners, inset {o} mm from both edges",
        ]
    )
    d.feature(*holes("four", name, diameter, where))


@family
def plate_corner_holes(rng: random.Random) -> Draft:
    d = Draft("plate_corner_holes", ["mounting plate", "rectangular plate", "flat plate"], rng)
    length, width = _step(rng, 40, 150, 5), _step(rng, 30, 100, 5)
    length, width = max(length, width), min(length, width)
    _plate(d, length, width, _step(rng, 2, 10, 1))
    if rng.random() < 0.5:
        _round_corners(d, 5)
    _corner_holes(d, length, width)
    if rng.random() < 0.5:
        bore = _step(rng, 6, width // 2 - 4, 1)
        d.param(bore=bore)
        d.chain.append('.faces(">Z").workplane().hole(bore)')
        b = fmt(bore)
        d.feature(f"a central {b} mm through hole", f"a {b} mm diameter hole in the center")
    return d


@family
def plate_two_holes(rng: random.Random) -> Draft:
    d = Draft("plate_two_holes", ["mounting strip", "flat bracket", "plate", "tie plate"], rng)
    length, width = _step(rng, 30, 140, 5), _step(rng, 12, 40, 2)
    length = max(length, width + 15)
    _plate(d, length, width, _step(rng, 2, 8, 1))
    if rng.random() < 0.5:
        _round_corners(d, 4)
    name, diameter = d.screw("hole_diameter", SMALL if width < 16 else MEDIUM)
    spacing = _step(rng, 14, length - 2 * diameter - 2, 2)
    d.param(hole_spacing=spacing)
    d.chain += [
        '.faces(">Z").workplane()',
        ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
        ".hole(hole_diameter)",
    ]
    s = fmt(spacing)
    where = rng.choice(
        [f"spaced {s} mm apart along the length", f"{s} mm apart on the long centerline"]
    )
    d.feature(*holes("two", name, diameter, where))
    return d


@family
def plate_slots(rng: random.Random) -> Draft:
    d = Draft("plate_slots", ["slotted plate", "adjustment plate", "plate"], rng)
    length, width = _step(rng, 50, 140, 5), _step(rng, 40, 80, 5)
    length, width = max(length, width), min(length, width)
    _plate(d, length, width, _step(rng, 2, 8, 1))
    slot_width = _step(rng, 4, 9, 0.5)
    slot_length = _step(rng, slot_width * 2, length - 14, 1)
    d.param(slot_length=slot_length, slot_width=slot_width)
    a, b = fmt(slot_length), fmt(slot_width)
    d.chain.append('.faces(">Z").workplane()')
    if rng.random() < 0.5:
        d.chain.append(".slot2D(slot_length, slot_width).cutThruAll()")
        d.feature(
            f"a central through slot with rounded ends, {a} mm overall length and {b} mm wide, "
            "along the length",
            f"one centered obround slot {a} x {b} mm (overall) cut through along the length",
        )
    else:
        spacing = _step(rng, round(slot_width + 5), width - slot_width - 8, 1)
        d.param(slot_spacing=spacing)
        d.chain += [
            ".pushPoints([(0, -slot_spacing / 2), (0, slot_spacing / 2)])",
            ".slot2D(slot_length, slot_width).cutThruAll()",
        ]
        s = fmt(spacing)
        d.feature(
            f"two parallel through slots with rounded ends, each {a} mm overall length and {b} mm "
            f"wide, along the length, {s} mm apart center to center",
            f"two lengthwise obround slots {a} x {b} mm (overall), centerlines {s} mm apart",
        )
    return d


@family
def plate_hole_grid(rng: random.Random) -> Draft:
    d = Draft("plate_hole_grid", ["perforated plate", "grid plate", "pattern plate"], rng)
    nx = rng.randint(3, 8)
    ny = rng.randint(2, min(nx, 5))
    pitch = rng.choice([8, 10, 12, 15, 16, 20])
    name, diameter = d.screw("hole_diameter", SMALL)
    margin = _step(rng, 5, 10, 1)
    length, width = (nx - 1) * pitch + 2 * margin, (ny - 1) * pitch + 2 * margin
    _plate(d, length, width, _step(rng, 2, 6, 1))
    d.param(pitch=pitch, columns=nx, rows=ny)
    d.chain += [
        '.faces(">Z").workplane()',
        ".rarray(pitch, pitch, columns, rows).hole(hole_diameter)",
    ]
    p, h = fmt(pitch), fmt(diameter)
    d.feature(
        f"a centered {nx} x {ny} grid of {name} clearance holes at {p} mm pitch",
        f"a {nx} by {ny} pattern of {h} mm through holes, {p} mm pitch in both directions, "
        f"{nx} along the length",
    )
    return d


@family
def plate_pocket(rng: random.Random) -> Draft:
    d = Draft("plate_pocket", ["block", "tray block", "machined block"], rng)
    length, width = _step(rng, 40, 120, 5), _step(rng, 30, 80, 5)
    height = _step(rng, 8, 30, 1)
    _plate(d, length, width, height)
    d.sizes = dims(rng, length, width, height, "high")
    wall = _step(rng, 3, 8, 1)
    pocket_length, pocket_width = length - 2 * wall, width - 2 * wall
    depth = _step(rng, 3, height - 3, 1)
    d.param(pocket_length=pocket_length, pocket_width=pocket_width, pocket_depth=depth)
    d.chain += [
        '.faces(">Z").workplane()',
        ".rect(pocket_length, pocket_width).cutBlind(-pocket_depth)",
    ]
    a, b, c = fmt(pocket_length), fmt(pocket_width), fmt(depth)
    d.feature(
        f"a centered rectangular pocket {a} x {b} mm, {c} mm deep, in the top face",
        f"a {a} mm by {b} mm pocket cut {c} mm deep into the center of the top",
    )
    if rng.random() < 0.4:
        _, diameter = d.screw("hole_diameter", MEDIUM)
        d.chain.append('.faces("<Z").workplane().hole(hole_diameter)')
        h = fmt(diameter)
        d.feature(f"a {h} mm through hole in the center of the pocket floor")
    return d


@family
def plate_boss(rng: random.Random) -> Draft:
    d = Draft("plate_boss", ["base plate", "bearing plate", "support plate"], rng)
    length, width = _step(rng, 50, 120, 5), _step(rng, 40, 80, 5)
    thickness = _step(rng, 3, 10, 1)
    _plate(d, length, width, thickness)
    _corner_holes(d, length, width, SMALL)
    room = width - 2 * (d.params["edge_offset"] + d.params["hole_diameter"] / 2) - 2
    boss = _step(rng, 12, max(12, min(room, 40)), 1)
    boss_height, bore = _step(rng, 4, 25, 1), _step(rng, 4, boss - 5, 1)
    d.param(boss_diameter=boss, boss_height=boss_height, bore=bore)
    d.chain += [
        '.faces(">Z").workplane().circle(boss_diameter / 2).extrude(boss_height)',
        '.faces(">Z").workplane().hole(bore)',
    ]
    a, b, c = fmt(boss), fmt(boss_height), fmt(bore)
    d.feature(
        f"a central cylindrical boss on top, {a} mm in diameter and {b} mm tall, with a {c} mm "
        "through bore",
        f"a round boss (diameter {a} mm, height {b} mm) centered on the top face, with a {c} mm "
        "hole going through the boss and the plate",
    )
    d.bbox = (length, width, thickness + boss_height)
    return d


@family
def block_counterbore(rng: random.Random) -> Draft:
    d = Draft("block_counterbore", ["mounting block", "clamp block", "spacer block"], rng)
    length, width = _step(rng, 40, 100, 5), _step(rng, 20, 50, 5)
    length, width = max(length, width), min(length, width)
    height = _step(rng, 10, 30, 1)
    _plate(d, length, width, height)
    d.sizes = dims(rng, length, width, height, "high")
    # Диаметр и глубина цековки под винт с внутренним шестигранником.
    name = rng.choice(["M3", "M4", "M5", "M6"])
    head, depth = {"M3": (6.5, 3.4), "M4": (8, 4.4), "M5": (10, 5.4), "M6": (11, 6.4)}[name]
    _, diameter = d.screw("hole_diameter", (name,))
    spacing = _step(rng, head + 3, length - head - 4, 1)
    d.param(cbore_diameter=head, cbore_depth=depth, hole_spacing=spacing)
    d.chain += [
        '.faces(">Z").workplane()',
        ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
        ".cboreHole(hole_diameter, cbore_diameter, cbore_depth)",
    ]
    h, a, b, s = fmt(diameter), fmt(head), fmt(depth), fmt(spacing)
    d.feature(
        f"two {name} clearance holes {s} mm apart along the length, counterbored from the top "
        f"{a} mm diameter x {b} mm deep",
        f"two {h} mm through holes on the long centerline, spaced {s} mm, each with a {a} mm "
        f"counterbore {b} mm deep on the top face",
    )
    return d


@family
def plate_countersink(rng: random.Random) -> Draft:
    d = Draft("plate_countersink", ["cover plate", "plate", "flat bar"], rng)
    length, width = _step(rng, 40, 120, 5), _step(rng, 20, 50, 5)
    length, width = max(length, width), min(length, width)
    _plate(d, length, width, _step(rng, 4, 8, 1))
    name = rng.choice(["M3", "M4", "M5"])
    head = {"M3": 6.5, "M4": 8.5, "M5": 10.5}[name]
    _, diameter = d.screw("hole_diameter", (name,))
    spacing = _step(rng, head + 5, length - head - 4, 1)
    d.param(csk_diameter=head, hole_spacing=spacing)
    d.chain += [
        '.faces(">Z").workplane()',
        ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
        ".cskHole(hole_diameter, csk_diameter, 90)",
    ]
    h, a, s = fmt(diameter), fmt(head), fmt(spacing)
    d.feature(
        f"two {name} clearance holes {s} mm apart along the length, countersunk 90 degrees to "
        f"{a} mm diameter on the top face",
        f"two {h} mm through holes on the long centerline, spaced {s} mm, with {a} mm 90° "
        "countersinks on top",
    )
    return d


def _bolt_circle(d: Draft, low: float, high: float, screws=MEDIUM) -> None:
    """Отверстия по окружности: диаметр окружности между low и high (по центрам)."""
    name, diameter = d.screw("hole_diameter", screws)
    circle = _step(d.rng, round(low + diameter + 3), round(high - diameter - 3), 1)
    count = d.rng.choice([3, 4, 6, 8])
    # Перемычка между соседними отверстиями не меньше 2 мм.
    while 3.14 * circle / count < diameter + 2:
        count = {8: 6, 6: 4, 4: 3}[count]
    d.param(bolt_circle=circle, bolt_count=count)
    d.chain += [
        '.faces(">Z").workplane()',
        ".polarArray(bolt_circle / 2, 0, 360, bolt_count).hole(hole_diameter)",
    ]
    word = {3: "three", 4: "four", 6: "six", 8: "eight"}[count]
    c = fmt(circle)
    where = d.rng.choice(
        [f"equally spaced on a {c} mm bolt circle", f"evenly spaced on a {c} mm diameter circle"]
    )
    d.feature(*holes(word, name, diameter, where))


@family
def flange(rng: random.Random) -> Draft:
    d = Draft("flange", ["round flange", "circular flange", "disc flange"], rng)
    outer, thickness = _step(rng, 50, 140, 2), _step(rng, 3, 12, 1)
    bore = _step(rng, 8, outer // 2 - 12, 1)
    d.param(outer_diameter=outer, thickness=thickness, bore=bore)
    d.chain.append(".circle(outer_diameter / 2).circle(bore / 2).extrude(thickness)")
    a, t, b = fmt(outer), fmt(thickness), fmt(bore)
    d.sizes = [
        f"{a} mm outer diameter and {t} mm thick, with a {b} mm center bore",
        f"OD {a} mm, thickness {t} mm, bore {b} mm",
    ]
    _bolt_circle(d, bore, outer)
    d.bbox = (outer, outer, thickness)
    return d


@family
def hub_flange(rng: random.Random) -> Draft:
    d = Draft("hub_flange", ["flanged hub", "wheel hub", "shaft hub"], rng)
    outer, thickness = _step(rng, 40, 100, 2), _step(rng, 3, 10, 1)
    hub = _step(rng, 14, outer // 2, 1)
    hub_height, bore = _step(rng, 5, 30, 1), _step(rng, 4, hub - 6, 1)
    d.param(outer_diameter=outer, thickness=thickness)
    d.chain.append(".circle(outer_diameter / 2).extrude(thickness)")
    a, t = fmt(outer), fmt(thickness)
    d.sizes = [
        f"with a disc {a} mm in diameter and {t} mm thick",
        f"flange diameter {a} mm, flange thickness {t} mm",
    ]
    _bolt_circle(d, hub, outer, SMALL)
    d.param(hub_diameter=hub, hub_height=hub_height, bore=bore)
    d.chain += [
        '.faces(">Z").workplane().circle(hub_diameter / 2).extrude(hub_height)',
        '.faces(">Z").workplane().hole(bore)',
    ]
    h, k, b = fmt(hub), fmt(hub_height), fmt(bore)
    d.feature(
        f"a coaxial hub on one side, {h} mm in diameter and extending {k} mm beyond the disc, "
        f"with a {b} mm bore through everything",
        f"a central cylindrical hub {h} mm in diameter rising {k} mm above the flange face, bored "
        f"through at {b} mm",
    )
    d.bbox = (outer, outer, thickness + hub_height)
    return d


@family
def spacer(rng: random.Random) -> Draft:
    d = Draft("spacer", ["round spacer", "cylindrical spacer", "bushing", "sleeve"], rng)
    bore = _step(rng, 3, 20, 0.5)
    outer = bore + 2 * _step(rng, 1.5, 6, 0.5)
    length = _step(rng, 2, 60, 1)
    d.param(outer_diameter=outer, bore=bore, length=length)
    d.chain.append(".circle(outer_diameter / 2).circle(bore / 2).extrude(length)")
    a, b, c = fmt(outer), fmt(bore), fmt(length)
    d.sizes = [
        f"{a} mm outer diameter, {b} mm inner diameter, {c} mm long",
        f"OD {a} mm, ID {b} mm, length {c} mm",
        f"{c} mm long with a {b} mm bore and {a} mm outside diameter",
    ]
    if length >= 6 and rng.random() < 0.4:
        d.param(chamfer=0.5)
        d.chain.append(
            '.faces("<Z or >Z").edges("%CIRCLE").edges(cq.selectors.RadiusNthSelector(1))'
        )
        d.chain.append(".chamfer(chamfer)")
        d.feature("0.5 mm chamfers on both outer edges", "both outer end edges chamfered 0.5 mm")
    d.bbox = (outer, outer, length)
    return d


@family
def hex_standoff(rng: random.Random) -> Draft:
    d = Draft("hex_standoff", ["hex standoff", "hexagonal spacer", "hex standoff spacer"], rng)
    flats = rng.choice([5, 5.5, 6, 7, 8, 10, 12, 13])
    length = _step(rng, 6, 80, 1)
    bore = _step(rng, 2, flats - 2.5, 0.5)
    d.param(across_flats=flats, length=length, bore=bore)
    d.chain += [
        ".polygon(6, across_flats, circumscribed=True).extrude(length)",
        '.faces(">Z").workplane().hole(bore)',
    ]
    a, b, c = fmt(flats), fmt(length), fmt(bore)
    d.sizes = [
        f"{a} mm across flats and {b} mm long, with a {c} mm through hole along the axis",
        f"AF {a} mm, length {b} mm, {c} mm axial through bore",
    ]
    d.bbox = (flats, flats / 0.8660254, length)
    return d


@family
def stepped_shaft(rng: random.Random) -> Draft:
    d = Draft("stepped_shaft", ["stepped shaft", "shoulder shaft", "stepped pin"], rng)
    count = rng.choice([2, 3])
    diameters = [_step(rng, 10, 40, 1)]
    while len(diameters) < count:
        diameters.append(_step(rng, 4, diameters[-1] - 2, 1) if diameters[-1] > 6 else 4)
    lengths = [_step(rng, 5, 50, 1) for _ in range(count)]
    for i, (diameter, length) in enumerate(zip(diameters, lengths, strict=True), 1):
        d.param(**{f"diameter_{i}": diameter, f"length_{i}": length})
        d.chain.append(
            f".circle(diameter_{i} / 2).extrude(length_{i})"
            if i == 1
            else f'.faces(">Z").workplane().circle(diameter_{i} / 2).extrude(length_{i})'
        )
    pairs = [f"{fmt(a)} mm x {fmt(b)} mm" for a, b in zip(diameters, lengths, strict=True)]
    words = [
        f"{fmt(a)} mm in diameter for {fmt(b)} mm" for a, b in zip(diameters, lengths, strict=True)
    ]
    d.sizes = [
        f"{count} coaxial sections in order (diameter x length): {', '.join(pairs)}",
        f"made of {count} coaxial cylinders end to end: {', then '.join(words)}",
    ]
    if min(diameters) >= 6 and rng.random() < 0.4:
        bore = _step(rng, 2, min(diameters) - 3, 1)
        d.param(bore=bore)
        d.chain.append('.faces(">Z").workplane().hole(bore)')
        d.feature(f"a {fmt(bore)} mm axial through hole", f"a {fmt(bore)} mm bore along the axis")
    d.bbox = (diameters[0], diameters[0], sum(lengths))
    return d


@family
def grooved_shaft(rng: random.Random) -> Draft:
    d = Draft("grooved_shaft", ["grooved shaft", "shaft with a retaining ring groove"], rng)
    diameter, length = _step(rng, 8, 40, 1), _step(rng, 30, 120, 5)
    groove_width = _step(rng, 1, 5, 0.5)
    groove_depth = _step(rng, 0.5, min(4, diameter / 5), 0.5)
    offset = _step(rng, 3, length // 2 - 5, 1)
    groove_diameter = diameter - 2 * groove_depth
    d.param(diameter=diameter, length=length)
    d.param(groove_width=groove_width, groove_diameter=groove_diameter, groove_offset=offset)
    d.setup = [
        "groove = (",
        '    cq.Workplane("XY")',
        "    .workplane(offset=groove_offset)",
        "    .circle(diameter).circle(groove_diameter / 2)",
        "    .extrude(groove_width)",
        ")",
    ]
    d.chain = [".circle(diameter / 2).extrude(length)", ".cut(groove)"]
    a, b = fmt(diameter), fmt(length)
    d.sizes = [f"{a} mm in diameter and {b} mm long", f"diameter {a} mm, length {b} mm"]
    w, g, o = fmt(groove_width), fmt(groove_diameter), fmt(offset)
    d.feature(
        f"a {w} mm wide groove cut down to {g} mm diameter, starting {o} mm from one end",
        f"one circumferential groove, {w} mm wide with a {g} mm bottom diameter, its near edge "
        f"{o} mm from the end",
    )
    d.bbox = (diameter, diameter, length)
    return d


def _l_profile(d: Draft, base: float, height: float, width: float, thickness: float) -> None:
    d.param(base_length=base, height=height, width=width, thickness=thickness)
    d.setup = [
        "base = cq.Workplane(\"XY\").box("
        "base_length, width, thickness, centered=(False, True, False))",
        "wall = cq.Workplane(\"XY\").box(thickness, width, height, centered=(False, True, False))",
    ]  # fmt: skip
    a, h, w, t = fmt(base), fmt(height), fmt(width), fmt(thickness)
    d.sizes = [
        f"base leg {a} mm, vertical leg {h} mm (both measured on the outside), {w} mm wide, "
        f"{t} mm thick",
        f"{a} mm x {h} mm outer leg lengths, width {w} mm, material thickness {t} mm",
    ]
    d.bbox = (base, width, height)


@family
def l_bracket(rng: random.Random) -> Draft:
    d = Draft("l_bracket", ["L-bracket", "right-angle bracket", "angle bracket"], rng)
    thickness, width = _step(rng, 2, 6, 1), _step(rng, 15, 50, 5)
    base, height = _step(rng, 25, 80, 5), _step(rng, 25, 80, 5)
    _l_profile(d, base, height, width, thickness)
    name, diameter = d.screw("hole_diameter", SMALL if width < 25 else MEDIUM)
    lowest = round(thickness + diameter + 1)
    base_hole = _step(rng, lowest, base - round(diameter + 1), 1)
    wall_hole = _step(rng, lowest, height - round(diameter + 1), 1)
    d.param(base_hole_x=base_hole, wall_hole_z=wall_hole)
    d.setup += [
        'base = base.faces(">Z").workplane(origin=(base_hole_x, 0, 0)).hole(hole_diameter)',
        'wall = wall.faces(">X").workplane(origin=(0, 0, wall_hole_z)).hole(hole_diameter)',
    ]
    d.start, d.chain = "base", [".union(wall)"]
    b, w, h = fmt(base_hole), fmt(wall_hole), fmt(diameter)
    d.feature(
        f"one {name} clearance hole centered across the width in each leg: {b} mm from the outer "
        f"corner on the base and {w} mm from the outer corner on the vertical leg",
        f"a {h} mm hole in the base {b} mm from the outside of the bend and a {h} mm hole in the "
        f"vertical leg {w} mm above the bottom, both on the center of the width",
    )
    return d


@family
def gusset_bracket(rng: random.Random) -> Draft:
    d = Draft("gusset_bracket", ["reinforced L-bracket", "gusseted angle bracket"], rng)
    thickness, width = _step(rng, 3, 6, 1), _step(rng, 20, 50, 5)
    base, height = _step(rng, 30, 80, 5), _step(rng, 30, 80, 5)
    _l_profile(d, base, height, width, thickness)
    leg = _step(rng, 10, min(base, height) - thickness - 5, 1)
    d.param(gusset_leg=leg, gusset_thickness=thickness)
    d.setup += [
        "gusset = (",
        '    cq.Workplane("XZ")',
        "    .moveTo(thickness, thickness)",
        "    .lineTo(thickness + gusset_leg, thickness)",
        "    .lineTo(thickness, thickness + gusset_leg)",
        "    .close()",
        "    .extrude(gusset_thickness / 2, both=True)",
        ")",
    ]
    d.start, d.chain = "base", [".union(wall).union(gusset)"]
    g, t = fmt(leg), fmt(thickness)
    d.feature(
        f"a triangular gusset in the inner corner, centered on the width, with {g} mm legs and "
        f"{t} mm thick",
        f"a central {t} mm thick right-triangle rib joining both legs, {g} mm along each leg",
    )
    return d


@family
def u_channel(rng: random.Random) -> Draft:
    d = Draft("u_channel", ["U-channel", "U-bracket", "channel section"], rng)
    thickness = _step(rng, 2, 5, 1)
    length, width = _step(rng, 20, 120, 5), _step(rng, 20, 60, 5)
    height = _step(rng, 10, 50, 5)
    d.param(length=length, width=width, height=height, thickness=thickness)
    d.setup = [
        "inner = (",
        '    cq.Workplane("XY")',
        "    .box(length, width - 2 * thickness, height, centered=(True, True, False))",
        "    .translate((0, 0, thickness))",
        ")",
    ]
    d.chain = [".box(length, width, height, centered=(True, True, False))", ".cut(inner)"]
    a, w, h, t = fmt(length), fmt(width), fmt(height), fmt(thickness)
    d.sizes = [
        f"{a} mm long, {w} mm outer width, {h} mm high, {t} mm wall thickness",
        f"outer size {a} x {w} x {h} mm (length x width x height) with {t} mm walls and base",
    ]
    if length >= 40:
        name, diameter = d.screw("hole_diameter", SMALL)
        spacing = _step(rng, 14, length - 2 * diameter - 4, 2)
        d.param(hole_spacing=spacing)
        d.chain += [
            '.faces("<Z").workplane()',
            ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
            ".hole(hole_diameter, thickness)",
        ]
        where = f"in the base, {fmt(spacing)} mm apart on the lengthwise centerline"
        d.feature(*holes("two", name, diameter, where))
    d.bbox = (length, width, height)
    return d


@family
def t_bracket(rng: random.Random) -> Draft:
    d = Draft("t_bracket", ["T-bracket", "T-shaped bracket"], rng)
    thickness, width = _step(rng, 3, 8, 1), _step(rng, 15, 50, 5)
    base, height = _step(rng, 40, 100, 5), _step(rng, 20, 70, 5)
    d.param(base_length=base, height=height, width=width, thickness=thickness)
    d.setup = [
        'base = cq.Workplane("XY").box('
        "base_length, width, thickness, centered=(True, True, False))",
        'web = cq.Workplane("XY").box(thickness, width, height, centered=(True, True, False))',
    ]
    name, diameter = d.screw("hole_diameter", SMALL)
    spacing = _step(rng, round(thickness + 2 * diameter + 2), base - round(2 * diameter + 2), 2)
    d.param(hole_spacing=spacing)
    d.start = "base"
    d.chain = [
        '.faces(">Z").workplane()',
        ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
        ".hole(hole_diameter)",
        ".union(web)",
    ]
    a, h, w, t = fmt(base), fmt(height), fmt(width), fmt(thickness)
    d.sizes = [
        f"base {a} mm long and {w} mm wide, a central upright web, {h} mm total height, all walls "
        f"{t} mm thick",
        f"{a} mm base length, {w} mm width, {h} mm overall height, {t} mm thick base and web",
    ]
    where = f"in the base, one on each side of the web, {fmt(spacing)} mm apart"
    d.feature(*holes("two", name, diameter, where))
    d.bbox = (base, width, height)
    return d


@family
def enclosure(rng: random.Random) -> Draft:
    d = Draft("enclosure", ["open-top box", "electronics enclosure without a lid", "tray"], rng)
    length, width = _step(rng, 40, 140, 5), _step(rng, 30, 100, 5)
    height, wall = _step(rng, 15, 60, 5), _step(rng, 1.5, 4, 0.5)
    d.param(length=length, width=width, height=height, wall=wall)
    d.chain.append(".box(length, width, height)")
    a, b, c, w = fmt(length), fmt(width), fmt(height), fmt(wall)
    d.sizes = [
        f"{a} x {b} x {c} mm outside, {w} mm walls and floor",
        f"outer dimensions {a} mm by {b} mm by {c} mm high, wall and floor thickness {w} mm",
    ]
    if rng.random() < 0.5:
        radius = _step(rng, wall + 1, wall + 5, 0.5)
        d.param(corner_radius=radius)
        d.chain.append('.edges("|Z").fillet(corner_radius)')
        r = fmt(radius)
        d.feature(f"{r} mm outer corner radii", f"vertical outer edges rounded to R{r}")
    d.chain.append('.faces(">Z").shell(-wall)')
    d.bbox = (length, width, height)
    return d


@family
def box_lid(rng: random.Random) -> Draft:
    d = Draft("box_lid", ["box lid", "enclosure lid"], rng)
    length, width = _step(rng, 40, 140, 5), _step(rng, 30, 100, 5)
    thickness, inset, lip = _step(rng, 2, 5, 1), _step(rng, 2, 5, 0.5), _step(rng, 2, 8, 1)
    _plate(d, length, width, thickness)
    d.param(lip_inset=inset, lip_height=lip)
    d.chain += [
        '.faces("<Z").workplane()',
        ".rect(length - 2 * lip_inset, width - 2 * lip_inset).extrude(lip_height)",
    ]
    i, h = fmt(inset), fmt(lip)
    d.feature(
        f"a solid rectangular locating step on the underside, {h} mm high and inset {i} mm from "
        "all edges",
        f"a raised solid plug {h} mm tall under the lid, set back {i} mm from every side",
    )
    d.bbox = (length, width, thickness + lip)
    return d


@family
def link_arm(rng: random.Random) -> Draft:
    d = Draft("link_arm", ["link arm", "linkage bar", "connecting link"], rng)
    width, thickness = _step(rng, 10, 30, 1), _step(rng, 2, 10, 1)
    spacing = _step(rng, width + 5, 150, 5)
    hole = _step(rng, 3, width - 5, 1)
    d.param(hole_spacing=spacing, width=width, thickness=thickness, hole_diameter=hole)
    d.chain += [
        ".slot2D(hole_spacing + width, width).extrude(thickness)",
        '.faces(">Z").workplane()',
        ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
        ".hole(hole_diameter)",
    ]
    s, w, t, h = fmt(spacing), fmt(width), fmt(thickness), fmt(hole)
    d.sizes = [
        f"{w} mm wide and {t} mm thick with fully rounded ends",
        f"width {w} mm, thickness {t} mm, semicircular ends",
    ]
    d.feature(
        f"two {h} mm holes {s} mm apart, concentric with the rounded ends",
        f"a {h} mm through hole at the center of each end radius, {s} mm center to center",
    )
    d.bbox = (spacing + width, width, thickness)
    return d


@family
def gusset_plate(rng: random.Random) -> Draft:
    d = Draft("gusset_plate", ["triangular gusset plate", "right-triangle plate"], rng)
    leg_x, leg_y = _step(rng, 40, 100, 5), _step(rng, 40, 100, 5)
    thickness = _step(rng, 2, 8, 1)
    name, diameter = d.screw("hole_diameter", SMALL)
    # Отверстие возле прямого угла всегда внутри треугольника.
    offset = _step(rng, round(diameter + 2), min(leg_x, leg_y) // 4, 1)
    d.param(leg_x=leg_x, leg_y=leg_y, thickness=thickness, hole_offset=offset)
    d.chain = [
        ".polyline([(0, 0), (leg_x, 0), (0, leg_y)]).close()",
        ".extrude(thickness)",
        '.faces(">Z").workplane(origin=(hole_offset, hole_offset, 0))',
        ".hole(hole_diameter)",
    ]
    a, b, t, o = fmt(leg_x), fmt(leg_y), fmt(thickness), fmt(offset)
    d.sizes = [
        f"legs {a} mm and {b} mm, {t} mm thick",
        f"{a} mm x {b} mm perpendicular sides, thickness {t} mm",
    ]
    d.feature(*holes("one", name, diameter, f"near the right-angle corner, {o} mm from both legs"))
    d.bbox = (leg_x, leg_y, thickness)
    return d


@family
def shaft_collar(rng: random.Random) -> Draft:
    d = Draft("shaft_collar", ["shaft collar", "set-screw collar"], rng)
    bore = _step(rng, 4, 25, 1)
    outer, width = bore + 2 * _step(rng, 4, 10, 1), _step(rng, 7, 20, 1)
    d.param(outer_diameter=outer, bore=bore, width=width)
    screw = _step(rng, 2.5, min(5, width - 4), 0.5)
    d.param(screw_hole=screw)
    d.setup = [
        "screw_cut = (",
        '    cq.Workplane("XZ")',
        "    .center(0, width / 2)",
        "    .circle(screw_hole / 2)",
        "    .extrude(outer_diameter)",
        ")",
    ]
    d.chain = [
        ".circle(outer_diameter / 2).circle(bore / 2).extrude(width)",
        ".cut(screw_cut)",
    ]
    a, b, w, s = fmt(outer), fmt(bore), fmt(width), fmt(screw)
    d.sizes = [
        f"{a} mm outer diameter, {b} mm bore, {w} mm wide",
        f"OD {a} mm, bore {b} mm, width {w} mm",
    ]
    d.feature(
        f"one radial {s} mm set-screw hole through one side of the wall into the bore, centered "
        "on the width",
        f"a single {s} mm radial hole at mid-width, from the outside into the bore",
    )
    d.bbox = (outer, outer, width)
    return d


@family
def bearing_block(rng: random.Random) -> Draft:
    d = Draft("bearing_block", ["bearing block", "shaft support block", "pillow block"], rng)
    bore = _step(rng, 6, 26, 1)
    height, width = bore + 2 * _step(rng, 5, 10, 1), _step(rng, 12, 30, 2)
    name, diameter = d.screw("hole_diameter", SMALL if width < 16 else MEDIUM)
    spacing = _step(rng, round(bore + diameter + 6), round(bore + diameter + 30), 1)
    length = spacing + 2 * _step(rng, round(diameter + 2), 14, 1)
    d.param(length=length, width=width, height=height, bore=bore, hole_spacing=spacing)
    d.chain += [
        ".box(length, width, height)",
        '.faces(">Y").workplane(centerOption="CenterOfMass").hole(bore)',
        # Без origin начало координат остаётся на боковой грани, и отверстия уезжают на край.
        '.faces(">Z").workplane(origin=(0, 0, 0))',
        ".pushPoints([(-hole_spacing / 2, 0), (hole_spacing / 2, 0)])",
        ".hole(hole_diameter)",
    ]
    d.sizes = dims(rng, length, width, height, "high")
    b, s = fmt(bore), fmt(spacing)
    d.feature(
        f"a {b} mm horizontal bore through the width, centered on the long side face",
        f"a centered {b} mm shaft bore running front to back across the {fmt(width)} mm width",
    )
    where = f"running vertically on either side of the bore, {s} mm apart along the length"
    d.feature(*holes("two", name, diameter, where))
    d.bbox = (length, width, height)
    return d
