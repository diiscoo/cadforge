"""Детали из случайных сочетаний: основание и несколько непересекающихся элементов.

Каждый элемент описан дважды. Первый раз как шаги CadQuery (это учит модель), второй раз как набор
простых тел Prim. По ним считается ожидаемый объём и строится независимый эталон для тестов.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise

from cadforge.data.draft import CLEARANCE, Draft, dims, fmt, holes

SCREWS = ("M2.5", "M3", "M4", "M5", "M6")
# Цековка под винт с внутренним шестигранником и зенковка 90°: диаметр и глубина / диаметр.
CBORE = {"M3": (6.5, 3.4), "M4": (8, 4.4), "M5": (10, 5.4), "M6": (11, 6.4)}
CSK = {"M3": 6.5, "M4": 9, "M5": 11}
GAP = 1.5  # минимальная стенка между элементами, мм
# Начало координат новой плоскости CadQuery берёт от предыдущей, поэтому .center() сдвинул бы и
# все следующие элементы. Смещённые элементы ставим через pushPoints, боковые отверстия делаем последними.
TOP = '.faces(">Z").workplane()'
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight"}


def _hexagon(flats: float) -> list[tuple[float, float]]:
    """Вершины шестиугольника, две из них на оси Y: так же ставит их circumscribed=True."""
    r = flats / math.cos(math.pi / 6) / 2
    angles = [math.pi / 2 + math.pi / 3 * i for i in range(6)]
    return [(r * math.cos(a), r * math.sin(a)) for a in angles]


@dataclass(frozen=True)
class Prim:
    """Простое тело вдоль оси axis от start до end. (u, v) — центр в плоскости сечения.

    Для оси z это (x, y), для x это (y, z), для y это (x, z).
    """

    sign: int
    shape: str  # cylinder, cone, box, slot, hex
    size: tuple[float, ...]
    u: float
    v: float
    start: float
    end: float
    axis: str = "z"

    @property
    def volume(self) -> float:
        a = self.size
        area = {
            "cylinder": lambda: math.pi / 4 * a[0] ** 2,
            "cone": lambda: math.pi / 12 * (a[0] ** 2 + a[0] * a[1] + a[1] ** 2),
            "box": lambda: a[0] * a[1],
            "slot": lambda: (max(a) - min(a)) * min(a) + math.pi / 4 * min(a) ** 2,
            "hex": lambda: math.sqrt(3) / 2 * a[0] ** 2,
        }[self.shape]()
        return self.sign * area * (self.end - self.start)

    def code(self) -> str:
        plane = {"z": "XY", "x": "YZ", "y": "XZ"}[self.axis]
        a = self.size
        # Нормаль плоскости XZ смотрит в -Y, поэтому там тело строится от конца к началу.
        offset, height = self.start, self.end - self.start
        if self.axis == "y":
            offset = -self.end
        head = (
            f'cq.Workplane("{plane}").workplane(offset={offset!r}).center({self.u!r}, {self.v!r})'
        )
        return (
            head
            + {
                "cylinder": lambda: f".circle({a[0] / 2!r}).extrude({height!r})",
                "cone": lambda: (
                    f".circle({a[0] / 2!r}).workplane(offset={height!r}).circle({a[1] / 2!r}).loft()"
                ),
                "box": lambda: f".rect({a[0]!r}, {a[1]!r}).extrude({height!r})",
                "slot": lambda: (
                    f".slot2D({max(a)!r}, {min(a)!r}, {0 if a[0] >= a[1] else 90}).extrude({height!r})"
                ),
                "hex": lambda: f".polyline({_hexagon(a[0])!r}).close().extrude({height!r})",
            }[self.shape]()
        )


@dataclass
class Composed(Draft):
    """Черновик с независимым описанием геометрии."""

    prims: list[Prim] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    base_volume: float = 0.0
    base_code: str = ""

    @property
    def signature(self) -> str:
        """Сочетание основания и элементов: по нему делим на обучение и проверку."""
        return "+".join([self.family, *sorted(self.kinds)])

    @property
    def volume(self) -> float:
        return self.base_volume + sum(p.volume for p in self.prims)

    def reference_code(self) -> str:
        """Та же деталь из простых тел, без общих шагов с учебным кодом."""
        lines = ["import cadquery as cq", f"result = {self.base_code}"]
        for prim in sorted(self.prims, key=lambda p: -p.sign):
            lines.append(f"result = result.{'union' if prim.sign > 0 else 'cut'}({prim.code()})")
        return "\n".join(lines) + "\n"

    def new(self, name: str, value: float) -> str:
        """Создаёт параметр со свободным именем."""
        free, index = name, 2
        while free in self.params:
            free, index = f"{name}_{index}", index + 1
        self.params[free] = value
        return free


@dataclass(frozen=True)
class Area:
    """Занятый прямоугольник или круг (тогда width = 0 и length это диаметр)."""

    x: float
    y: float
    length: float
    width: float = 0

    def outline(self, margin: float) -> list[tuple[float, float]]:
        if not self.width:
            r = self.length / 2 + margin
            angles = [math.tau * i / 24 for i in range(24)]
            return [(self.x + r * math.cos(a), self.y + r * math.sin(a)) for a in angles]
        a, b = self.length / 2 + margin, self.width / 2 + margin
        ticks = [i / 6 for i in range(-6, 7)]
        edge = [(a * t, s * b) for t in ticks for s in (-1, 1)]
        edge += [(s * a, b * t) for t in ticks for s in (-1, 1)]
        return [(self.x + x, self.y + y) for x, y in edge]

    def distance(self, other: Area) -> float:
        dx, dy = abs(self.x - other.x), abs(self.y - other.y)
        if not self.width and not other.width:
            return math.hypot(dx, dy) - (self.length + other.length) / 2
        half = [(s.length / 2, s.width / 2) if s.width else (0, 0) for s in (self, other)]
        rounding = sum(s.length / 2 for s in (self, other) if not s.width)
        gx, gy = dx - half[0][0] - half[1][0], dy - half[0][1] - half[1][1]
        return math.hypot(max(gx, 0), max(gy, 0)) + min(max(gx, gy), 0) - rounding


@dataclass
class Face:
    """Плоская верхняя грань, на которой размещаются элементы."""

    length: float
    width: float
    z0: float
    z1: float
    inside: Callable[[float, float], bool]
    is_box: bool = False
    noun: str = "plate"
    taken: list[Area] = field(default_factory=list)

    @property
    def thickness(self) -> float:
        return self.z1 - self.z0

    def place(self, *areas: Area) -> bool:
        """Занимает место, если элементы не касаются друг друга, края и уже занятого."""
        for i, area in enumerate(areas):
            if not all(self.inside(x, y) for x, y in area.outline(GAP)):
                return False
            if any(area.distance(b) < GAP for b in [*self.taken, *areas[:i]]):
                return False
        self.taken += areas
        return True


def step(rng: random.Random, low: float, high: float, size: float = 1) -> float:
    if high < low:
        raise Misfit
    return round(low + size * rng.randint(0, int((high - low) / size + 1e-9)), 3)


class Misfit(Exception):
    """Элемент не помещается, пробуем другой."""


def need(condition: bool) -> None:
    if not condition:
        raise Misfit


# ---------------------------------------------------------------- отверстия


def _drill(d: Composed, f: Face, points, prefix: str, plain_only: bool = False):
    """Вид отверстия: (шаг CadQuery, фраза об отверстиях, занимаемый диаметр)."""
    rng = d.rng
    style = "plain" if plain_only else rng.choice(["plain"] * 4 + ["cbore", "csk", "blind"])
    if style == "cbore":
        screw = rng.choice(list(CBORE))
        head, depth = CBORE[screw]
        need(f.thickness >= depth + 2)
        hole = CLEARANCE[screw]
        prims = [
            ("cylinder", (hole,), f.z0, f.z1 - depth),
            ("cylinder", (head,), f.z1 - depth, f.z1),
        ]
        width = head
    elif style == "csk":
        screw = rng.choice(list(CSK))
        head, hole = CSK[screw], CLEARANCE[screw]
        depth = (head - hole) / 2
        need(f.thickness >= depth + 1)
        prims = [
            ("cylinder", (hole,), f.z0, f.z1 - depth),
            ("cone", (hole, head), f.z1 - depth, f.z1),
        ]
        width = head
    elif style == "blind":
        screw, hole = None, step(rng, 3, 12, 0.5)
        depth = step(rng, 2, f.thickness - 2)
        prims = [("cylinder", (hole,), f.z1 - depth, f.z1)]
        width = hole
    else:
        screw = rng.choice(SCREWS) if rng.random() < 0.6 else None
        hole = CLEARANCE[screw] if screw else step(rng, 2, 12, 0.5)
        prims = [("cylinder", (hole,), f.z0, f.z1)]
        width = hole
    need(f.place(*(Area(x, y, width) for x, y in points)))
    name = d.new(f"{prefix}_diameter", hole)
    if screw:
        d.screws[name] = screw
    h = fmt(hole)
    if style == "cbore":
        a, b = d.new("cbore_diameter", head), d.new("cbore_depth", depth)
        call = f".cboreHole({name}, {a}, {b})"
        tail = [
            f", counterbored {fmt(head)} mm diameter x {fmt(depth)} mm deep from the top",
            f", with {fmt(head)} mm counterbores {fmt(depth)} mm deep on the top face",
        ]
    elif style == "csk":
        a = d.new("csk_diameter", head)
        call = f".cskHole({name}, {a}, 90)"
        tail = [
            f", countersunk to {fmt(head)} mm diameter at 90 degrees from the top",
            f", with 90 degree countersinks of {fmt(head)} mm diameter on the top face",
        ]
    elif style == "blind":
        call = f".hole({name}, {d.new('hole_depth', depth)})"
        tail = [f", {fmt(depth)} mm deep", f", blind, {fmt(depth)} mm deep from the top"]
    else:
        call, tail = f".hole({name})", ["", ""]
    for shape, size, start, end in prims:
        d.prims += [Prim(-1, shape, size, x, y, start, end) for x, y in points]
    kind = "" if style == "plain" else f"_{style}"

    def phrases(count: str, where: str) -> list[str]:
        if style == "blind":
            noun = "hole" if count.startswith(("a", "one")) else "holes"
            return [f"{count} {h} mm diameter {noun} {where}{t}" for t in tail]
        if screw:
            return [p + rng.choice(tail) for p in holes(count, screw, hole, where)]
        noun = "hole" if count.startswith(("a", "one")) else "holes"
        return [
            f"{count} {h} mm through {noun} {where}{tail[0]}",
            f"{count} {h} mm diameter through {noun} {where}{tail[1]}",
        ]

    return call, phrases, kind


def center_hole(d: Composed, f: Face) -> None:
    rng = d.rng
    if rng.random() < 0.6:
        bore = step(rng, 4, min(f.length, f.width) * 0.6)
        need(f.place(Area(0, 0, bore)))
        d.chain.append(f"{TOP}.hole({d.new('bore', bore)})")
        d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, f.z0, f.z1))
        b = fmt(bore)
        d.feature(
            f"a central {b} mm through hole",
            f"a {b} mm diameter hole through the center",
            f"a {b} mm center bore",
        )
        d.kinds.append("center_hole")
        return
    call, phrases, kind = _drill(d, f, [(0, 0)], "center_hole")
    d.chain.append(TOP + call)
    d.feature(*phrases("a", "in the center"))
    d.kinds.append("center_hole" + kind)


def rect_holes(d: Composed, f: Face) -> None:
    rng = d.rng
    corner = f.is_box and rng.random() < 0.4
    if corner:
        offset = step(rng, 4, max(4, min(f.length, f.width) // 3), 0.5)
        a, b = f.length - 2 * offset, f.width - 2 * offset
    else:
        a = step(rng, 8, f.length - 6, rng.choice([0.5, 1, 2]))
        b = a if rng.random() < 0.5 or not f.is_box else step(rng, 8, f.width - 6, 1)
    need(min(a, b) >= 6)
    points = [(sx * a / 2, sy * b / 2) for sx in (-1, 1) for sy in (-1, 1)]
    call, phrases, kind = _drill(d, f, points, "corner_hole" if corner else "pattern_hole")
    if corner:
        name, o = d.new("edge_offset", offset), fmt(offset)
        rect = f".rect(length - 2 * {name}, width - 2 * {name}, forConstruction=True)"
        where = [
            f"at the corners, {o} mm from each edge",
            f"in the corners with centers {o} mm from the edges",
            f"near the corners, inset {o} mm from both edges",
        ]
    elif a == b:
        name, s = d.new("hole_square", a), fmt(a)
        rect = f".rect({name}, {name}, forConstruction=True)"
        where = [
            f"on a {s} mm square",
            f"in a centered square pattern, {s} mm apart",
            f"at the corners of a centered {s} x {s} mm square",
        ]
    else:
        x, y = d.new("pattern_length", a), d.new("pattern_width", b)
        rect = f".rect({x}, {y}, forConstruction=True)"
        where = [
            f"in a centered {fmt(a)} x {fmt(b)} mm rectangular pattern",
            f"on a centered rectangle, {fmt(a)} mm apart along the length and {fmt(b)} mm apart "
            "along the width",
        ]
    d.chain += [TOP, f"{rect}.vertices(){call}"]
    d.feature(*phrases("four", rng.choice(where)))
    d.kinds.append(("corner_holes" if corner else "rect_holes") + kind)


def bolt_circle(d: Composed, f: Face) -> None:
    rng = d.rng
    count = rng.choice([3, 4, 5, 6, 8])
    circle = step(rng, 12, min(f.length, f.width) - 6)
    angles = [math.tau * i / count for i in range(count)]
    points = [(circle / 2 * math.cos(a), circle / 2 * math.sin(a)) for a in angles]
    call, phrases, kind = _drill(d, f, points, "bolt_hole")
    c, n = d.new("bolt_circle", circle), d.new("bolt_count", count)
    d.chain += [TOP, f".polarArray({c} / 2, 0, 360, {n}){call}"]
    where = rng.choice(
        [
            f"equally spaced on a {fmt(circle)} mm bolt circle",
            f"evenly spaced on a {fmt(circle)} mm diameter circle",
        ]
    )
    # Где стоит первое отверстие, на прямоугольной детали важно.
    where += ", the first one on the +X axis" if f.is_box or count in (3, 5) else ""
    d.feature(*phrases(WORDS[count], where))
    d.kinds.append("bolt_circle" + kind)


def hole_row(d: Composed, f: Face) -> None:
    rng = d.rng
    count, along = rng.choice([2, 2, 3, 4, 5]), rng.random() < 0.7
    need(count > 2 or "side_hole" not in d.kinds)
    span = f.length if along else f.width
    spacing = step(rng, 6, (span - 8) / (count - 1), rng.choice([0.5, 1, 2]))
    shift = 0 if rng.random() < 0.6 else rng.choice([-1, 1]) * step(rng, 3, 30)
    line = [spacing * (i - (count - 1) / 2) for i in range(count)]
    points = [(t, shift) if along else (shift, t) for t in line]
    call, phrases, kind = _drill(d, f, points, "row_hole")
    s = d.new("hole_spacing", spacing)
    where = f"spaced {fmt(spacing)} mm apart " if count == 2 else f"at {fmt(spacing)} mm pitch "
    where = f"in a row {where}" if count > 2 else where
    where += "along the length" if along else "along the width"
    fixed = "0"
    if shift:
        fixed = d.new("row_offset", shift)
        where += f", on the line {'y' if along else 'x'} = {fmt(shift)} mm from the center"
    else:
        where += rng.choice([", centered", " on the centerline"])
    if count == 2:
        ends = [f"-{s} / 2", f"{s} / 2"]
        pattern = ", ".join(f"({t}, {fixed})" if along else f"({fixed}, {t})" for t in ends)
        d.chain += [TOP, f".pushPoints([{pattern}]){call}"]
    else:
        n = d.new("hole_count", count)
        if shift:
            t = f"(i - ({n} - 1) / 2) * {s}"
            point = f"({t}, {fixed})" if along else f"({fixed}, {t})"
            d.chain += [TOP, f".pushPoints([{point} for i in range({n})]){call}"]
        else:
            array = f"{s}, 1, {n}, 1" if along else f"1, {s}, 1, {n}"
            d.chain += [TOP, f".rarray({array}){call}"]
    d.feature(*phrases(WORDS[count], where))
    d.kinds.append(("pair" if count == 2 else "row") + ("_shifted" if shift else "") + kind)


def hole_grid(d: Composed, f: Face) -> None:
    rng = d.rng
    nx, ny = rng.randint(2, 6), rng.randint(2, 5)
    need(nx * ny > 4)
    px = step(rng, 6, (f.length - 8) / (nx - 1))
    py = px if rng.random() < 0.6 else step(rng, 6, (f.width - 8) / (ny - 1))
    need((ny - 1) * py < f.width)
    points = [
        (px * (i - (nx - 1) / 2), py * (j - (ny - 1) / 2)) for i in range(nx) for j in range(ny)
    ]
    call, phrases, kind = _drill(d, f, points, "grid_hole", plain_only=True)
    if px == py:
        x = y = d.new("pitch", px)
        where = f"at {fmt(px)} mm pitch"
    else:
        x, y = d.new("pitch_x", px), d.new("pitch_y", py)
        where = f"with {fmt(px)} mm pitch along the length and {fmt(py)} mm along the width"
    a, b = d.new("columns", nx), d.new("rows", ny)
    d.chain += [TOP, f".rarray({x}, {y}, {a}, {b}){call}"]
    d.feature(*phrases(f"a centered {nx} x {ny} grid ({nx} along the length) of", where))
    d.features[-1] = [p.replace(" hole ", " holes ") for p in d.features[-1]]
    d.kinds.append("grid" + kind)


def _spot(d: Composed, f: Face) -> tuple[float, float]:
    x = d.rng.choice([-1, 1]) * step(d.rng, 0, f.length / 2 - 3)
    y = d.rng.choice([-1, 1]) * step(d.rng, 0, f.width / 2 - 3)
    need(x != 0 or y != 0)
    return x + 0.0, y + 0.0


def _at(rng: random.Random, x: float, y: float) -> str:
    return rng.choice(
        [
            f"at x = {fmt(x)} mm, y = {fmt(y)} mm from the center",
            f"centered at ({fmt(x)}, {fmt(y)}) mm relative to the center",
        ]
    )


def placed_hole(d: Composed, f: Face) -> None:
    x, y = _spot(d, f)
    call, phrases, kind = _drill(d, f, [(x, y)], "hole")
    a, b = d.new("hole_x", x), d.new("hole_y", y)
    d.chain.append(f"{TOP}.pushPoints([({a}, {b})]){call}")
    d.feature(*phrases("one", _at(d.rng, x, y)))
    d.kinds.append("placed_hole" + kind)


# ---------------------------------------------------------------- вырезы


def _cut(d: Composed, f: Face, prefix: str) -> tuple[str, float, str, str]:
    """Сквозной вырез или карман: (шаг, низ, слово, хвост фразы)."""
    if f.thickness < 5 or d.rng.random() < 0.5:
        return ".cutThruAll()", f.z0, "through ", ""
    depth = step(d.rng, 2, f.thickness - 2)
    name = d.new(f"{prefix}_depth", depth)
    return f".cutBlind(-{name})", f.z1 - depth, "", f", {fmt(depth)} mm deep"


def cutout(d: Composed, f: Face) -> None:
    rng = d.rng
    x, y = (0, 0) if rng.random() < 0.65 else _spot(d, f)
    a, b = step(rng, 6, f.length * 0.7), step(rng, 6, f.width * 0.7)
    need(f.place(Area(x, y, a, b)))
    na, nb = d.new("cutout_length", a), d.new("cutout_width", b)
    call, z, word, tail = _cut(d, f, "cutout")
    center, where = "", "centered "
    if (x, y) != (0, 0):
        center = f".pushPoints([({d.new('cutout_x', x)}, {d.new('cutout_y', y)})])"
        where, tail = "", f" {_at(rng, x, y)}{tail}"
    d.chain.append(f"{TOP}{center}.rect({na}, {nb}){call}")
    d.prims.append(Prim(-1, "box", (a, b), x, y, z, f.z1))
    noun = "cutout" if word else "pocket"
    d.feature(
        f"a {where}rectangular {word}{noun} {fmt(a)} x {fmt(b)} mm{tail}",
        f"a {where}{fmt(a)} mm by {fmt(b)} mm rectangular {word}{noun}, the first size along the "
        f"length,{tail}".rstrip(","),
    )
    d.features[-1] = [p.replace(",,", ",") for p in d.features[-1]]
    d.kinds.append(noun + ("" if (x, y) == (0, 0) else "_placed"))


def round_pocket(d: Composed, f: Face) -> None:
    rng = d.rng
    need(f.thickness >= 5)
    size, depth = step(rng, 8, min(f.length, f.width) * 0.7), step(rng, 2, f.thickness - 2)
    need(f.place(Area(0, 0, size)))
    a, b = d.new("pocket_diameter", size), d.new("pocket_depth", depth)
    d.chain.append(f"{TOP}.circle({a} / 2).cutBlind(-{b})")
    d.prims.append(Prim(-1, "cylinder", (size,), 0, 0, f.z1 - depth, f.z1))
    s, t = fmt(size), fmt(depth)
    options = [
        f"a central round pocket {s} mm in diameter and {t} mm deep",
        f"a circular recess in the center of the top face, {s} mm diameter, {t} mm deep",
    ]
    kind = "round_pocket"
    if rng.random() < 0.5 and size >= 10:
        bore = step(rng, 3, size - 5)
        d.chain.append(f"{TOP}.hole({d.new('bore', bore)})")
        d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, f.z0, f.z1 - depth))
        options = [f"{o}, with a {fmt(bore)} mm through hole in its center" for o in options]
        kind += "_bored"
    d.feature(*options)
    d.kinds.append(kind)


def nut_trap(d: Composed, f: Face) -> None:
    rng = d.rng
    need(f.thickness >= 5)
    screw = rng.choice(["M3", "M4", "M5", "M6"])
    flats, hole = {"M3": 5.7, "M4": 7.2, "M5": 8.2, "M6": 10.2}[screw], CLEARANCE[screw]
    depth = step(rng, 2, f.thickness - 2, 0.5)
    need(f.place(Area(0, 0, flats / math.cos(math.pi / 6))))
    name = d.new("center_hole_diameter", hole)
    d.screws[name] = screw
    a, b = d.new("nut_across_flats", flats), d.new("nut_depth", depth)
    d.chain += [
        f"{TOP}.hole({name})",
        f"{TOP}.polygon(6, {a}, circumscribed=True).cutBlind(-{b})",
    ]
    d.prims += [
        Prim(-1, "cylinder", (hole,), 0, 0, f.z0, f.z1 - depth),
        Prim(-1, "hex", (flats,), 0, 0, f.z1 - depth, f.z1),
    ]
    s, t = fmt(flats), fmt(depth)
    d.feature(
        f"a central {screw} clearance hole with a hexagonal nut pocket on top, {s} mm across flats "
        f"and {t} mm deep, two corners of the hexagon on the Y axis",
        f"a {fmt(hole)} mm through hole in the center and a hex recess around it in the top face "
        f"({s} mm across flats, {t} mm deep, corners pointing along Y)",
    )
    d.kinds.append("nut_trap")


def slots(d: Composed, f: Face) -> None:
    rng = d.rng
    along, pair = rng.random() < 0.6, rng.random() < 0.45
    width = step(rng, 3, 10, 0.5)
    length = step(rng, math.ceil(width * 1.5), (f.length if along else f.width) * 0.8)
    gap = (
        step(rng, math.ceil(width + 3), (f.width if along else f.length) - width - 4) if pair else 0
    )
    size = (length, width) if along else (width, length)
    shifts = (-gap / 2, gap / 2) if pair else (0,)
    points = [(0, s) if along else (s, 0) for s in shifts]
    need(f.place(*(Area(x, y, *size) for x, y in points)))
    a, b = d.new("slot_length", length), d.new("slot_width", width)
    call, z, word, tail = _cut(d, f, "slot")
    angle = "" if along else ", 90"
    push = ""
    if pair:
        s = d.new("slot_spacing", gap)
        push = (
            f".pushPoints([(0, -{s} / 2), (0, {s} / 2)])"
            if along
            else f".pushPoints([(-{s} / 2, 0), ({s} / 2, 0)])"
        )
    d.chain += [f"{TOP}{push}", f".slot2D({a}, {b}{angle}){call}"]
    d.prims += [Prim(-1, "slot", size, x, y, z, f.z1) for x, y in points]
    direction = "along the length" if along else "along the width"
    la, wb = fmt(length), fmt(width)
    if pair:
        d.feature(
            f"two parallel {word}slots with rounded ends {direction}, each {la} mm overall length "
            f"and {wb} mm wide, {fmt(gap)} mm apart center to center{tail}",
            f"two obround {word}slots {la} x {wb} mm (overall) {direction}, centerlines "
            f"{fmt(gap)} mm apart{tail}",
        )
    else:
        d.feature(
            f"a central {word}slot with rounded ends {direction}, {la} mm overall length and {wb} "
            f"mm wide{tail}",
            f"one centered obround {word}slot {la} x {wb} mm (overall) {direction}{tail}",
        )
    d.kinds.append(("slot_pair" if pair else "slot") + ("" if word else "_blind"))


def end_notches(d: Composed, f: Face) -> None:
    rng = d.rng
    need(f.is_box)
    depth, width = step(rng, 3, f.length * 0.25), step(rng, 4, f.width * 0.6)
    areas = [Area(s * (f.length - depth) / 2, 0, depth, width) for s in (-1, 1)]
    need(all(a.distance(b) >= GAP for a in areas for b in f.taken) and f.width - width >= 8)
    f.taken += areas
    a, b = d.new("notch_depth", depth), d.new("notch_width", width)
    d.chain += [
        f"{TOP}.pushPoints([(-length / 2, 0), (length / 2, 0)])",
        f".rect(2 * {a}, {b}).cutThruAll()",
    ]
    d.prims += [Prim(-1, "box", (depth, width), s.x, 0, f.z0, f.z1) for s in areas]
    p, q = fmt(depth), fmt(width)
    d.feature(
        f"a rectangular notch in the middle of each short end, {q} mm wide and {p} mm deep",
        f"two open notches, one centered on each end of the length, {q} mm wide, cut {p} mm inward",
    )
    d.kinds.append("end_notches")


def side_hole(d: Composed, f: Face) -> None:
    """Отверстие сквозь боковые грани. С парой отверстий сверху не сочетаем: это bearing_block."""
    rng = d.rng
    need(f.is_box and f.thickness >= 8 and not any(k.startswith("pair") for k in d.kinds))
    size = step(rng, 3, min(f.thickness - 4, 20), 0.5)
    area = Area(0, 0, size, f.width)
    need(all(area.distance(b) >= GAP for b in f.taken))
    f.taken.append(area)
    name = d.new("side_hole_diameter", size)
    d.chain.append(f'.faces(">Y").workplane(origin=(0, 0, 0)).hole({name})')
    d.prims.append(Prim(-1, "cylinder", (size,), 0, 0, -f.width / 2, f.width / 2, "y"))
    s = fmt(size)
    d.feature(
        f"a {s} mm hole through the full width, entering at the center of the long side face",
        f"a horizontal {s} mm cross hole through the center, running along the width",
    )
    d.kinds.append("side_hole")


# ---------------------------------------------------------------- выступы


def boss(d: Composed, f: Face) -> None:
    rng = d.rng
    height = step(rng, 2, 30)
    if rng.random() < 0.3:
        a, b = step(rng, 8, f.length * 0.6), step(rng, 8, f.width * 0.6)
        need(f.place(Area(0, 0, a, b)))
        na, nb, nh = d.new("boss_length", a), d.new("boss_width", b), d.new("boss_height", height)
        d.chain.append(f"{TOP}.rect({na}, {nb}).extrude({nh})")
        d.prims.append(Prim(1, "box", (a, b), 0, 0, f.z1, f.z1 + height))
        options = [
            f"a centered rectangular block on top, {fmt(a)} x {fmt(b)} mm and {fmt(height)} mm tall",
            f"a raised rectangular pad in the center of the top face, {fmt(a)} mm along the length, "
            f"{fmt(b)} mm along the width, {fmt(height)} mm high",
        ]
        kind, limit = "rect_boss", min(a, b)
    else:
        size = step(rng, 8, min(f.length, f.width) * 0.7)
        need(f.place(Area(0, 0, size)))
        a, nh = d.new("boss_diameter", size), d.new("boss_height", height)
        d.chain.append(f"{TOP}.circle({a} / 2).extrude({nh})")
        d.prims.append(Prim(1, "cylinder", (size,), 0, 0, f.z1, f.z1 + height))
        options = [
            f"a central cylindrical boss on top, {fmt(size)} mm in diameter and {fmt(height)} mm tall",
            f"a round boss (diameter {fmt(size)} mm, height {fmt(height)} mm) centered on the top face",
        ]
        kind, limit = "round_boss", size
    if rng.random() < 0.6:
        bore = step(rng, 3, limit - 4)
        name = d.new("boss_bore", bore)
        if rng.random() < 0.6:
            call, bottom = f".hole({name})", f.z0
            tail = f", with a {fmt(bore)} mm bore through the boss and the {f.noun}"
        else:
            depth = step(rng, 2, height)
            call, bottom = f".hole({name}, {d.new('bore_depth', depth)})", f.z1 + height - depth
            tail = f", with a {fmt(bore)} mm blind hole {fmt(depth)} mm deep in its top"
            kind += "_blind"
        d.chain.append(TOP + call)
        d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, bottom, f.z1 + height))
        options = [o + tail for o in options]
        kind += "_bored"
    d.feature(*options)
    d.kinds.append(kind)


def posts(d: Composed, f: Face) -> None:
    rng = d.rng
    size, height = step(rng, 4, 12), step(rng, 3, 25)
    a, b = step(rng, 10, f.length - size - 4), step(rng, 10, f.width - size - 4)
    points = [(sx * a / 2, sy * b / 2) for sx in (-1, 1) for sy in (-1, 1)]
    need(f.place(*(Area(x, y, size) for x, y in points)))
    n, h = d.new("post_diameter", size), d.new("post_height", height)
    x, y = d.new("post_spacing_x", a), d.new("post_spacing_y", b)
    rect = f"{TOP}.rect({x}, {y}, forConstruction=True).vertices()"
    d.chain.append(f"{rect}.circle({n} / 2).extrude({h})")
    d.prims += [Prim(1, "cylinder", (size,), *p, f.z1, f.z1 + height) for p in points]
    where = f"in a centered {fmt(a)} x {fmt(b)} mm rectangular pattern"
    options = [
        f"four round standoffs on top {where}, {fmt(size)} mm in diameter and {fmt(height)} mm tall",
        f"four cylindrical posts {fmt(size)} mm diameter x {fmt(height)} mm high {where} on the top "
        "face",
    ]
    kind = "posts"
    if size >= 5 and rng.random() < 0.6:
        bore, depth = step(rng, 2, size - 2.5, 0.5), step(rng, 2, height)
        hole, deep = d.new("post_hole_diameter", bore), d.new("post_hole_depth", depth)
        d.chain.append(f"{rect}.hole({hole}, {deep})")
        top = f.z1 + height
        d.prims += [Prim(-1, "cylinder", (bore,), *p, top - depth, top) for p in points]
        options = [
            f"{o}, each with a {fmt(bore)} mm hole {fmt(depth)} mm deep in its top" for o in options
        ]
        kind += "_bored"
    d.feature(*options)
    d.kinds.append(kind)


FLAT = [
    center_hole,
    center_hole,
    rect_holes,
    rect_holes,
    bolt_circle,
    hole_row,
    hole_row,
    hole_grid,
    placed_hole,
    cutout,
    round_pocket,
    nut_trap,
    slots,
    end_notches,
    side_hole,
]
RAISED = [boss, boss, posts]  # не больше одного и последним: он меняет верхнюю грань


def add_features(d: Composed, f: Face, count: int, raised: bool = True) -> None:
    """Добавляет элементы, пока хватает места. Неудачная попытка следов не оставляет."""
    top = d.rng.random() < 0.35 and raised
    for index in range(count):
        pool = RAISED if top and index == count - 1 else FLAT
        for _ in range(40):
            keep = (dict(d.params), dict(d.screws), list(d.chain), list(d.prims), list(d.features))
            kinds, taken = list(d.kinds), list(f.taken)
            try:
                d.rng.choice(pool)(d, f)
                break
            except Misfit:
                d.params, d.screws, d.chain, d.prims, d.features = keep
                d.kinds, f.taken = kinds, taken
    d.chain.sort(key=lambda line: line.startswith('.faces(">Y")'))


# ---------------------------------------------------------------- основания

BASES: dict[str, Callable[[random.Random], Composed]] = {}


def base(function: Callable[[random.Random], Composed]) -> Callable[[random.Random], Composed]:
    BASES[function.__name__] = function
    return function


class _HardRandom(random.Random):
    """Генератор случайных чисел, который заодно несёт нужное число элементов."""

    features: tuple[int, int] = (1, 4)


def _count(rng: random.Random) -> int:
    if isinstance(rng, _HardRandom):
        return rng.randint(*rng.features)
    return rng.choices([1, 2, 3, 4], [2, 4, 3, 1])[0]


def _finish(d: Composed, f: Face) -> Composed:
    top = max([f.z1, *(p.end for p in d.prims if p.axis == "z")])
    d.bbox = (f.length, f.width, top - f.z0)
    return d


@base
def mix_plate(rng: random.Random) -> Composed:
    thick = rng.random() < 0.35
    nouns = ["block", "machined block"] if thick else ["plate", "mounting plate", "flat plate"]
    d = Composed("mix_plate", nouns, rng)
    length, width = step(rng, 25, 160), step(rng, 20, 110)
    length, width = max(length, width), min(length, width)
    t = step(rng, 10, 40) if thick else step(rng, 2, 12, 0.5)
    d.param(length=length, width=width, thickness=t)
    d.chain.append(".box(length, width, thickness)")
    d.sizes = dims(rng, length, width, t, "high" if thick else "thick")
    a, b, r, cut = length / 2, width / 2, 0, 0
    d.base_volume = length * width * t
    d.base_code = f'cq.Workplane("XY").box({length}, {width}, {t})'
    if rng.random() < 0.4:
        size = step(rng, 1, min(12, width // 4))
        if rng.random() < 0.7:
            r = size
            d.param(corner_radius=r)
            d.chain.append('.edges("|Z").fillet(corner_radius)')
            d.base_volume -= (4 - math.pi) * r**2 * t
            d.base_code += f'.edges("|Z").fillet({r})'
            s = fmt(r)
            d.feature(
                f"{s} mm corner radii", f"corners rounded to R{s}", f"{s} mm vertical fillets"
            )
        else:
            cut = size
            d.param(corner_chamfer=cut)
            d.chain.append('.edges("|Z").chamfer(corner_chamfer)')
            d.base_volume -= 2 * cut**2 * t
            d.base_code += f'.edges("|Z").chamfer({cut})'
            s = fmt(cut)
            d.feature(f"{s} mm chamfers on the four vertical edges", f"corners chamfered by {s} mm")

    def inside(x: float, y: float) -> bool:
        gx, gy = a - abs(x), b - abs(y)
        if gx < 0 or gy < 0:
            return False
        if r and gx < r and gy < r:
            return math.hypot(r - gx, r - gy) <= r
        return gx + gy >= cut

    f = Face(length, width, -t / 2, t / 2, inside, is_box=True, noun="block" if thick else "plate")
    add_features(d, f, _count(rng))
    return _finish(d, f)


@base
def mix_disc(rng: random.Random) -> Composed:
    d = Composed("mix_disc", ["disc", "round plate", "circular plate"], rng)
    size, t = step(rng, 25, 140), step(rng, 2, 25)
    d.param(outer_diameter=size, thickness=t)
    d.chain.append(".circle(outer_diameter / 2).extrude(thickness)")
    a, b = fmt(size), fmt(t)
    d.sizes = [f"{a} mm in diameter and {b} mm thick", f"{a} mm outer diameter, {b} mm thickness"]
    d.base_volume = math.pi / 4 * size**2 * t
    d.base_code = f'cq.Workplane("XY").circle({size / 2}).extrude({t})'
    f = Face(size, size, 0, t, lambda x, y: math.hypot(x, y) <= size / 2, noun="disc")
    add_features(d, f, _count(rng))
    # У круга нет длины и ширины.
    for options in d.features:
        options[:] = [
            o.replace("along the length", "along X").replace("along the width", "along Y")
            for o in options
        ]
    return _finish(d, f)


@base
def mix_hex(rng: random.Random) -> Composed:
    d = Composed("mix_hex", ["hexagonal plate", "hexagonal block"], rng)
    flats, t = step(rng, 20, 90), step(rng, 3, 25)
    d.param(across_flats=flats, thickness=t)
    d.chain.append(".polygon(6, across_flats, circumscribed=True).extrude(thickness)")
    a, b = fmt(flats), fmt(t)
    d.sizes = [
        f"{a} mm across flats and {b} mm thick, two corners on the Y axis",
        f"{a} mm across flats, {b} mm thickness, with corners pointing along Y",
    ]
    corner = flats / math.cos(math.pi / 6)
    d.base_volume = math.sqrt(3) / 2 * flats**2 * t
    d.base_code = f'cq.Workplane("XY").polyline({_hexagon(flats)!r}).close().extrude({t})'

    def inside(x: float, y: float) -> bool:
        x, y = abs(x), abs(y)
        return x <= flats / 2 and y * math.cos(math.pi / 6) + x / 2 <= flats / 2

    f = Face(flats, corner, 0, t, inside, noun="plate")
    add_features(d, f, _count(rng))
    for options in d.features:
        options[:] = [
            o.replace("along the length", "along X").replace("along the width", "along Y")
            for o in options
        ]
    return _finish(d, f)


@base
def mix_stadium(rng: random.Random) -> Composed:
    d = Composed("mix_stadium", ["obround plate", "plate with fully rounded ends"], rng)
    width = step(rng, 15, 60)
    length, t = step(rng, width + 10, 160), step(rng, 2, 15)
    d.param(length=length, width=width, thickness=t)
    d.chain.append(".slot2D(length, width).extrude(thickness)")
    d.sizes = [
        f"{fmt(length)} mm overall length, {fmt(width)} mm wide and {fmt(t)} mm thick",
        f"{fmt(length)} x {fmt(width)} x {fmt(t)} mm overall",
    ]
    d.base_volume = Prim(1, "slot", (length, width), 0, 0, 0, t).volume
    d.base_code = f'cq.Workplane("XY").slot2D({length}, {width}).extrude({t})'
    half = (length - width) / 2

    def inside(x: float, y: float) -> bool:
        return math.hypot(max(abs(x) - half, 0), y) <= width / 2

    f = Face(length, width, 0, t, inside)
    add_features(d, f, _count(rng))
    return _finish(d, f)


@base
def mix_corner_plate(rng: random.Random) -> Composed:
    """Плоская L-образная пластина с отверстиями на осях полок."""
    d = Composed("mix_corner_plate", ["flat L-shaped plate", "flat corner plate"], rng)
    a, b, w = step(rng, 40, 120), step(rng, 40, 120), step(rng, 12, 35)
    t = step(rng, 2, 10)
    d.param(leg_x=a, leg_y=b, leg_width=w, thickness=t)
    d.chain += [
        ".polyline([(0, 0), (leg_x, 0), (leg_x, leg_width), (leg_width, leg_width), "
        "(leg_width, leg_y), (0, leg_y)])",
        ".close().extrude(thickness)",
    ]
    d.sizes = [
        f"legs {fmt(a)} mm (along X) and {fmt(b)} mm (along Y) long measured on the outside, each "
        f"{fmt(w)} mm wide, {fmt(t)} mm thick",
        f"outer leg lengths {fmt(a)} mm in X and {fmt(b)} mm in Y, {fmt(w)} mm leg width, {fmt(t)} "
        "mm thickness",
    ]
    d.base_volume = (a * w + b * w - w * w) * t
    d.base_code = (
        f'cq.Workplane("XY").rect({a}, {w}, centered=False).extrude({t})'
        f'.union(cq.Workplane("XY").rect({w}, {b}, centered=False).extrude({t}))'
    )

    def inside(x: float, y: float) -> bool:
        return 0 <= x <= a and 0 <= y <= b and (x <= w or y <= w)

    f = Face(a, b, 0, t, inside)
    n = rng.choice([1, 2])
    size_name = None
    for axis, leg in (("x", a), ("y", b)):
        first = step(rng, w + 4, leg - 6)
        spots = [first]
        if n == 2:
            spots = [step(rng, w + 4, leg - 18), 0]
            spots[1] = step(rng, spots[0] + 10, leg - 6)
        points = [(s, w / 2) if axis == "x" else (w / 2, s) for s in spots]
        if size_name is None:
            screw = rng.choice(SCREWS)
            hole = CLEARANCE[screw]
            size_name = d.new("hole_diameter", hole)
            d.screws[size_name] = screw
        need(f.place(*(Area(x, y, hole) for x, y in points)))
        names = [d.new(f"hole_{axis}{i + 1}", s) for i, s in enumerate(spots)]
        xy = [f"({v}, leg_width / 2)" if axis == "x" else f"(leg_width / 2, {v})" for v in names]
        d.chain += [f"{TOP}.pushPoints([{', '.join(xy)}])", f".hole({size_name})"]
        d.prims += [Prim(-1, "cylinder", (hole,), x, y, 0, t) for x, y in points]
        far = " and ".join(fmt(s) for s in spots)
        d.feature(
            *holes(
                "one" if n == 1 else "two",
                screw,
                hole,
                f"on the centerline of the {axis.upper()} leg, {far} mm from the outer corner",
            )
        )
        d.kinds.append(f"leg_holes_{n}")
    return _finish(d, f)


@base
def mix_turned(rng: random.Random) -> Composed:
    """Соосные ступени: фланцы, втулки, ролики, валы."""
    d = Composed("mix_turned", ["turned part", "stepped cylindrical part", "round part"], rng)
    count = rng.choices([2, 3, 4], [4, 4, 2])[0]
    sizes: list[float] = []
    while len(sizes) < count:
        value = step(rng, 8, 90)
        if not sizes or abs(value - sizes[-1]) >= 3:
            sizes.append(value)
    if rng.random() < 0.4:
        sizes.sort(reverse=True)
        need(all(x - y >= 3 for x, y in pairwise(sizes)))
    lengths = [step(rng, 3, 40) for _ in sizes]
    z, listing = 0.0, []
    for i, (size, length) in enumerate(zip(sizes, lengths, strict=True), 1):
        d.param(**{f"diameter_{i}": size, f"length_{i}": length})
        plane = TOP if i > 1 else ""
        d.chain.append(f"{plane}.circle(diameter_{i} / 2).extrude(length_{i})")
        d.prims.append(Prim(1, "cylinder", (size,), 0, 0, z, z + length))
        listing.append((fmt(size), fmt(length)))
        z += length
        room = size - max([*sizes[1:2], 0]) if i == 1 else 0
        if i == 1 and room >= 22 and rng.random() < 0.7:
            bolts, circle = rng.choice([3, 4, 6, 8]), step(rng, sizes[1] + 9, size - 9)
            ring = Face(size, size, 0, length, lambda x, y, r=size / 2: math.hypot(x, y) <= r)
            ring.taken.append(Area(0, 0, sizes[1]))
            angles = [math.tau * k / bolts for k in range(bolts)]
            points = [(circle / 2 * math.cos(q), circle / 2 * math.sin(q)) for q in angles]
            call, phrases, _ = _drill(d, ring, points, "bolt_hole", plain_only=True)
            c, n = d.new("bolt_circle", circle), d.new("bolt_count", bolts)
            d.chain.append(f"{TOP}.polarArray({c} / 2, 0, 360, {n}){call}")
            where = f"through the first section, equally spaced on a {fmt(circle)} mm bolt circle"
            d.feature(*phrases(WORDS[bolts], where))
            d.kinds.append("bolt_circle")
    d.sizes = [
        "coaxial sections from bottom to top: "
        + ", ".join(f"{a} mm diameter x {b} mm long" for a, b in listing),
        "made of stacked cylinders, bottom to top: "
        + ", then ".join(f"diameter {a} mm, height {b} mm" for a, b in listing),
    ]
    d.kinds.append(f"sections_{count}")
    limit = min(sizes)
    if rng.random() < 0.75 and limit >= 9:
        bore = step(rng, 3, limit - 4)
        name = d.new("bore", bore)
        if rng.random() < 0.65:
            d.chain.append(f"{TOP}.hole({name})")
            d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, 0, z))
            d.feature(
                f"a {fmt(bore)} mm through bore along the axis",
                f"a central {fmt(bore)} mm hole through the whole length",
            )
            d.kinds.append("bore")
        else:
            depth = step(rng, 3, z - 3)
            d.chain.append(f"{TOP}.hole({name}, {d.new('bore_depth', depth)})")
            d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, z - depth, z))
            d.feature(
                f"a {fmt(bore)} mm blind hole in the top end, {fmt(depth)} mm deep",
                f"a central hole from the top, {fmt(bore)} mm in diameter and {fmt(depth)} mm deep",
            )
            d.kinds.append("bore_blind")
    d.base_code = 'cq.Workplane("XY")'
    d.bbox = (max(sizes), max(sizes), z)
    return d


@base
def mix_cone(rng: random.Random) -> Composed:
    d = Composed("mix_cone", ["truncated cone", "conical spacer", "tapered round part"], rng)
    low, high, h = step(rng, 15, 80), step(rng, 10, 80), step(rng, 8, 60)
    need(abs(low - high) >= 4)
    d.param(bottom_diameter=low, top_diameter=high, height=h)
    d.chain += [
        ".circle(bottom_diameter / 2)",
        ".workplane(offset=height).circle(top_diameter / 2).loft()",
    ]
    d.sizes = [
        f"{fmt(low)} mm diameter at the bottom, {fmt(high)} mm at the top, {fmt(h)} mm high",
        f"tapering from {fmt(low)} mm diameter at the base to {fmt(high)} mm at the top over "
        f"{fmt(h)} mm",
    ]
    d.prims.append(Prim(1, "cone", (low, high), 0, 0, 0, h))
    d.base_code = 'cq.Workplane("XY")'
    small = min(low, high)
    if rng.random() < 0.8:
        bore = step(rng, 3, small - 4)
        name = d.new("bore", bore)
        if rng.random() < 0.7:
            d.chain.append(f"{TOP}.hole({name})")
            d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, 0, h))
            b = fmt(bore)
            d.feature(f"a {b} mm through hole along the axis", f"a central {b} mm through bore")
            d.kinds.append("bore")
        else:
            depth = step(rng, 3, h - 3)
            d.chain.append(f"{TOP}.hole({name}, {d.new('bore_depth', depth)})")
            d.prims.append(Prim(-1, "cylinder", (bore,), 0, 0, h - depth, h))
            d.feature(f"a {fmt(bore)} mm hole in the top face, {fmt(depth)} mm deep, on the axis")
            d.kinds.append("bore_blind")
    d.bbox = (max(low, high), max(low, high), h)
    return d


def _leg_pattern(d: Composed, part: str, leg: float, width: float, t: float) -> None:
    """Отверстия в полке уголка. part: base (полка внизу) или wall (стенка)."""
    rng, on_base = d.rng, part == "base"
    kind = rng.choice(["one", "pair", "square", "slot", "none"])
    if kind == "none":
        return
    leg_name = "base" if on_base else "vertical leg"
    origin = "(base_x, 0, 0)" if on_base else "(0, 0, wall_z)"
    face = ">Z" if on_base else ">X"
    side = 0.0
    if kind == "slot":
        w = step(rng, 3, 8, 0.5)
        size = step(rng, w + 4, width - 6)
    else:
        screw = rng.choice(SCREWS)
        w = CLEARANCE[screw]
        size = step(rng, w + 3, width - w - 4) if kind != "one" else 0
    side = size / 2 if kind == "square" else 0
    middle = step(rng, math.ceil(t + side + w / 2 + 1.5), leg - side - w / 2 - 1.5)
    where_name = d.new("base_x" if on_base else "wall_z", middle)
    work = f'{part} = {part}.faces("{face}").workplane(origin={origin})'
    far = f"{fmt(middle)} mm from the outer corner"
    # На основании ширина идёт вдоль локальной оси Y, на стенке вдоль локальной X.
    axis = "z" if on_base else "x"

    def spot(u: float, v: float) -> tuple[float, float]:
        """u вдоль полки, v поперёк ширины."""
        return (middle + u, v) if on_base else (v, middle + u)

    if kind == "slot":
        a, b = d.new(f"{part}_slot_length", size), d.new(f"{part}_slot_width", w)
        angle = ", 90" if on_base else ""
        d.setup.append(f"{work}.slot2D({a}, {b}{angle}).cutThruAll()")
        shape = (w, size) if on_base else (size, w)
        d.prims.append(Prim(-1, "slot", shape, *spot(0, 0), 0, t, axis))
        d.feature(
            f"a through slot with rounded ends in the {leg_name}, running across the width, "
            f"{fmt(size)} mm overall length and {fmt(w)} mm wide, centered {far}",
        )
    else:
        hole = d.new(f"{part}_hole_diameter", w)
        d.screws[hole] = screw
        if kind == "one":
            points, pattern, count = [(0.0, 0.0)], "", "one"
            where = f"in the {leg_name}, centered on the width, {far}"
        elif kind == "pair":
            s = d.new(f"{part}_hole_spacing", size)
            points, count = [(0.0, -size / 2), (0.0, size / 2)], "two"
            ends = f"(0, -{s} / 2), (0, {s} / 2)" if on_base else f"(-{s} / 2, 0), ({s} / 2, 0)"
            pattern = f".pushPoints([{ends}])"
            where = f"in the {leg_name}, {fmt(size)} mm apart across the width, {far}"
        else:
            s = d.new(f"{part}_hole_square", size)
            half = size / 2
            points, count = [(i * half, j * half) for i in (-1, 1) for j in (-1, 1)], "four"
            pattern = f".rect({s}, {s}, forConstruction=True).vertices()"
            where = (
                f"in the {leg_name} on a {fmt(size)} mm square, centered on the width, the center of "
                f"the square {far}"
            )
        d.setup.append(f"{work}{pattern}.hole({hole})")
        d.prims += [Prim(-1, "cylinder", (w,), *spot(*p), 0, t, axis) for p in points]
        d.feature(*holes(count, screw, w, where))
    d.setup[-1] = d.setup[-1].replace("base_x", where_name if on_base else "base_x")
    d.kinds.append(f"{part}_{kind}")


@base
def mix_angle(rng: random.Random) -> Composed:
    d = Composed("mix_angle", ["L-bracket", "right-angle bracket", "angle bracket"], rng)
    t, w = step(rng, 2, 8), step(rng, 15, 70)
    a, h = step(rng, 25, 90), step(rng, 25, 90)
    d.param(base_length=a, height=h, width=w, thickness=t)
    d.setup += [
        'base = cq.Workplane("XY").box(base_length, width, thickness, centered=(False, True, False))',
        'wall = cq.Workplane("XY").box(thickness, width, height, centered=(False, True, False))',
    ]
    d.sizes = [
        f"base leg {fmt(a)} mm long, vertical leg {fmt(h)} mm high (both measured on the outside), "
        f"{fmt(w)} mm wide, {fmt(t)} mm thick",
        f"{fmt(a)} mm base length, {fmt(h)} mm overall height, {fmt(w)} mm width, {fmt(t)} mm "
        "material thickness",
    ]
    d.base_volume = (a + h - t) * w * t
    d.base_code = (
        f'cq.Workplane("XZ").polyline([(0, 0), ({a}, 0), ({a}, {t}), ({t}, {t}), ({t}, {h}), '
        f"(0, {h})]).close().extrude({w / 2}, both=True)"
    )
    _leg_pattern(d, "base", a, w, t)
    _leg_pattern(d, "wall", h, w, t)
    need(bool(d.kinds))
    d.start, d.chain = "base", [".union(wall)"]
    d.bbox = (a, w, h)
    return d


@base
def mix_channel(rng: random.Random) -> Composed:
    d = Composed("mix_channel", ["U-channel", "U-shaped bracket", "channel section"], rng)
    t, a, w, h = step(rng, 2, 6), step(rng, 20, 120), step(rng, 25, 80), step(rng, 15, 60)
    d.param(length=a, width=w, height=h, thickness=t)
    d.setup = [
        "inner = (",
        '    cq.Workplane("XY")',
        "    .box(length, width - 2 * thickness, height, centered=(True, True, False))",
        "    .translate((0, 0, thickness))",
        ")",
    ]
    d.chain = [".box(length, width, height, centered=(True, True, False))", ".cut(inner)"]
    d.sizes = [
        f"{fmt(a)} mm long, {fmt(w)} mm outer width, {fmt(h)} mm high, {fmt(t)} mm wall thickness",
        f"outer size {fmt(a)} x {fmt(w)} x {fmt(h)} mm (length x width x height) with {fmt(t)} mm "
        "walls and base",
    ]
    d.base_volume = a * (w * h - (w - 2 * t) * (h - t))
    d.base_code = (
        f'cq.Workplane("XY").box({a}, {w}, {t}, centered=(True, True, False))'
        f'.union(cq.Workplane("XY").box({a}, {t}, {h}, centered=(True, False, False))'
        f".translate((0, {-w / 2}, 0)))"
        f'.union(cq.Workplane("XY").box({a}, {t}, {h}, centered=(True, False, False))'
        f".translate((0, {w / 2 - t}, 0)))"
    )
    half = w / 2 - t
    f = Face(a, w - 2 * t, 0, t, lambda x, y: abs(x) <= a / 2 and abs(y) <= half)
    if rng.random() < 0.75:
        screw = rng.choice(SCREWS)
        hole = CLEARANCE[screw]
        name = d.new("base_hole_diameter", hole)
        d.screws[name] = screw
        kind = rng.choice(["one", "two", "four"])
        x = step(rng, 10, a - 10) if kind != "one" else 0
        y = step(rng, 8, w - 2 * t - 8) if kind == "four" else 0
        points = sorted({(i * x / 2, j * y / 2) for i in (-1, 1) for j in (-1, 1)})
        need(f.place(*(Area(*p, hole) for p in points)))
        if kind == "one":
            pattern, where = "", "in the center of the base"
        elif kind == "two":
            s = d.new("base_hole_spacing", x)
            pattern = f".pushPoints([(-{s} / 2, 0), ({s} / 2, 0)])"
            where = f"in the base, {fmt(x)} mm apart on the lengthwise centerline"
        else:
            s, q = d.new("base_pattern_length", x), d.new("base_pattern_width", y)
            pattern = f".rect({s}, {q}, forConstruction=True).vertices()"
            where = f"in the base in a centered {fmt(x)} x {fmt(y)} mm rectangular pattern"
        d.chain += [f'.faces("<Z").workplane(){pattern}', f".hole({name}, thickness)"]
        d.prims += [Prim(-1, "cylinder", (hole,), *p, 0, t) for p in points]
        d.feature(*holes(kind, screw, hole, where))
        d.kinds.append(f"base_{kind}")
    if rng.random() < 0.7 or not d.kinds:
        size = step(rng, 3, min(h - t - 4, a - 4, 20), 0.5)
        z = step(rng, math.ceil(t + size / 2 + 1.5), h - size / 2 - 1.5)
        x = step(rng, size + 3, a - size - 4) if rng.random() < 0.4 else 0
        n, zn = d.new("wall_hole_diameter", size), d.new("wall_hole_z", z)
        pattern, count = "", "a"
        where = f"through both side walls at mid-length, {fmt(z)} mm above the bottom"
        if x:
            s = d.new("wall_hole_spacing", x)
            pattern, count = f".pushPoints([(-{s} / 2, 0), ({s} / 2, 0)])", "two"
            where = (
                f"through both side walls, {fmt(x)} mm apart along the length, {fmt(z)} mm above the "
                "bottom"
            )
        d.chain += [f'.faces(">Y").workplane(origin=(0, 0, {zn})){pattern}', f".hole({n})"]
        for sx in (-x / 2, x / 2) if x else (0,):
            d.prims += [
                Prim(-1, "cylinder", (size,), sx, z, -w / 2, -w / 2 + t, "y"),
                Prim(-1, "cylinder", (size,), sx, z, w / 2 - t, w / 2, "y"),
            ]
        noun = "holes" if x else "hole"
        d.feature(f"{count} {fmt(size)} mm {noun} {where}")
        d.kinds.append("wall_two" if x else "wall_one")
    d.bbox = (a, w, h)
    return d


@base
def mix_box(rng: random.Random) -> Composed:
    d = Composed("mix_box", ["open-top box", "enclosure without a lid", "tray"], rng)
    a, b = step(rng, 35, 140), step(rng, 30, 100)
    a, b = max(a, b), min(a, b)
    h, wall = step(rng, 12, 60), step(rng, 1.5, 4, 0.5)
    d.param(length=a, width=b, height=h, wall=wall)
    d.chain.append(".box(length, width, height)")
    d.sizes = [
        f"{fmt(a)} x {fmt(b)} x {fmt(h)} mm outside, {fmt(wall)} mm walls and floor",
        f"outer dimensions {fmt(a)} mm by {fmt(b)} mm by {fmt(h)} mm high, wall and floor thickness "
        f"{fmt(wall)} mm",
    ]
    d.base_volume = a * b * h - (a - 2 * wall) * (b - 2 * wall) * (h - wall)
    d.base_code = (
        f'cq.Workplane("XY").box({a}, {b}, {h}).cut(cq.Workplane("XY")'
        f".box({a - 2 * wall}, {b - 2 * wall}, {h}).translate((0, 0, {wall})))"
    )
    d.chain.append('.faces(">Z").shell(-wall)')
    low = -h / 2
    ax, by = a / 2 - wall, b / 2 - wall
    f = Face(a, b, low, low + wall, lambda x, y: abs(x) <= ax and abs(y) <= by)
    if rng.random() < 0.7:
        screw = rng.choice(SCREWS)
        hole = CLEARANCE[screw]
        x, y = step(rng, 12, a - 2 * wall - 10), step(rng, 10, b - 2 * wall - 10)
        points = [(i * x / 2, j * y / 2) for i in (-1, 1) for j in (-1, 1)]
        need(f.place(*(Area(*p, hole) for p in points)))
        name = d.new("floor_hole_diameter", hole)
        d.screws[name] = screw
        s, q = d.new("floor_pattern_length", x), d.new("floor_pattern_width", y)
        d.chain += [
            f'.faces("<Z").workplane().rect({s}, {q}, forConstruction=True)',
            f".vertices().hole({name}, wall)",
        ]
        d.prims += [Prim(-1, "cylinder", (hole,), *p, low, low + wall) for p in points]
        where = f"in the floor in a centered {fmt(x)} x {fmt(y)} mm rectangular pattern"
        d.feature(*holes("four", screw, hole, where))
        d.kinds.append("floor_holes")
    if rng.random() < 0.6 or not d.kinds:
        room = min(b - 2 * wall - 6, h - 2 * wall - 6)
        if rng.random() < 0.5:
            size = step(rng, 3, min(room, 20), 0.5)
            n = d.new("side_hole_diameter", size)
            d.chain.append(f'.faces(">X").workplane(origin=(0, 0, 0)).hole({n}, wall)')
            d.prims.append(Prim(-1, "cylinder", (size,), 0, 0, a / 2 - wall, a / 2, "x"))
            d.feature(f"a {fmt(size)} mm hole through the middle of one short side wall")
            d.kinds.append("side_opening_round")
        else:
            u, v = step(rng, 5, b - 2 * wall - 6), step(rng, 3, h - 2 * wall - 6)
            nu, nv = d.new("opening_width", u), d.new("opening_height", v)
            d.chain.append(
                f'.faces(">X").workplane(origin=(0, 0, 0)).rect({nu}, {nv}).cutBlind(-wall)'
            )
            d.prims.append(Prim(-1, "box", (u, v), 0, 0, a / 2 - wall, a / 2, "x"))
            d.feature(
                f"a rectangular opening {fmt(u)} mm wide and {fmt(v)} mm high through the middle of "
                "one short side wall"
            )
            d.kinds.append("side_opening_rect")
    d.bbox = (a, b, h)
    return d


def compose(name: str, seed: str, features: tuple[int, int] | None = None) -> Composed:
    """Деталь с основанием name. Если размеры не сошлись, пробует снова.

    features: сколько элементов, от и до. Без него обычные 1–4.
    """
    rng = random.Random(seed)
    if features:
        rng = _HardRandom(seed)
        rng.features = features
    least = features[0] if features else 1
    while True:
        try:
            draft = BASES[name](rng)
        except Misfit:
            continue
        if len(draft.kinds) >= least:
            return draft
