"""Заготовка детали: параметры, код CadQuery и фразы для описания."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

# Проходные отверстия под метрические винты, средний ряд ISO 273.
CLEARANCE = {"M2.5": 2.9, "M3": 3.4, "M4": 4.5, "M5": 5.5, "M6": 6.6, "M8": 9.0}

_VERBS = ("Create", "Design", "Model", "Make", "Generate")
_STYLES = ("spec", "sentence", "request", "steps")


def fmt(value: float) -> str:
    """40.0 -> '40', 4.50 -> '4.5'."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def article(noun: str) -> str:
    return "an" if noun[0].lower() in "aeio" or noun.startswith("L-") else "a"


def _capitalize(text: str) -> str:
    return text[0].upper() + text[1:]


@dataclass
class Draft:
    """Собирается функцией семейства.

    Размеры в коде — именованные переменные, а арифметику делает сам код. Модели остаётся
    перенести числа из текста, а не считать координаты в уме.
    """

    family: str
    nouns: list[str]
    rng: random.Random
    params: dict[str, float] = field(default_factory=dict)
    setup: list[str] = field(default_factory=list)
    start: str = 'cq.Workplane("XY")'
    chain: list[str] = field(default_factory=list)
    sizes: list[str] = field(default_factory=list)
    features: list[list[str]] = field(default_factory=list)
    bbox: tuple[float, float, float] = (0, 0, 0)
    screws: dict[str, str] = field(default_factory=dict)

    def param(self, **values: float) -> None:
        self.params.update(values)

    def screw(self, param: str, names: tuple[str, ...]) -> tuple[str, float]:
        """Выбирает винт, создаёт параметр с диаметром отверстия."""
        name = self.rng.choice(names)
        self.screws[param] = name
        self.params[param] = CLEARANCE[name]
        return name, CLEARANCE[name]

    def feature(self, *phrases: str) -> None:
        """Элемент детали: несколько равнозначных именных групп."""
        self.features.append(list(phrases))

    def code(self) -> str:
        lines = ["import cadquery as cq", ""]
        lines += [f"{name} = {fmt(value)}" for name, value in self.params.items()]
        lines += ["", *self.setup]
        if self.setup:
            lines.append("")
        lines += ["result = (", f"    {self.start}", *(f"    {step}" for step in self.chain), ")"]
        return "\n".join(lines) + "\n"

    def prompts(self, count: int) -> list[tuple[str, str]]:
        """Описания в разных стилях: пары (стиль, текст)."""
        result: dict[str, str] = {}
        for style in self.rng.sample(_STYLES, count):
            # У детали без дополнительных элементов стили могут совпасть дословно.
            while (text := self._describe(style)) in result.values():
                pass
            result[style] = text
        return list(result.items())

    def _describe(self, style: str) -> str:
        rng = self.rng
        noun, size, verb = rng.choice(self.nouns), rng.choice(self.sizes), rng.choice(_VERBS)
        items = [rng.choice(options) for options in self.features]
        named = f"{article(noun)} {noun}"
        if style == "spec":
            return ". ".join(_capitalize(part) for part in [f"{noun}, {size}", *items]) + "."
        if style == "steps":
            return f"{verb} {named}, {size}." + "".join(f" Add {item}." for item in items)
        opening = f"{verb} {named}" if style == "request" else _capitalize(named)
        if not items:
            return f"{opening}, {size}."
        listing = items[0] if len(items) == 1 else "; ".join(items[:-1]) + "; and " + items[-1]
        return f"{opening}, {size}, with {listing}."


def dims(rng: random.Random, length: float, width: float, height: float, last: str) -> list[str]:
    """Габариты в разных записях. last — как назвать третий размер: thick или high."""
    a, b, c = fmt(length), fmt(width), fmt(height)
    return [
        f"{a} x {b} x {c} mm",
        f"{a}x{b}x{c} mm",
        f"{a}×{b}×{c} mm",
        f"{a} mm long, {b} mm wide and {c} mm {last}",
        f"{a} mm by {b} mm, {c} mm {last}",
    ]


def holes(count: str, screw: str, diameter: float, where: str) -> list[str]:
    """Проходные отверстия под винт."""
    plural = "hole" if count in ("one", "a", "a central") else "holes"
    d = fmt(diameter)
    return [
        f"{count} {screw} clearance {plural} {where}",
        f"{count} {screw} clearance {plural} ({d} mm) {where}",
        f"{count} {d} mm diameter through {plural} {where}",
    ]
