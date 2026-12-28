"""Таблицы результатов из summary.json.

`python -m cadforge.eval.table --set val` печатает таблицу набора, `--readme` обновляет сводную
таблицу в README.md и README.ru.md (configs/results_en.yaml, results.yaml) и подробные в
docs/results.md.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import fmean

import yaml

from cadforge.eval.run import ROOT

_HEADER = (
    "| Модель | Точно, % | Валидно, % | Исполнилось, % | IoU | IoU с поворотом "
    "| Chamfer* | Ошибка габаритов*, мм |\n|---|---|---|---|---|---|---|---|"
)

_READMES = {"README.md": "results_en.yaml", "README.ru.md": "results.yaml"}
_TEXT = {
    "model": "Модель",
    "reward": "Награда",
    "overview_note": "Точные детали, %. В скобках 95 % доверительный интервал. "
    "Деталей в наборах: {sizes}.",
    "and": " и ",
    "mean": "среднее",
    "repeats_note": "Точные детали, %. Через «и» показаны запуски с разным seed.",
}


def _percent(metrics: dict, key: str) -> str:
    low, high = metrics["ci95"][key]
    return f"{100 * metrics[key]:.1f} [{100 * low:.0f}–{100 * high:.0f}]"


def _optional(value: float | None, digits: int) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_table(summaries: list[dict]) -> str:
    """Markdown-таблица, лучшая модель внизу."""
    if len({s["data_sha256"] for s in summaries}) > 1:
        raise ValueError("прогоны сделаны на разных данных, сравнивать их нельзя")
    lines = [_HEADER]
    for summary in sorted(summaries, key=lambda s: s["metrics"]["exact_rate"]):
        m = summary["metrics"]
        low, high = m["ci95"]["mean_iou_aligned"]
        lines.append(
            f"| {summary['name']} | {_percent(m, 'exact_rate')} | {_percent(m, 'valid_rate')} "
            f"| {100 * m['execution_rate']:.1f} | {m['mean_iou']:.3f} "
            f"| {m['mean_iou_aligned']:.3f} [{low:.2f}–{high:.2f}] "
            f"| {_optional(m['median_chamfer'], 4)} "
            f"| {_optional(m['median_max_bbox_error_mm'], 2)} |"
        )
    n = summaries[0]["metrics"]["n"]
    lines.append(
        f"\nДеталей: {n}. В скобках 95 % доверительный интервал. Неудачи входят в IoU как 0. "
        "\\* медиана только по валидным деталям."
    )
    return "\n".join(lines)


def update_readme(text: str, set_name: str, table: str) -> str:
    """Заменяет таблицу между метками, чтобы цифры не переносились руками."""
    start, end = f"<!-- results:{set_name} -->", f"<!-- /results:{set_name} -->"
    if start not in text or end not in text:
        raise ValueError(f"в README нет меток {start}")
    head, rest = text.split(start, 1)
    return f"{head}{start}\n{table}\n{end}{rest.split(end, 1)[1]}"


def load_summaries(root: Path, set_name: str) -> list[dict]:
    paths = sorted((root / set_name).glob("*/summary.json"))
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    return [s for s in summaries if s["config"]["backend"] != "oracle"]


def render_overview(root: Path, spec: dict) -> str:
    """Доля точных деталей: модели по строкам, наборы по столбцам. Нет прогона: прочерк."""
    sets, models, text = spec["sets"], spec["models"], spec.get("text", _TEXT)
    results = {name: {s["name"]: s for s in load_summaries(root, name)} for name in sets}
    lines = [
        f"| {text['model']} | " + " | ".join(sets.values()) + " |",
        "|---|" + "---|" * len(sets),
    ]
    for model, title in models.items():
        found = [results[name].get(model) for name in sets]
        if any(found):
            cells = [_percent(s["metrics"], "exact_rate") if s else "—" for s in found]
            lines.append(f"| {title} (`{model}`) | " + " | ".join(cells) + " |")
    sizes = [str(next(iter(results[name].values()))["metrics"]["n"]) for name in sets]
    lines.append("\n" + text["overview_note"].format(sizes=", ".join(sizes)))
    return "\n".join(lines)


def render_repeats(root: Path, spec: dict) -> str:
    """Доля точных деталей в запусках с разным seed: видно, велик ли разброс рядом с разницей."""
    sets, text = spec["sets"], spec.get("text", _TEXT)
    results = {name: {s["name"]: s for s in load_summaries(root, name)} for name in sets}
    lines = [
        f"| {text['reward']} | " + " | ".join(sets.values()) + " |",
        "|---|" + "---|" * len(sets),
    ]
    for title, runs in spec["runs"].items():
        cells = []
        for name in sets:
            values = [100 * results[name][run]["metrics"]["exact_rate"] for run in runs]
            listed = text["and"].join(f"{v:.1f}" for v in values)
            mean = f", {text['mean']} {fmean(values):.1f}" if len(values) > 1 else ""
            cells.append(listed + mean)
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines.append("\n" + text["repeats_note"])
    return "\n".join(lines)


def update_docs(root: Path) -> None:
    for name, config in _READMES.items():
        spec = yaml.safe_load((ROOT / "configs" / config).read_text(encoding="utf-8"))
        rewards = spec["rewards"] | {"text": spec.get("text", _TEXT)}
        text = (ROOT / name).read_text(encoding="utf-8")
        text = update_readme(text, "overview", render_overview(root, spec))
        text = update_readme(text, "rewards", render_repeats(root, rewards))
        (ROOT / name).write_text(text, encoding="utf-8")
    details = ROOT / "docs" / "results.md"
    text = details.read_text(encoding="utf-8")
    for name in re.findall(r"<!-- results:(\w+) -->", text):
        text = update_readme(text, name, render_table(load_summaries(root, name)))
    details.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="set_name", default="val")
    parser.add_argument("--root", type=Path, default=ROOT / "outputs" / "eval")
    parser.add_argument("--readme", action="store_true", help="обновить README и docs/results.md")
    args = parser.parse_args()
    if args.readme:
        update_docs(args.root)
        return
    summaries = load_summaries(args.root, args.set_name)
    if not summaries:
        raise SystemExit(f"нет прогонов для {args.set_name}")
    print(render_table(summaries))


if __name__ == "__main__":
    main()
