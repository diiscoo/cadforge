"""Таблица результатов из summary.json: `python -m cadforge.eval.table --set val`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cadforge.eval.run import ROOT

_HEADER = (
    "| Модель | Точно, % | Валидно, % | Исполнилось, % | IoU | IoU с поворотом "
    "| Chamfer* | Ошибка габаритов*, мм |\n|---|---|---|---|---|---|---|---|"
)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="set_name", default="val")
    parser.add_argument("--root", type=Path, default=ROOT / "outputs" / "eval")
    parser.add_argument("--readme", action="store_true", help="вставить таблицу в README.md")
    args = parser.parse_args()
    paths = sorted((args.root / args.set_name).glob("*/summary.json"))
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    summaries = [s for s in summaries if s["config"]["backend"] != "oracle"]
    if not summaries:
        raise SystemExit(f"нет прогонов для {args.set_name}")
    table = render_table(summaries)
    print(table)
    if args.readme:
        path = ROOT / "README.md"
        text = path.read_text(encoding="utf-8")
        path.write_text(update_readme(text, args.set_name, table), encoding="utf-8")


if __name__ == "__main__":
    main()
