"""Пересчёт «точно» по сохранённым результатам: `python -m cadforge.eval.rescore`.

Нужен, если меняется определение точной детали: сравнения с эталоном уже лежат в results.jsonl,
заново запускать модели не надо. Повторный запуск ничего не меняет.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cadforge.eval.run import ROOT
from cadforge.metrics.summary import exact_metrics, is_exact
from cadforge.metrics.types import Comparison


def rescore(folder: Path) -> tuple[float, float]:
    """Возвращает долю точных до и после."""
    results, summary_path = folder / "results.jsonl", folder / "summary.json"
    records = [json.loads(x) for x in results.read_text(encoding="utf-8").splitlines()]
    for record in records:
        comparison = record["comparison"]
        record["exact"] = comparison is not None and is_exact(Comparison(**comparison))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    if metrics["n"] != len(records):
        raise ValueError(f"{folder}: в сводке {metrics['n']} деталей, в результатах {len(records)}")
    before = metrics["exact_rate"]
    metrics["exact_rate"], metrics["ci95"]["exact_rate"] = exact_metrics(
        [r["exact"] for r in records]
    )
    lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    results.write_text("".join(lines), encoding="utf-8")
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    summary_path.write_text(text, encoding="utf-8")
    return before, metrics["exact_rate"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs" / "eval")
    for path in sorted(parser.parse_args().root.glob("*/*/summary.json")):
        before, after = rescore(path.parent)
        mark = "" if before == after else "  <- изменилось"
        print(f"{path.parent.parent.name}/{path.parent.name}: {before:.3f} -> {after:.3f}{mark}")


if __name__ == "__main__":
    main()
