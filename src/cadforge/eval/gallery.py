"""Галерея: эталон рядом с результатом модели."""

from __future__ import annotations

import html
import random
from pathlib import Path

from cadforge.eval.render import render_stl
from cadforge.eval.sets import EvalItem
from cadforge.executor import Evaluation, ExecutionResult
from cadforge.metrics.summary import is_exact

_PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 1100px; margin: 24px auto;
  padding: 0 16px; color: #1c1c1c; background: #fff; }}
article {{ border-top: 1px solid #ddd; padding: 16px 0; }}
.pair {{ display: grid; grid-template-columns: 240px 240px 1fr; gap: 16px; }}
figure {{ margin: 0; }} img {{ width: 100%; }} figcaption {{ color: #666; font-size: 13px; }}
.none {{ display: grid; place-items: center; height: 240px; background: #f6f6f6; color: #a12; }}
.exact {{ color: #17723a; }} .bad {{ color: #a12; }}
pre {{ background: #f6f6f6; padding: 10px; font-size: 12px; overflow-x: auto; }}
@media (max-width: 800px) {{ .pair {{ grid-template-columns: 1fr 1fr; }} }}
</style><h1>{title}</h1><p>{note}</p>{cards}</html>"""

_CARD = """<article><h2>{id}</h2><p>{prompt}</p><div class="pair">
<figure><img src="{reference}" alt="эталон" loading="lazy"><figcaption>Эталон</figcaption></figure>
<figure>{candidate}<figcaption>Модель</figcaption></figure>
<div><p class="{css}">{verdict}</p>
<details><summary>Код модели</summary><pre>{code}</pre></details></div></div></article>"""


def _verdict(evaluation: Evaluation) -> tuple[str, str]:
    execution, comparison = evaluation.execution, evaluation.comparison
    if comparison is None:
        return "bad", f"{execution.status}: {execution.error or evaluation.comparison_error}"
    text = (
        f"IoU {comparison.iou_aligned:.3f}, Chamfer {comparison.chamfer:.4f}, "
        f"ошибка габаритов {comparison.max_bbox_error_mm:.2f} мм"
    )
    return ("exact", f"Точно. {text}") if is_exact(comparison) else ("", text)


def write_gallery(
    out_dir: Path,
    title: str,
    items: list[EvalItem],
    codes: list[str],
    evaluations: list[Evaluation],
    references: list[ExecutionResult],
    *,
    size: int,
    seed: int,
) -> None:
    """Случайная, а не отобранная вручную выборка деталей."""
    chosen = sorted(random.Random(seed).sample(range(len(items)), min(size, len(items))))
    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    cards = []
    for i in chosen:
        item, evaluation = items[i], evaluations[i]
        render_stl(references[i].stl_path, images / f"{item.id}_ref.png")
        candidate = '<div class="none">нет детали</div>'
        if evaluation.execution.stl_path:
            render_stl(evaluation.execution.stl_path, images / f"{item.id}.png")
            candidate = f'<img src="images/{item.id}.png" alt="результат модели" loading="lazy">'
        css, verdict = _verdict(evaluation)
        cards.append(
            _CARD.format(
                id=item.id,
                prompt=html.escape(item.prompt),
                reference=f"images/{item.id}_ref.png",
                candidate=candidate,
                css=css,
                verdict=html.escape(verdict),
                code=html.escape(codes[i]),
            )
        )
    note = f"Случайные {len(chosen)} из {len(items)} деталей, seed {seed}."
    page = _PAGE.format(title=html.escape(title), note=note, cards="".join(cards))
    (out_dir / "gallery.html").write_text(page, encoding="utf-8")
