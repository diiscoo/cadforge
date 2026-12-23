"""Страница для проверки тестового набора: `uv run python scripts/review_testset.py`.

Строит все детали и пишет outputs/testset_review/: index.html, рендеры и STEP для Fusion 360.
"""

import html
from collections import Counter
from pathlib import Path

from cadforge.data.testset import load_testset
from cadforge.eval.render import render_stl
from cadforge.executor import CadExecutor

OUT = Path(__file__).resolve().parents[1] / "outputs" / "testset_review"
VIEWS = {"top": (1.0, -1.4, 1.0), "bottom": (-1.0, -1.4, -1.0)}

PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CADForge: проверка тестового набора</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; margin: 24px auto; max-width: 1100px;
  padding: 0 16px; color: #1c1c1c; background: #fff; }}
article {{ display: grid; grid-template-columns: 440px 1fr; gap: 20px; padding: 20px 0;
  border-top: 1px solid #ddd; }}
.views {{ display: flex; }} .views img {{ width: 220px; height: 220px; }}
h2 {{ margin: 0 0 6px; font-size: 17px; }} p {{ margin: 0 0 8px; }}
.en {{ color: #666; font-size: 13px; }} .draft {{ color: #a15c00; }} .approved {{ color: #17723a; }}
pre {{ overflow-x: auto; background: #f6f6f6; padding: 10px; font-size: 12px; }}
@media (max-width: 800px) {{ article {{ grid-template-columns: 1fr; }} }}
</style>
<h1>Тестовый набор: {total} деталей</h1>
<p>Проверено: {approved} из {total}. Правки вносятся в <code>data/testset/parts.yaml</code>.
Слева вид сверху-спереди и снизу-спереди.</p>
{cards}</html>"""

CARD = """<article id="{id}"><div class="views"><img src="{id}_top.png" alt="вид сверху"
loading="lazy">
<img src="{id}_bottom.png" alt="вид снизу" loading="lazy"></div><div>
<h2>{id} <small class="{status}">{status}</small></h2><p>{ru}</p><p class="en">{en}</p>
<p>Габариты {bbox} мм, объём {volume} мм³. <a href="{id}.step" download>Скачать STEP</a></p>
<details><summary>Код CadQuery</summary><pre>{code}</pre></details></div></article>"""


def main() -> None:
    parts = load_testset()
    OUT.mkdir(parents=True, exist_ok=True)
    cards = []
    with CadExecutor(workers=4) as executor:
        for part, result in zip(parts, executor.execute_many([p.code for p in parts]), strict=True):
            if not result.ok:
                raise SystemExit(f"{part.id}: {result.status}: {result.error}")
            for view, direction in VIEWS.items():
                render_stl(result.stl_path, OUT / f"{part.id}_{view}.png", direction=direction)
            (OUT / f"{part.id}.step").write_bytes(result.step_path.read_bytes())
            cards.append(
                CARD.format(
                    id=part.id,
                    status=part.status,
                    ru=html.escape(part.prompt_ru),
                    en=html.escape(part.prompt),
                    bbox=" × ".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in result.bbox_mm),
                    volume=f"{result.volume_mm3:.0f}",
                    code=html.escape(part.code),
                )
            )
    approved = Counter(p.status for p in parts)["approved"]
    page = PAGE.format(total=len(parts), approved=approved, cards="\n".join(cards))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"{OUT / 'index.html'}: {len(parts)} деталей, проверено {approved}")


if __name__ == "__main__":
    main()
