# CADForge

Маленькая языковая модель (1.5–3B), которая пишет код [CadQuery](https://github.com/CadQuery/cadquery)
по текстовому описанию детали. Обучение идёт в две стадии: SFT, затем RL (GRPO) с наградой
по геометрии полученной 3D-модели.

> «Кронштейн 40×20×3 мм с двумя отверстиями M4 на расстоянии 30 мм» → код CadQuery → STEP / STL

Это воспроизведение подхода CAD-Coder (NeurIPS 2025) в малом масштабе и на бесплатных
вычислениях. Что добавляет проект:

- собственный тестовый набор из 50 реальных инженерных деталей;
- эксперименты о том, что даёт RL и какие компоненты награды работают;
- 3D-демо в браузере.

## Статус

| Этап | Что входит | Состояние |
|---|---|---|
| 0 | Каркас, проверка CadQuery | в работе: осталось проверить Colab |
| 1 | Безопасный исполнитель и метрики | готов на macOS, в Linux/Colab не проверен |
| 2 | Данные и тестовый набор | генератор готов; тестовый набор ждёт ручной проверки |
| 3 | Базовые замеры | не начат |
| 4 | SFT (QLoRA) | не начат |
| 5 | RL (GRPO) | не начат |
| 6 | Отчёт и демо | не начат |

Результатов обучения пока нет. Когда появятся, все цифры здесь будут взяты из скриптов оценки.

## Установка

Нужны macOS на Apple Silicon или Linux x86_64 (glibc 2.31+) и [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pre-commit install
uv run python -m cadforge.smoke
```

Последняя команда строит пластину 40×20×3 мм, экспортирует её в STEP и STL и сверяет объём
с формулой. На macOS первый запуск может занять несколько минут: система проверяет подписи
сотен библиотек CAD-ядра. Следующие запуски быстрые.

## Использование

```python
from cadforge.executor import CadExecutor

code = "import cadquery as cq\nresult = cq.Workplane().box(40, 20, 3)"
with CadExecutor(workers=4, artifacts_dir="outputs/demo") as executor:
    part = executor.execute(code)  # part.status, part.volume_mm3, part.step_path
    metrics, error = executor.compare(part.step_path, part.step_path)
```

Код должен положить деталь в переменную `result`. Импортировать можно только `cadquery` и `math`.

## Данные

```bash
uv run python -m cadforge.data.generate      # датасет в data/generated/v1
uv run python -m cadforge.data.external      # + очищенные данные CAD-Coder
uv run python scripts/review_testset.py      # страница проверки 50 тестовых деталей
```

Датасет создаётся процедурно из `configs/data.yaml`. Состав, контрольные суммы и причины отбраковки
лежат в `manifest.json` рядом с данными. Тестовый набор `data/testset/parts.yaml` в обучении не
используется.

Данные CAD-Coder и обученная на них модель предназначены только для некоммерческого использования:
[docs/data_licenses.md](docs/data_licenses.md).

## Разработка

```bash
uv run pytest
uv run ruff check .
uv run python scripts/bench_executor.py    # скорость исполнителя
uv run python scripts/build_notebooks.py   # пересобрать ноутбуки
```

## Структура

```
src/cadforge/   executor, metrics, data, rewards, eval, demo
notebooks/      ноутбуки для Colab/Kaggle (собираются скриптом, руками не правим)
configs/        гиперпараметры в YAML
data/           не в git, кроме data/testset
docs/           decisions.md (решения), interview.md (подготовка к собеседованию)
```
