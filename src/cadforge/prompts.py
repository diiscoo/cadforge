"""Формат запроса и ответа. Один и тот же для оценки, SFT и GRPO."""

from __future__ import annotations

import re

SYSTEM_PROMPT = """\
You are a CAD engineer. Write CadQuery (Python) code for the described part.
Rules:
- All dimensions are in millimeters.
- Start with `import cadquery as cq`. Only `cadquery` and `math` may be imported.
- Assign the final solid to a variable named `result`. Do not export or display it.
- Clearance hole diameters: M2.5 2.9, M3 3.4, M4 4.5, M5 5.5, M6 6.6, M8 9.0.
- Reply with one Python code block and nothing else."""

_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
_THINKING = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


def format_answer(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def build_messages(prompt: str, shots: list[tuple[str, str]] = ()) -> list[dict[str, str]]:
    """Диалог для модели. shots — пары (описание, код) для few-shot."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example, code in shots:
        messages.append({"role": "user", "content": example})
        messages.append({"role": "assistant", "content": format_answer(code)})
    messages.append({"role": "user", "content": prompt})
    return messages


def extract_code(answer: str) -> str:
    """Код из ответа: первый блок ```python, даже незакрытый, иначе весь текст."""
    answer = _THINKING.sub("", answer)
    match = _FENCE.search(answer)
    return (match.group(1) if match else answer).strip() + "\n"
