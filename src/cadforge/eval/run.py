"""Единый прогон оценки: `python -m cadforge.eval.run --config configs/eval/<имя>.yaml`.

Результат в outputs/eval/<набор>/<имя>/: answers.jsonl, results.jsonl, summary.json,
gallery.html. Ответы модели сохраняются по ходу: прерванный прогон продолжается.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from cadforge import prompts
from cadforge.eval.backends import Answer, Backend, MLXBackend, OllamaBackend, OracleBackend
from cadforge.eval.gallery import write_gallery
from cadforge.eval.sets import SETS, EvalItem, load_set, load_shots, subsample
from cadforge.executor import CadExecutor, Limits
from cadforge.metrics.summary import is_exact, summarize

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class EvalConfig:
    name: str
    backend: str
    model: str
    revision: str | None = None
    adapter: str | None = None
    nf4_base: bool = False  # сжать базу, как при обучении QLoRA
    few_shot_ids: list[str] = field(default_factory=list)
    max_tokens: int = 700
    batch: int = 16
    seed: int = 0
    gallery_size: int = 40

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def make_backend(config: EvalConfig) -> Backend:
    match config.backend:
        case "oracle":
            return OracleBackend()
        case "mlx":
            return MLXBackend(
                config.model,
                config.revision,
                config.adapter,
                config.max_tokens,
                config.batch,
                nf4_base=config.nf4_base,
            )
        case "ollama":
            return OllamaBackend(config.model, config.max_tokens, config.seed)
    raise ValueError(f"неизвестный backend: {config.backend}")


def _fingerprint(config: EvalConfig, chats: list) -> str:
    """Меняется, если изменились модель, промпт или данные: старые ответы тогда не годятся."""
    relevant = {k: v for k, v in asdict(config).items() if k not in ("batch", "gallery_size")}
    if not config.nf4_base:
        del relevant["nf4_base"]  # ответы, полученные до появления этого поля, остаются годными
    return hashlib.sha256(json.dumps([relevant, chats]).encode()).hexdigest()


def collect_answers(
    config: EvalConfig, items: list[EvalItem], out_dir: Path, backend: Backend | None = None
) -> list[Answer]:
    """Ответы модели. Уже полученные берутся из answers.jsonl."""
    shots = load_shots(config.few_shot_ids)
    chats = [prompts.build_messages(item.prompt, shots) for item in items]
    path = out_dir / "answers.jsonl"
    header = {"fingerprint": _fingerprint(config, chats)}
    done: list[Answer] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines and json.loads(lines[0]) == header:
            done = [Answer(r["text"], r["truncated"]) for r in map(json.loads, lines[1:])]
    if len(done) == len(items):
        return done
    backend = backend or make_backend(config)
    with path.open("w", encoding="utf-8") as file:
        for record in [header, *map(asdict, done)]:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        rest = slice(len(done), None)
        for answer in backend.generate(items[rest], chats[rest]):
            done.append(answer)
            file.write(json.dumps(asdict(answer), ensure_ascii=False) + "\n")
            file.flush()
    return done


def _answers_count(out_dir: Path) -> int:
    path = out_dir / "answers.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) - 1 if path.exists() else 0


def _git_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

    return git("rev-parse", "--short", "HEAD").strip() + ("+dirty" if git("status", "-s") else "")


def run(
    config: EvalConfig,
    set_name: str,
    *,
    out_root: Path = ROOT / "outputs" / "eval",
    limit: int | None = None,
    allow_draft: bool = False,
    workers: int = 8,
    backend: Backend | None = None,
) -> dict:
    """Прогоняет модель по набору и возвращает сводку."""
    items = subsample(load_set(set_name, allow_draft), limit)
    folder = set_name if limit is None else f"{set_name}_sample{limit}"
    out_dir = out_root / folder / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    start, asked_before = time.monotonic(), _answers_count(out_dir)
    answers = collect_answers(config, items, out_dir, backend)
    seconds = time.monotonic() - start
    if asked_before == len(items) and (out_dir / "summary.json").exists():
        # Ответы взяты готовыми: сохраняем настоящее время генерации.
        previous = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        seconds = max(seconds, previous["generation_seconds"])
    codes = [prompts.extract_code(a.text) for a in answers]

    limits = Limits.from_yaml(ROOT / "configs" / "executor.yaml")
    with CadExecutor(workers=workers, limits=limits) as executor:
        references = executor.execute_many([item.code for item in items])
        if broken := [i.id for i, r in zip(items, references, strict=True) if not r.ok]:
            raise ValueError(f"эталоны не строятся: {broken}")
        steps = [r.step_path for r in references]
        evaluations = executor.evaluate_many(list(zip(codes, steps, strict=True)))
        write_gallery(
            out_dir,
            f"{config.name} · {set_name}",
            items,
            codes,
            evaluations,
            references,
            size=config.gallery_size,
            seed=config.seed,
        )

    summary = {
        "name": config.name,
        "set": folder,
        "metrics": summarize(evaluations),
        "truncated_answers": sum(a.truncated for a in answers),
        "generation_seconds": round(seconds, 1),
        "config": asdict(config),
        "limits": asdict(limits),
        "git": _git_commit(),
        "data_sha256": hashlib.sha256(json.dumps([asdict(i) for i in items]).encode()).hexdigest(),
    }
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as file:
        for item, code, evaluation in zip(items, codes, evaluations, strict=True):
            comparison = evaluation.comparison
            record = {
                "id": item.id,
                "category": item.category,
                "status": evaluation.execution.status,
                "error": evaluation.execution.error or evaluation.comparison_error,
                "exact": comparison is not None and is_exact(comparison),
                "comparison": asdict(comparison) if comparison else None,
                "code": code,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (out_dir / "summary.json").write_text(text, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", dest="set_name", default="val", choices=SETS)
    parser.add_argument("--limit", type=int, help="N деталей равномерно по набору")
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    summary = run(
        EvalConfig.from_yaml(args.config),
        args.set_name,
        limit=args.limit,
        allow_draft=args.allow_draft,
        workers=args.workers,
    )
    print(json.dumps({k: summary[k] for k in ("name", "set", "metrics")}, indent=2))


if __name__ == "__main__":
    main()
