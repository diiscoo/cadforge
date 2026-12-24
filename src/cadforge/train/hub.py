"""Чекпоинты в приватном репозитории Hugging Face: Colab может отключиться в любой момент."""

from __future__ import annotations

import json
from pathlib import Path

RUN_FILE = "run.json"


def checkpoint_path(name: str) -> str:
    return f"runs/{name}/checkpoint"


def push_checkpoint(api, repo: str, name: str, folder: Path, run_info: dict) -> None:
    """Заменяет сохранённый чекпоинт новым одним коммитом: либо старый, либо новый целиком."""
    (folder / RUN_FILE).write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    api.upload_folder(
        repo_id=repo,
        folder_path=folder,
        path_in_repo=checkpoint_path(name),
        delete_patterns="*",
        commit_message=f"{name}: {folder.name}",
    )


def pull_checkpoint(api, repo: str, name: str, target: Path, run_info: dict) -> Path | None:
    """Скачивает последний чекпоинт. None, если его ещё нет."""
    prefix = checkpoint_path(name)
    if not any(f.startswith(prefix + "/") for f in api.list_repo_files(repo)):
        return None
    api.snapshot_download(repo_id=repo, allow_patterns=[f"{prefix}/*"], local_dir=target)
    folder = target / prefix
    saved = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    if saved != run_info:
        changed = sorted(
            k for k in saved.keys() | run_info.keys() if saved.get(k) != run_info.get(k)
        )
        raise ValueError(f"чекпоинт {name} от другого запуска, отличаются: {changed}")
    return folder
