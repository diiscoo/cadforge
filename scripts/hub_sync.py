"""Обмен с приватным репозиторием Hugging Face. Токен берётся из .env.

uv run --group mlx python scripts/hub_sync.py push discomake/cadforge
uv run --group mlx python scripts/hub_sync.py pull discomake/cadforge sft_v1
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

from cadforge.train.to_mlx import convert

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs" / "bundle.tar.gz"
CONTENT = (
    "pyproject.toml",
    "README.md",
    "configs",
    "src",
    "tests",
    "scripts",
    "notebooks",
    "data/testset",
    "data/generated/v1/train.jsonl",
    "data/generated/v1/val.jsonl",
    "data/generated/cad-coder-v1/train.jsonl",
    "data/generated/mix-v1/train.jsonl",
    "data/generated/mix-v1/val_combo.jsonl",
    "data/generated/mix-hard-v1/train.jsonl",
)


def read_token(path: Path = ROOT / ".env") -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "HF_TOKEN" and value.strip():
            return value.strip()
    raise SystemExit("в .env нет HF_TOKEN")


def _clean(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    name = Path(info.name)
    if "__pycache__" in name.parts or name.name.startswith((".env", ".DS_Store")):
        return None
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def build_bundle(path: Path = BUNDLE) -> Path:
    """Код и данные для Colab одним архивом, без секретов и имён пользователей."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for item in CONTENT:
            archive.add(ROOT / item, arcname=item, filter=_clean)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("push", "pull"))
    parser.add_argument("repo")
    parser.add_argument("run", nargs="?", help="имя запуска для pull")
    args = parser.parse_args()
    api = HfApi(token=read_token())
    if not api.model_info(args.repo).private:
        raise SystemExit("репозиторий открытый: данные CAD-Coder публиковать нельзя")
    if args.action == "push":
        bundle = build_bundle()
        api.upload_file(repo_id=args.repo, path_or_fileobj=bundle, path_in_repo="bundle.tar.gz")
        print(f"отправлено {bundle.stat().st_size / 1e6:.1f} МБ")
        return
    if not args.run:
        parser.error("для pull нужно имя запуска")
    target = ROOT / "outputs" / "adapters"
    prefix = f"runs/{args.run}/adapter"
    api.snapshot_download(args.repo, allow_patterns=[f"{prefix}/*"], local_dir=target)
    convert(target / prefix, target / f"{args.run}_mlx")
    print(target / f"{args.run}_mlx")


if __name__ == "__main__":
    main()
