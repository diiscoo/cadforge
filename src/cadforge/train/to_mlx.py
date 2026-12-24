"""Адаптер PEFT (Colab) -> формат MLX, чтобы оценивать на Mac тем же скриптом, что и базу."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

_NAME = re.compile(r"^base_model\.model\.(model\.layers\.(\d+)\.(.+))\.lora_([AB])\.weight$")


def convert(peft_dir: Path, mlx_dir: Path) -> None:
    config = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("use_rslora") or config.get("use_dora") or config.get("bias") != "none":
        raise ValueError("поддерживается только обычная LoRA без bias")
    weights, layers, keys = {}, set(), set()
    for name, value in load_file(peft_dir / "adapter_model.safetensors").items():
        match = _NAME.match(name)
        if match is None:
            raise ValueError(f"неизвестный тензор: {name}")
        path, layer, key, side = match.groups()
        layers.add(int(layer))
        keys.add(key)
        # PEFT хранит матрицы транспонированными относительно MLX.
        array = np.ascontiguousarray(value.T.astype(np.float32))
        weights[f"{path}.lora_{side.lower()}"] = array
    if layers != set(range(len(layers))):
        raise ValueError("LoRA должна быть во всех слоях")
    mlx_dir.mkdir(parents=True, exist_ok=True)
    save_file(weights, mlx_dir / "adapters.safetensors")
    mlx_config = {
        "fine_tune_type": "lora",
        "num_layers": len(layers),
        "lora_parameters": {
            "rank": config["r"],
            "scale": config["lora_alpha"] / config["r"],
            "dropout": 0.0,
            "keys": sorted(keys),
        },
    }
    (mlx_dir / "adapter_config.json").write_text(json.dumps(mlx_config, indent=2), encoding="utf-8")
