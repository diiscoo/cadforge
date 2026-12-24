"""Сжатие базы NF4 на Mac, как bitsandbytes при обучении.

Адаптер QLoRA учится поверх сжатой базы и подстраивается под её погрешность. Поверх несжатой базы
он работает хуже, поэтому при оценке веса надо округлить так же.
"""

from __future__ import annotations

import re

import numpy as np

# Уровни NF4 из bitsandbytes.
LEVELS = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    np.float32,
)
BLOCK = 64
_LINEAR = re.compile(r"\.(self_attn|mlp)\.\w+\.(linear\.)?weight$")


def round_nf4(weight: np.ndarray) -> np.ndarray:
    """Веса после сжатия и распаковки. Масштаб свой у каждых 64 подряд идущих чисел."""
    blocks = weight.astype(np.float32).reshape(-1, BLOCK)
    scale = np.abs(blocks).max(axis=1, keepdims=True)
    scale[scale == 0] = 1
    middles = (LEVELS[1:] + LEVELS[:-1]) / 2
    return (LEVELS[np.searchsorted(middles, blocks / scale)] * scale).reshape(weight.shape)


def compress_base(model) -> int:
    """Округляет линейные слои базы. Эмбеддинги и LoRA не трогает, как и bitsandbytes."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    changed = [
        (name, mx.array(round_nf4(np.array(value.astype(mx.float32)))).astype(value.dtype))
        for name, value in tree_flatten(model.parameters())
        if _LINEAR.search(name)
    ]
    model.update(tree_unflatten(changed))
    mx.eval(model.parameters())
    return len(changed)
