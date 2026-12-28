# CADForge

[Русская версия](README.ru.md)

A small language model (Qwen2.5-Coder-1.5B) fine-tuned to turn a text description of a mechanical part
into [CadQuery](https://github.com/CadQuery/cadquery) code. The code is executed in a sandbox and gives
an editable 3D model (STEP / STL). It runs locally on a laptop.

> "A 40×20×3 mm plate with two M4 holes 30 mm apart" → CadQuery code → STEP / STL

![Demo: part description, CadQuery code and 3D view](docs/demo.jpg)

This is a small-scale reproduction of the CAD-Coder approach (NeurIPS 2025,
[arXiv:2505.19713](https://arxiv.org/abs/2505.19713)): supervised fine-tuning (SFT), then reinforcement
learning (GRPO) with a reward computed from the resulting geometry. Everything was trained on free
compute: a Colab T4 and a MacBook.

## Results

The main metric is the share of **exactly correct parts**: aligned IoU of at least 0.9999, volume within
0.05%, bounding box within 0.1% of the diagonal. High IoU alone is misleading: a plate with its holes in
the wrong places still scores above 0.95.

<!-- results:overview -->
| Model | New combinations | Hard, 5–8 features | 50 engineering parts | Unseen part families |
|---|---|---|---|---|
| Base model, 3 examples in the prompt (`base_few_shot`) | 0.0 [0–1] | 0.0 [0–1] | 2.0 [0–10] | 0.0 [0–2] |
| SFT on 36 code templates (`sft_v1`) | 6.0 [4–9] | 0.0 [0–1] | 2.0 [0–10] | 0.0 [0–2] |
| + SFT on random feature combinations (`sft_v2`) | 94.0 [91–96] | 53.0 [47–59] | 26.0 [16–40] | 0.0 [0–2] |
| + GRPO on 800 hard parts, full reward (`grpo_v1`) | 94.0 [91–96] | 72.7 [67–77] | 28.0 [17–42] | 3.3 [1–8] |
| or + SFT on the same 800 parts (`sft_hard800`) | 95.0 [92–97] | 82.0 [77–86] | 28.0 [17–42] | 0.0 [0–2] |
| or + SFT on all 3980 hard parts (`sft_hard`) | 97.7 [95–99] | 90.7 [87–93] | 24.0 [14–37] | 0.0 [0–2] |
| SFT on 3980, then GRPO (`grpo_v2`) | 80.7 [76–85] | 76.0 [71–80] | 24.0 [14–37] | 0.0 [0–2] |
| SFT on 3980, then GRPO with a 3x smaller step (`grpo_v2_slow`) | 97.7 [95–99] | 91.7 [88–94] | 28.0 [17–42] | 0.0 [0–2] |
| SFT on 800, then GRPO (`grpo_v2_800`) | 97.0 [94–98] | 76.7 [72–81] | 28.0 [17–42] | 0.0 [0–2] |

Exactly correct parts, %. 95% confidence interval in brackets. Parts per set: 300, 300, 50, 150.
<!-- /results:overview -->

Which reward does GRPO need?

<!-- results:rewards -->
| Reward | `val_hard` | `test_hard` |
|---|---|---|
| No GRPO | 51.5 | 53.0 |
| Execution only | 4.5 | 4.7 |
| + IoU | 65.5 and 77.0, mean 71.2 | 65.3 and 73.3, mean 69.3 |
| + IoU + Chamfer | 71.0 and 58.5, mean 64.8 | 73.7 and 69.3, mean 71.5 |
| + IoU + Chamfer + dimensions | 64.0 and 72.0, mean 68.0 | 72.7 and 72.0, mean 72.3 |

Exactly correct parts, %. Values joined by "and" are runs with different seeds.
<!-- /results:rewards -->

What we learned:

- **Data matters most.** Training on random feature combinations instead of fixed templates raised accuracy
  on new combinations from 6% to 94%.
- **GRPO improves a weak model, but plain SFT on the same parts is stronger.** If reference solutions
  exist, learning from them pays off more.
- **GRPO on top of the strong model showed no proven gain.** With the default step it made the model worse:
  it began to confuse the axes of slots and hole rows. With a 3x smaller step it stayed at the same level.
- **The reward must include geometry.** Rewarding only code that runs dropped accuracy below 5%: the code
  builds, but slots turn into bosses.
- **The benefit of Chamfer and dimension terms is not proven.** An early run suggested that Chamfer helped;
  repeats with another seed did not confirm it.

## Limitations

- The "new combinations" and "hard" sets come from the same procedural generator as the training data.
- On 50 separately written engineering parts only about a quarter are exact, and unseen shapes almost never work.
- Those 50 parts were checked by formulas and renders, but not yet by an engineer.
- Some experiments were run with a single seed.

Detailed tables: [docs/results.md](docs/results.md). Decision log: [docs/decisions.md](docs/decisions.md)
(both in Russian).

## How it works

1. **Data.** A procedural generator writes CadQuery code together with several text descriptions. All models
   in the tables were trained only on this data.
2. **Sandboxed executor.** Generated code runs in a separate process with a time limit, a memory limit, an
   import allowlist, and no network access.
3. **Evaluation.** The part is aligned with the reference and compared by IoU, Chamfer distance, volume and
   dimensions.
4. **Training.** QLoRA SFT, then GRPO with a staged reward: format, execution, IoU, Chamfer, dimensions.
5. **Demo.** A local web page: text → code → 3D view → STEP / STL download.

## Setup

macOS on Apple Silicon or Linux x86_64 (glibc 2.31+), and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m cadforge.smoke     # builds a plate and checks its volume against the formula
uv run pytest
```

The first run on macOS can take several minutes while the system verifies the CAD libraries.

## Demo

Needs a Mac with Apple Silicon, `uv sync --group mlx` and the adapter in `outputs/adapters/sft_hard_mlx`.
The adapter is not included in this repository: train it yourself (below) or ask the author.

```bash
uv run python -m cadforge.demo.server     # then open http://127.0.0.1:8765
```

If the first answer does not build, the demo tries up to six more and says so. The tables above do not
use such retries.

## Reproducing

```bash
uv run python -m cadforge.data.generate                                      # procedural dataset
uv run python -m cadforge.data.generate_mix                                  # random combinations
uv run python -m cadforge.data.generate_mix --config configs/data_mix_hard.yaml   # hard parts
uv run python -m cadforge.eval.run --config configs/eval/base_few_shot.yaml --set val
uv run python -m cadforge.train.sft_mlx --config configs/sft_mlx/hard.yaml   # SFT on a Mac
uv run python -m cadforge.train.grpo_mlx --config configs/grpo/v1.yaml       # GRPO on a Mac
uv run python -m cadforge.eval.table --readme                                # refresh the tables above
```

Both Mac training runs start from `sft_v2`, which was trained in Colab with `notebooks/01_sft.ipynb`.

## Repository layout

```
src/cadforge/   executor, metrics, data, train, eval, demo
notebooks/      Colab notebooks (generated by a script)
configs/        hyperparameters in YAML
scripts/        notebook builder, test set review, training queue
data/testset/   50 engineering parts, never used for training or tuning
docs/           decisions, results, data licenses (in Russian)
```

## License

The code is released under the [MIT License](LICENSE). It does not cover third-party datasets.

## Data licenses

The repository also has an importer for the CAD-Coder dataset. A training run with it was stopped early and
is not part of the results. The dataset derives from Text2CAD (CC BY-NC-SA 4.0), so it is not redistributed
here, and any model trained on it should be for non-commercial use only. Sources: CAD-Coder (Guan et al.), Text2CAD (Khan et al.),
DeepCAD (Wu et al.). Details: [docs/data_licenses.md](docs/data_licenses.md).

## AI assistance

The code was written with Claude Code, an AI coding assistant.
