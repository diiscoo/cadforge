#!/bin/zsh
# Контроль для GRPO: обычное дообучение на тех же сложных деталях. Запускать после run_stage5.sh.
set -e
cd "${0:A:h}/.."
py=.venv/bin/python
for name in hard hard800; do
  [[ -f outputs/adapters/sft_${name}_mlx/train_state.json ]] ||
    $py -m cadforge.train.sft_mlx --config configs/sft_mlx/$name.yaml > outputs/grpo/sft_$name.txt 2>&1
  for set in val_hard test_hard testset; do
    $py -m cadforge.eval.run --config configs/eval/sft_$name.yaml --set $set --workers 4 > outputs/grpo/eval_sft_${name}_$set.txt 2>&1
  done
  echo "готово: sft_$name"
done
scripts/run_stage5_seeds.sh
